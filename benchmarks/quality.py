"""Run or rescore the local Swift/Metal answer-quality suites (standard library only)."""

import argparse
import ast
import itertools
import json
import operator
import re
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

if __package__:
    from .longform_cases import CASES as LONGFORM
    from .quality_cases import CASES
    from .transfer_cases import CASES as TRANSFER
    from .validation_cases import CASES as VALIDATION
else:
    from longform_cases import CASES as LONGFORM
    from quality_cases import CASES
    from transfer_cases import CASES as TRANSFER
    from validation_cases import CASES as VALIDATION

MODES = ("nano", "flash", "turbo")
CHECKPOINTS = {
    "nano": "nemochonk-nano-oq2e",
    "flash": "nemochonk-flash-oqh2",
    "turbo": "nemochonk-flash-oqh2",
    "previous": "nemochonk-flash-oqh2",
    "prior": "nemochonk-flash-oqh2",
    "resident": "nemochonk-flash-oqh2",
}
# Frozen controls: the replaced cache-routed preset, the five-expert floor and the original block-biased preset.
RESIDENT_TURBO = (
    "--half-math --zero-sync --tree-mtp --tree-branch-b 1 --mtp-depth 2 "
    "--prompt-expert-floor 10 --router-top-p 0.75 --router-min-k 4 --router-max-k 5"
).split()
PRIOR_TURBO = (
    "--half-math --zero-sync --tree-mtp --tree-branch-b 1 --mtp-depth 6 "
    "--prompt-expert-floor 5 --router-top-p 0.75 --router-min-k 4 --router-max-k 5"
).split()
PREVIOUS_TURBO = (
    "--half-math --zero-sync --tree-mtp --tree-branch-b 1 --mtp-depth 6 "
    "--router-top-p 0.75 --router-min-k 4 --router-max-k 5 --block-bias 2 --block-exact-j 2"
).split()
# What the model cards recommend. The runner is greedy without it.
RECOMMENDED_SAMPLING = "--temperature 1 --top-p 1 --min-p 0.005".split()
BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def arithmetic(node, x, y):
    """Only interpret bounded integers, two inputs and the operators specified in the prompts."""
    if isinstance(node, ast.Name) and node.id in ("x", "y"):
        return x if node.id == "x" else y
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = arithmetic(node.operand, x, y)
        if isinstance(node.op, ast.USub):
            value = -value
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left = arithmetic(node.left, x, y)
        right = arithmetic(node.right, x, y)
        if isinstance(node.op, ast.Pow) and not 0 <= right <= 8:
            raise ValueError("exponent out of range")
        value = BINARY[type(node.op)](left, right)
    else:
        raise ValueError("unsupported expression")
    if abs(value).bit_length() > 64:
        raise ValueError("integer out of range")
    return value


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


# Runs model-written functions. Reads its job from stdin and reports each result as a repr.
HARNESS = """
import contextlib, io, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
job, scope, results = json.load(sys.stdin), {}, []
with contextlib.redirect_stdout(io.StringIO()):
    exec(job["code"], scope)
    for call in job["calls"]:
        results.append(repr(eval(call, scope)))
print(json.dumps(results))
"""


def run_untrusted(code, calls):
    """Evaluate calls against generated code with no network, file writes or access to the home folder."""
    if not shutil.which("sandbox-exec"):
        raise SystemExit("grading generated functions needs macOS sandbox-exec")
    profile = (
        "(version 1)(deny default)(allow process-exec)(allow sysctl-read)(allow file-read*)"
        f"(deny file-read-data (subpath {json.dumps(str(Path.home()))}))"
        f"(allow file-read-data (subpath {json.dumps(str(Path(sys.base_prefix).resolve()))}))"
    )
    try:
        done = subprocess.run(
            ["sandbox-exec", "-p", profile, str(Path(sys.executable).resolve()), "-I", "-c", HARNESS],
            input=json.dumps({"code": code, "calls": calls}),
            capture_output=True,
            text=True,
            timeout=10,
            cwd="/",
            env={},
        )
        return json.loads(done.stdout) if done.returncode == 0 else None
    except (subprocess.TimeoutExpired, ValueError):
        return None


def score_longform(case, text):
    if case["group"] == "longcode":
        blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.DOTALL)
        tests = case["expected"]
        return len(blocks) == 1 and run_untrusted(blocks[0], [c for c, _ in tests]) == [
            repr(v) for _, v in tests
        ]
    answers = re.findall(r"^\W*Answer:\W*?(-?[\d,]+)\W*$", text, re.MULTILINE)
    return bool(answers) and answers[-1].replace(",", "") == str(case["expected"])


def score(case, text):
    expected = case["expected"]
    text = text.strip()
    if case["group"].startswith("long"):
        return score_longform(case, text)
    try:
        if case["group"] == "json":
            parsed = json.loads(text, object_pairs_hook=unique_object)
            return json.dumps(parsed, sort_keys=True) == json.dumps(expected, sort_keys=True)
        if case["group"] == "code":
            if len(text) > 512 or "#" in text:
                return False
            expression = ast.parse(text, mode="eval").body
            return all(arithmetic(expression, x, y) == target for x, y, target in expected)
        return text == expected
    except (ValueError, SyntaxError, ArithmeticError, RecursionError):
        return False


def inputs(cases=CASES):
    keys = ("id", "messages", "maxTokens", "effort")
    return "".join(json.dumps({k: c[k] for k in keys if k in c}) + "\n" for c in cases)


def report(rows, mode, cases=CASES):
    if [r["id"] for r in rows] != [c["id"] for c in cases]:
        raise ValueError("incomplete or out-of-order results")
    scores = []
    for case, row in zip(cases, rows, strict=True):
        passed = row["finish"] == "eos" and score(case, row["answer"])
        if row.get("passed", passed) != passed:
            raise ValueError(f"saved grade changed for {case['id']}")
        row["passed"] = passed
        scores.append((case["group"], passed))
    groups = dict.fromkeys(group for group, _ in scores)
    split = " ".join(
        f"{g}={sum(p for group, p in scores if g == group)}/{sum(group == g for group, _ in scores)}"
        for g in groups
    )
    first = [r["firstContentSeconds"] for r in rows if "firstContentSeconds" in r]
    visible = f"{median(first):.2f}s" if first else "n/a"
    print(f"{mode}: {sum(r['passed'] for r in rows)}/{len(rows)} {split}")
    print(
        f"  median first visible {visible} ({len(first)} answers), "
        f"completion {median(r['elapsedSeconds'] for r in rows):.2f}s, "
        f"streamed {median(r['streamedBytes'] for r in rows) / 1e9:.2f} GB/request"
    )
    print("  failed:", ", ".join(r["id"] for r in rows if not r["passed"]) or "none")


def compare_to_flash(reference, rows, label):
    """Compare the same prompts, distinguishing agreement from correctness."""
    pairs = list(zip(reference, rows, strict=True))
    if any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("cannot compare different prompts")
    matches = sum(a["answer"] == b["answer"] for a, b in pairs)
    shared = sum(a["passed"] and b["passed"] for a, b in pairs)
    solved = sum(a["passed"] for a in reference)
    print(
        f"{label} vs Flash: {matches}/{len(rows)} identical answers, {shared}/{solved} Flash passes retained"
    )


def shared_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def compare_tokens(reference, rows, label):
    """Report where replies to the same prompts first differ, token by token."""
    other = {r["id"]: r["tokens"] for r in reference}
    differ = {
        r["id"]: shared_prefix(other[r["id"]], r["tokens"]) for r in rows if other[r["id"]] != r["tokens"]
    }
    detail = ", ".join(f"{k} at token {v}" for k, v in differ.items()) or "none differ"
    print(f"{label}: {len(rows) - len(differ)}/{len(rows)} token-identical ({detail})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="swift/.build/release/chatporteur-swift")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("build/quality"), help="directory for fresh results")
    parser.add_argument("--score", type=Path, help="rescore existing JSONL files without loading weights")
    parser.add_argument(
        "--mode", choices=tuple(CHECKPOINTS), action="append", help="repeat to select multiple modes"
    )
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--transfer", action="store_true", help="use the 20 transfer prompts")
    suites.add_argument("--validation", action="store_true", help="use the 20 new validation prompts")
    suites.add_argument(
        "--longform", action="store_true", help="use the longer reasoning, code and fact prompts"
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="run the suite backwards, so every case sees another cache history",
    )
    parser.add_argument(
        "--fresh", metavar="ID", help="run one case three times, reloading the engine each time"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=0,
        metavar="N",
        help="sample as the model cards recommend, once for each seed from 1 to N, instead of greedy decoding",
    )
    args = parser.parse_args()
    suite = (
        LONGFORM if args.longform else VALIDATION if args.validation else TRANSFER if args.transfer else CASES
    )
    if args.reverse:
        suite = suite[::-1]
    cases = [c for c in suite if c["id"] == args.fresh] if args.fresh else suite
    if not cases:
        parser.error(f"unknown case ID {args.fresh}")
    repeats = 3 if args.fresh else 1
    results = {}
    seeds = range(1, args.seeds + 1) if args.seeds else [None]
    passes = {}
    for mode, seed in itertools.product(args.mode or MODES, seeds):
        label = f"{mode}-fresh-{args.fresh}" if args.fresh else mode
        if args.transfer:
            label = f"{label}-transfer"
        elif args.validation:
            label = f"{label}-validation"
        elif args.longform:
            label = f"{label}-longform"
        if seed is not None:
            label = f"{label}-seed{seed}"
        forward = (args.score or args.out) / f"{label}.jsonl"
        if args.reverse:
            label = f"{label}-reverse"
        path = (args.score or args.out) / f"{label}.jsonl"
        if args.score:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            command = [args.cli, "quality", str(args.models / CHECKPOINTS[mode])]
            if mode == "turbo":
                command.append("--flash-turbo")
            elif mode == "prior":
                command.extend(PRIOR_TURBO)
            elif mode == "previous":
                command.extend(PREVIOUS_TURBO)
            elif mode == "resident":
                command.extend(RESIDENT_TURBO)
            if seed is not None:
                command.extend([*RECOMMENDED_SAMPLING, "--seed", str(seed)])
            print(f"Running {label} with {len(cases)} cases, {repeats} process(es)...", flush=True)
            rows = []
            for _ in range(repeats):
                raw = subprocess.run(
                    command, input=inputs(cases), stdout=subprocess.PIPE, text=True, check=True
                ).stdout
                trial = [json.loads(line) for line in raw.splitlines()]
                if len(trial) != len(cases):
                    raise ValueError(f"incomplete output from {label}")
                rows.extend(trial)
        report(rows, label, cases * repeats)
        if seed is None:
            results[mode] = rows
        else:
            passes.setdefault(mode, []).append(sum(r["passed"] for r in rows))
        if args.reverse and not args.fresh and forward.is_file():
            compare_tokens(
                [json.loads(x) for x in forward.read_text().splitlines()], rows, f"{label} vs forward order"
            )
        if not args.score:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    for mode, counts in passes.items():
        print(
            f"{mode} sampled: {sum(counts) / len(counts):.1f}/{len(cases * repeats)} on average "
            f"over {len(counts)} seeds, from {min(counts)} to {max(counts)}"
        )
    if "flash" in results and not args.fresh:
        for mode, rows in results.items():
            if mode != "flash":
                compare_to_flash(results["flash"], rows, mode)
                if args.longform:
                    compare_tokens(results["flash"], rows, f"{mode} vs Flash")


if __name__ == "__main__":
    main()
