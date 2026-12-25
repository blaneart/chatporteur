"""Run and grade a fixed sample of MMLU-Pro, HumanEval+ and IFEval on the local engine.

`fetch` downloads the tests, `run` asks the model and can be stopped and started again, `score` grades, and `check` tests
the graders with known right and wrong answers. Needs numpy, pyarrow, nltk, langdetect, absl-py and immutabledict.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from statistics import median

DATA = Path("build/public-tests")
CHECKPOINTS = {"nano": "nemochonk-nano-oq2e", "flash": "nemochonk-flash-oqh2"}
HF = "https://huggingface.co/datasets"
CHECKER = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval"
)
FILES = {
    "mmlu-pro/test.parquet": f"{HF}/TIGER-Lab/MMLU-Pro/resolve/b189ec765aa7ed75c8acfea42df31fdae71f97be/"
    "data/test-00000-of-00001.parquet",
    "humaneval-plus/test.jsonl": f"{HF}/evalplus/humanevalplus/resolve/"
    "d32357cf319e50e9c8d8dab5ea876c72b0fd321b/test.jsonl",
    "ifeval/ifeval_input_data.jsonl": f"{HF}/google/IFEval/resolve/"
    "966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl",
    **{
        f"ifeval-checker/{name}": f"{CHECKER}/{name}"
        for name in (
            "evaluation_lib.py",
            "instructions.py",
            "instructions_registry.py",
            "instructions_util.py",
        )
    },
}
SAMPLE = {"mmlu-pro": 40, "humaneval-plus": 40, "ifeval": 20}
# The app's defaults for High: 12,288 tokens for reasoning, 16,384 for the whole reply.
LIMITS = {"effort": "high", "maxTokens": 16_384, "reasoningLimit": 12_288}


def order(key):
    """A fixed shuffle that doesn't depend on Python's random module."""
    return hashlib.sha256(f"chatporteur:{key}".encode()).hexdigest()


def load():
    import pyarrow.parquet

    mmlu = {
        f"mmlu-pro/{r['question_id']}": r
        for r in pyarrow.parquet.read_table(DATA / "mmlu-pro/test.parquet").to_pylist()
    }
    lines = (DATA / "humaneval-plus/test.jsonl").read_text().splitlines()
    human = {f"humaneval-plus/{r['task_id'].split('/')[1]}": r for r in map(json.loads, lines)}
    lines = (DATA / "ifeval/ifeval_input_data.jsonl").read_text().splitlines()
    ifeval = {f"ifeval/{r['key']}": r for r in map(json.loads, lines)}
    return {"mmlu-pro": mmlu, "humaneval-plus": human, "ifeval": ifeval}


def prompt(suite, r):
    if suite == "mmlu-pro":
        options = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"]))
        return (
            f"The following is a multiple choice question about {r['category']}. Think step by step and then finish "
            f'your answer with "the answer is (X)" where X is the correct letter choice.\n\n'
            f"Question:\n{r['question'].strip()}\nOptions:\n{options}"
        )
    if suite == "humaneval-plus":
        return (
            "Please provide a self-contained Python script that solves the following problem in a markdown code "
            f"block:\n```python\n{r['prompt'].strip()}\n```"
        )
    return r["prompt"]


def sample(data):
    picked = [k for suite, n in SAMPLE.items() for k in sorted(data[suite], key=order)[:n]]
    return sorted(picked, key=lambda k: order(f"run:{k}"))  # mixed, so a partial run covers every suite


HARNESS = """
import contextlib, io, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
job, scope = json.load(sys.stdin), {"__name__": "solution"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(job["code"], scope)
    tests = {}
    exec(job["test"], tests)
    tests["check"](scope[job["entry"]])
print("passed")
"""


def run_code(code, test, entry):
    """Run generated code with no network, file writes or access to the home folder outside this Python."""
    allowed = "".join(
        f"(allow file-read-data (subpath {json.dumps(str(Path(p).resolve()))}))"
        for p in {sys.prefix, sys.base_prefix}
    )
    profile = (
        "(version 1)(deny default)(allow process-exec)(allow sysctl-read)(allow file-read*)"
        f"(deny file-read-data (subpath {json.dumps(str(Path.home()))})){allowed}"
    )
    try:
        done = subprocess.run(
            ["sandbox-exec", "-p", profile, sys.executable, "-I", "-c", HARNESS],
            input=json.dumps({"code": code, "test": test, "entry": entry}),
            capture_output=True,
            text=True,
            timeout=120,
            cwd="/",
            env={"OPENBLAS_NUM_THREADS": "1"},
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    ok = done.returncode == 0 and done.stdout.strip().endswith("passed")
    return ok, "" if ok else (done.stderr.strip().splitlines() or ["no output"])[-1][:200]


def grade_mmlu(r, text):
    found = re.findall(r"answer is:?\s*\**\s*\(?([A-J])\b", text) or re.findall(
        r"[aA]nswer:\s*\**\s*\(?([A-J])\b", text
    )
    return bool(found) and found[-1] == r[
        "answer"
    ], f"said {found[-1] if found else 'nothing'}, expected {r['answer']}"


def grade_humaneval(r, text):
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", text, re.DOTALL)
    named = [b for b in blocks if re.search(rf"def {re.escape(r['entry_point'])}\b", b)]
    if not named:
        return False, "no function in a code block"
    # Imports and helpers that the problem itself supplies.
    given = r["prompt"][: r["prompt"].rindex(f"def {r['entry_point']}")]
    return run_code(f"{given}\n{named[-1]}", r["test"], r["entry_point"])


def grade_ifeval(r, text):
    if "instruction_following_eval" not in sys.modules:
        import types

        package = types.ModuleType("instruction_following_eval")
        package.__path__ = [str(DATA / "ifeval-checker")]
        sys.modules["instruction_following_eval"] = package
        import langdetect

        langdetect.DetectorFactory.seed = 0
    from instruction_following_eval import evaluation_lib as lib

    case = lib.InputExample(
        key=r["key"], instruction_id_list=r["instruction_id_list"], prompt=r["prompt"], kwargs=r["kwargs"]
    )
    out = lib.test_instruction_following_strict(case, {r["prompt"]: text})
    missed = [i for i, ok in zip(out.instruction_id_list, out.follow_instruction_list, strict=True) if not ok]
    return out.follow_all_instructions, ", ".join(missed)


GRADERS = {"mmlu-pro": grade_mmlu, "humaneval-plus": grade_humaneval, "ifeval": grade_ifeval}


def fetch(_):
    for name, url in FILES.items():
        path = DATA / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url) as response:
                path.write_bytes(response.read())
        print(f"{path} {path.stat().st_size:,} bytes")
    import nltk

    nltk.download("punkt_tab", quiet=True, raise_on_error=True)


def run(args):
    data = load()
    path = args.out / f"{args.mode}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()
    todo = [k for k in sample(data)[: args.first] if k not in done]
    while todo:
        # The lock is released between batches, so that other jobs on this Mac get their turn.
        batch, todo = todo[: args.batch], todo[args.batch :]
        command = [args.cli, "quality", str(args.models / CHECKPOINTS[args.mode]), "--max-context", "32768"]
        if args.lock:
            command = ["lockf", "-k", str(args.lock), *command]
        cases = [
            {
                "id": k,
                "messages": [{"role": "user", "content": prompt(k.split("/")[0], data[k.split("/")[0]][k])}],
                **LIMITS,
            }
            for k in batch
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
            process.stdin.write("".join(json.dumps(c) + "\n" for c in cases))
            process.stdin.close()
            for line in process.stdout:
                r = json.loads(line)
                with path.open("a") as f:
                    f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
                print(
                    f"{r['id']}: {r['generatedTokens']} tokens, {r['elapsedSeconds']:.0f} s, {r['finish']}",
                    flush=True,
                )
        if process.returncode:
            raise SystemExit(f"the engine stopped with {process.returncode}")


def interval(k, n, z=1.96):
    """Wilson 95% interval, in percent."""
    p, d = k / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (middle - half):.0f}-{100 * (middle + half):.0f}%"


def score(args):
    data = load()
    for path in sorted(args.out.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        print(f"\n{path.stem}: {len(rows)} of {sum(SAMPLE.values())} answered")
        for suite in SAMPLE:
            mine = [r for r in rows if r["id"].startswith(suite + "/")]
            passed = 0
            for r in mine:
                ok, why = GRADERS[suite](data[suite][r["id"]], r["answer"])
                ok = ok and r["finish"] == "eos"
                passed += ok
                if not ok:
                    print(
                        f"  missed {r['id']}: {why or r['finish']} ({r['generatedTokens']} tokens, {r['finish']})"
                    )
            if mine:
                print(f"  {suite}: {passed}/{len(mine)}, 95% interval {interval(passed, len(mine))}")
        tokens = sum(r["generatedTokens"] for r in rows)
        seconds = sum(r["decodeSeconds"] for r in rows)
        print(
            f"  median {median(r['generatedTokens'] for r in rows):.0f} tokens and "
            f"{median(r['elapsedSeconds'] for r in rows):.0f} s per answer, {tokens / seconds:.1f} tokens/s, "
            f"{sum(r['elapsedSeconds'] for r in rows) / 3600:.2f} h in total"
        )


def check(_):
    """Every reference solution has to pass and a wrong one has to fail, or the scores mean nothing."""
    data, bad = load(), []
    for k in sample(data):
        suite = k.split("/")[0]
        r = data[suite][k]
        if suite == "mmlu-pro":
            wrong = "A" if r["answer"] != "A" else "B"
            right, other = f"So **the answer is ({r['answer']})**.", f"the answer is ({wrong})"
        elif suite == "humaneval-plus":
            right = f"Here:\n```python\n{r['prompt']}{r['canonical_solution']}\n```"
            other = f"```python\n{r['prompt']}\n    return None\n```"
        else:
            other, right = "", None
        if right is not None and not GRADERS[suite](r, right)[0]:
            bad.append(f"{k}: right answer refused, {GRADERS[suite](r, right)[1]}")
        if GRADERS[suite](r, other)[0]:
            bad.append(f"{k}: wrong answer accepted")
    comma = {"key": 0, "prompt": "Hi", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    if not grade_ifeval(comma, "No commas here.")[0] or grade_ifeval(comma, "One, two.")[0]:
        bad.append("ifeval: comma rule")
    three = {
        "key": 0,
        "prompt": "Hi",
        "instruction_id_list": ["length_constraints:number_sentences"],
        "kwargs": [{"relation": "at least", "num_sentences": 3}],
    }
    if (
        not grade_ifeval(three, "One here. Two here. Three here.")[0]
        or grade_ifeval(three, "Only one here.")[0]
    ):
        bad.append("ifeval: sentence rule")
    if run_code(
        "import urllib.request\nurllib.request.urlopen('https://example.com')\ndef f(): pass",
        "def check(f): pass",
        "f",
    )[0]:
        bad.append("sandbox: network is open")
    if run_code(f"open({str(Path.home() / '.zshrc')!r}).read()\ndef f(): pass", "def check(f): pass", "f")[0]:
        bad.append("sandbox: home folder is readable")
    print("\n".join(bad) or f"graders work on all {sum(SAMPLE.values())} questions")
    raise SystemExit(bool(bad))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("fetch", "check", "run", "score"))
    parser.add_argument("--mode", choices=tuple(CHECKPOINTS), default="nano")
    parser.add_argument("--cli", default="swift/.build/release/chatporteur-swift")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=Path("build/public"))
    parser.add_argument("--first", type=int, help="only the first N questions of the fixed order")
    parser.add_argument("--batch", type=int, default=10, help="questions per model load")
    parser.add_argument("--lock", type=Path, help="hold this lock file while the model is loaded")
    args = parser.parse_args()
    globals()["DATA"] = args.data
    {"fetch": fetch, "check": check, "run": run, "score": score}[args.action](args)


if __name__ == "__main__":
    main()
