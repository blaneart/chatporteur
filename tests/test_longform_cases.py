import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.quality import (
    CASES,
    LONGFORM,
    compare_tokens,
    inputs,
    main,
    run_untrusted,
    score,
    shared_prefix,
)

SOLUTIONS = {
    "longcode-01": """def merge(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out""",
    "longcode-02": """def roman(n):
    out = ""
    for value, digits in zip([1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1],
                             "M CM D CD C XC L XL X IX V IV I".split()):
        while n >= value:
            out, n = out + digits, n - value
    return out""",
    "longcode-03": """from itertools import groupby
def rle(s):
    return [(c, len(list(g))) for c, g in groupby(s)]""",
    "longcode-04": """from bisect import bisect_left
def search(a, x):
    i = bisect_left(a, x)
    return i if i < len(a) and a[i] == x else -1""",
}
needs_sandbox = pytest.mark.skipif(not shutil.which("sandbox-exec"), reason="needs macOS sandbox-exec")


def case(name):
    return next(c for c in LONGFORM if c["id"] == name)


def fenced(code):
    return f"```python\n{code}\n```"


def test_longform_prompts_send_limits_but_never_answers():
    payload = [json.loads(line) for line in inputs(LONGFORM).splitlines()]
    assert len({c["id"] for c in LONGFORM}) == len(LONGFORM) == len(payload) == 12
    assert all(set(row) == {"id", "messages", "maxTokens", "effort"} for row in payload)
    assert not {c["id"] for c in LONGFORM} & {c["id"] for c in CASES}


def test_final_answer_line_is_graded():
    math = case("longmath-01")
    assert score(math, "48 * 1.25 = 60\n\n**Answer: 4,330**")
    assert score(math, "Answer: 12\nCorrection.\nAnswer: 4330")
    for text in ["Answer: 4331", "The profit is 4330.", "Answer: 4330\nAnswer: 0", ""]:
        assert not score(math, text)


@needs_sandbox
def test_generated_functions_are_graded_by_hidden_tests():
    assert set(SOLUTIONS) == {c["id"] for c in LONGFORM if c["group"] == "longcode"}
    for name, code in SOLUTIONS.items():
        assert score(case(name), fenced(code)), name
    assert not score(case("longcode-03"), fenced("def rle(s):\n    return []"))
    assert not score(case("longcode-03"), SOLUTIONS["longcode-03"]), "a code block was requested"


@needs_sandbox
def test_generated_code_is_contained(tmp_path):
    target = tmp_path / "escaped"
    correct = SOLUTIONS["longcode-03"]
    assert run_untrusted("def f(): return 1", ["f()"]) == ["1"], "this Python must start inside the sandbox"
    for hostile in [
        f"import os; os.listdir({str(Path.home())!r})",
        f"open({str(target)!r}, 'w')",
        "import socket; socket.create_connection(('127.0.0.1', 9))",
        "import subprocess; subprocess.run(['/usr/bin/true'], check=True)",
        "raise SystemExit(0)",
    ]:
        assert not score(case("longcode-03"), fenced(f"{hostile}\n{correct}")), hostile
    assert not target.exists()


def test_token_comparison_reports_the_first_difference(capsys):
    assert shared_prefix([1, 2, 3], [1, 2, 4]) == 2
    assert shared_prefix([1, 2], [1, 2, 3]) == 2
    a = [{"id": "x", "tokens": [1, 2]}, {"id": "y", "tokens": [5, 6]}]
    b = [{"id": "y", "tokens": [5, 7]}, {"id": "x", "tokens": [1, 2]}]
    compare_tokens(a, b, "turbo")
    assert "1/2 token-identical (y at token 1)" in capsys.readouterr().out


def test_reverse_run_is_compared_with_the_forward_run(monkeypatch, tmp_path, capsys):
    def run(command, *, input, **kwargs):
        prompts = [json.loads(line) for line in input.splitlines()]
        rows = [
            dict(id=p["id"], answer="", tokens=[1], finish="eos", elapsedSeconds=1, streamedBytes=0)
            for p in prompts
        ]
        return SimpleNamespace(stdout="\n".join(map(json.dumps, rows)))

    monkeypatch.setattr("benchmarks.quality.subprocess.run", run)
    monkeypatch.setattr("benchmarks.quality.run_untrusted", lambda code, calls: None)
    args = ["quality.py", "--mode", "turbo", "--longform", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    main()
    monkeypatch.setattr(sys, "argv", [*args, "--reverse"])
    main()
    ids = [json.loads(x)["id"] for x in (tmp_path / "turbo-longform-reverse.jsonl").read_text().splitlines()]
    assert ids == [c["id"] for c in LONGFORM][::-1]
    assert "12/12 token-identical (none differ)" in capsys.readouterr().out
