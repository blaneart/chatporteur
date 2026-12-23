import json
import sys
from types import SimpleNamespace

import pytest

from benchmarks.quality import CASES, TRANSFER, compare_to_flash, inputs, main, report, score


def test_quality_fixture_integrity():
    payload = [json.loads(line) for line in inputs().splitlines()]
    assert len({c["id"] for c in CASES}) == len(CASES) == len(payload) == 50
    assert all(set(row) == {"id", "messages"} for row in payload)
    assert all(len(row["messages"]) == (3 if row["id"].startswith("history-") else 1) for row in payload)
    with pytest.raises(ValueError, match="incomplete"):
        report([], "flash")


def test_agreement_includes_identical_errors_and_allows_distinct_correct_answers(capsys):
    flash = [dict(id="a", answer="x+y", passed=True), dict(id="b", answer="4", passed=False)]
    turbo = [dict(id="a", answer="y+x", passed=True), dict(id="b", answer="4", passed=False)]
    compare_to_flash(flash, turbo, "turbo")
    assert "1/2 identical answers, 1/1 Flash passes retained" in capsys.readouterr().out
    with pytest.raises(ValueError, match="different prompts"):
        compare_to_flash(flash, turbo[::-1], "turbo")


def test_transfer_questions_are_separate_and_gradable():
    assert len({c["id"] for c in TRANSFER}) == len(TRANSFER) == 20
    assert not {c["id"] for c in CASES}.intersection(c["id"] for c in TRANSFER)
    answers = iter(["x//7", "2*(x+y)", "x**2%y", "(x+2*y)**2"])
    for case in TRANSFER:
        expected = case["expected"]
        if case["group"] == "code":
            expected = next(answers)
        if case["group"] == "json":
            expected = json.dumps(expected)
        assert score(case, expected)


def test_fresh_case_uses_three_processes_and_can_be_rescored(monkeypatch, tmp_path):
    calls = []

    def run(command, *, input, **kwargs):
        assert command[-1] == "--flash-turbo"
        assert json.loads(input)["id"] == "math-01"
        calls.append(command)
        row = dict(id="math-01", answer="1610", finish="eos", elapsedSeconds=1, streamedBytes=0)
        return SimpleNamespace(stdout=json.dumps(row))

    monkeypatch.setattr("benchmarks.quality.subprocess.run", run)
    args = ["quality.py", "--mode", "turbo", "--fresh", "math-01"]
    monkeypatch.setattr(sys, "argv", [*args, "--out", str(tmp_path)])
    main()
    monkeypatch.setattr(sys, "argv", [*args, "--score", str(tmp_path)])
    main()
    assert len(calls) == 3
    results = (tmp_path / "turbo-fresh-math-01.jsonl").read_text().splitlines()
    assert len(results) == 3 and all(json.loads(row)["passed"] for row in results)


def test_quality_json_grades_values_and_types():
    case = {"group": "json", "expected": {"active": True, "price": 35}}
    assert score(case, '{"price":35, "active":true}')
    for text in [
        '{"price":29,"active":true}',
        '{"price":35,"active":1}',
        '{"price":3,"price":35,"active":true}',
        "invalid",
    ]:
        assert not score(case, text)


def test_prior_preset_on_validation_cases(monkeypatch, tmp_path):
    def run(command, *, input, **kwargs):
        assert "--flash-turbo" not in command
        assert command[command.index("--prompt-expert-floor") + 1] == "5"
        prompts = [json.loads(line) for line in input.splitlines()]
        assert len(prompts) == 20
        assert all(set(p) == {"id", "messages"} and p["id"].startswith("validation-") for p in prompts)
        rows = [dict(id=p["id"], answer="", finish="eos", elapsedSeconds=1, streamedBytes=0) for p in prompts]
        return SimpleNamespace(stdout="\n".join(map(json.dumps, rows)))

    monkeypatch.setattr("benchmarks.quality.subprocess.run", run)
    args = ["quality.py", "--mode", "prior", "--validation"]
    monkeypatch.setattr(sys, "argv", [*args, "--out", str(tmp_path)])
    main()
    assert (tmp_path / "prior-validation.jsonl").is_file()
    monkeypatch.setattr(sys, "argv", [*args, "--transfer"])
    with pytest.raises(SystemExit):
        main()


def test_quality_grading_rejects_truncation_and_stale_grades():
    rows = [
        {"id": c["id"], "finish": "eos", "answer": "", "elapsedSeconds": 1, "streamedBytes": 0} for c in CASES
    ]
    rows[0].update(answer=CASES[0]["expected"], finish="length")
    report(rows, "test")
    assert rows[0]["passed"] is False
    rows[0]["finish"] = "eos"
    with pytest.raises(ValueError, match="saved grade changed"):
        report(rows, "test")


def test_code_scoring_only_accepts_bounded_arithmetic():
    case = {"group": "code", "expected": [(3, 5, 4), (0, 3, 9)]}
    assert score(case, "(x-y)**2")
    for text in ["(x-y)**10", "abs(x-y)**2", "x//0", "x.__class__", "4", "4 # explanation", "2**(2**30)"]:
        assert not score(case, text)


def test_sampled_runs_use_one_process_and_file_per_seed(monkeypatch, tmp_path, capsys):
    calls = []

    def run(command, *, input, **kwargs):
        calls.append(command)
        rows = [json.loads(line) for line in input.splitlines()]
        answer = "1610" if command[-1] == "2" else "?"
        out = [dict(id=r["id"], answer=answer, finish="eos", elapsedSeconds=1, streamedBytes=0) for r in rows]
        return SimpleNamespace(stdout="".join(json.dumps(r) + "\n" for r in out))

    monkeypatch.setattr("benchmarks.quality.subprocess.run", run)
    monkeypatch.setattr(
        sys, "argv", ["quality.py", "--mode", "nano", "--seeds", "2", "--out", str(tmp_path)]
    )
    main()
    assert [c[-2:] for c in calls] == [["--seed", "1"], ["--seed", "2"]]
    assert all("--min-p" in c and "--temperature" in c for c in calls)
    assert {p.name for p in tmp_path.iterdir()} == {"nano-seed1.jsonl", "nano-seed2.jsonl"}
    assert "over 2 seeds, from 0 to 1" in capsys.readouterr().out
