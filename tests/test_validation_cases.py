import json

from benchmarks.quality import score
from benchmarks.validation_cases import CASES


def test_held_out_validation_cases_have_balanced_groups_and_unique_ids():
    assert len(CASES) == 20
    assert len({case["id"] for case in CASES}) == 20
    assert {group: sum(case["group"] == group for case in CASES) for group in {c["group"] for c in CASES}} == {
        "math": 4,
        "json": 4,
        "code": 4,
        "format": 4,
        "history": 4,
    }
    assert all(set(case) == {"id", "group", "messages", "expected"} for case in CASES)
    assert all(len(case["messages"]) == (3 if case["group"] == "history" else 1) for case in CASES)


def test_reference_answers_are_accepted_by_quality_grader():
    code_answers = ["x//6", "x*y+4", "x*60+y", "x-y"]
    code_index = 0
    for case in CASES:
        expected = case["expected"]
        if case["group"] == "code":
            expected = code_answers[code_index]
            code_index += 1
        elif case["group"] == "json":
            expected = json.dumps(expected)
        assert score(case, expected), case["id"]
