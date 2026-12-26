import json

import pandas as pd
import pytest

import cleaner as cl
import eval as ev


@pytest.fixture(scope="module")
def data():
    return ev.load_all()


def ref_llm(messages):
    return "```json\n" + json.dumps({"steps": ev.reference_plan(), "notes": "reference"}) + "\n```"


def test_reference_plan_fixes_everything_without_damage(data):
    dirty, expected, ledger = data
    cleaned, _ = cl.apply_plan(dirty, cl.validate_plan({"steps": ev.reference_plan()}, dirty))
    s = ev.score(cleaned, dirty, expected, ledger)
    assert s["fixed"] == s["bad_cells"] and s["damaged"] == 0
    assert s["dup_removed"] == s["dup_rows_injected"] and s["rows_missing"] == 0


def test_doing_nothing_scores_badly(data):
    dirty, expected, ledger = data
    s = ev.score(dirty, dirty, expected, ledger)
    assert s["fixed"] < s["bad_cells"] * 0.1 and s["dup_removed"] == 0


def test_agent_end_to_end_with_fake_llm(data):
    dirty, expected, ledger = data
    res = cl.run_agent(dirty, llm=ref_llm)
    assert res["error"] is None and len(res["log"]) == len(ev.reference_plan())
    assert ev.score(res["cleaned"], dirty, expected, ledger)["fixed"] == len(
        [e for e in ledger if e["column"] != "*"])


def test_plan_rejects_unknown_operation_and_column(data):
    dirty = data[0]
    with pytest.raises(ValueError, match="Unknown operation"):
        cl.validate_plan({"steps": [{"op": "exec_python", "code": "import os"}]}, dirty)
    with pytest.raises(ValueError, match="unknown column"):
        cl.validate_plan({"steps": [{"op": "to_numeric", "column": "salary"}]}, dirty)
    with pytest.raises(ValueError, match="mode"):
        cl.validate_plan({"steps": [{"op": "standardize_case", "column": "name", "mode": "weird"}]}, dirty)
    with pytest.raises(ValueError, match="steps"):
        cl.validate_plan({"notes": "no steps"}, dirty)


def test_garbage_reply_fails_safely_and_keeps_data(data):
    dirty = data[0]
    res = cl.run_agent(dirty, llm=lambda m: "Sure, I will clean it!")
    assert res["error"] and res["steps"] == [] and res["cleaned"].equals(dirty)


def test_bad_plan_is_sent_back_to_the_model_once(data):
    dirty = data[0]
    calls = []

    def llm(messages):
        calls.append(messages)
        if len(calls) == 1:
            return json.dumps({"steps": [{"op": "to_numeric", "column": "salary"}]})
        return json.dumps({"steps": [{"op": "to_numeric", "column": "amount"}]})

    res = cl.run_agent(dirty, llm=llm)
    assert len(calls) == 2 and "unknown column" in calls[1][-1]["content"] and res["error"] is None


def test_dates_iso_never_swapped_and_slash_dayfirst():
    df = pd.DataFrame({"d": ["2024-03-05", "15/03/2024", "March 15, 2024", "15-Mar-2024", "nonsense", None]})
    out, _ = cl.apply_plan(df, [{"op": "parse_dates", "column": "d", "dayfirst": True}])
    assert out["d"].tolist()[:4] == ["2024-03-05", "2024-03-15", "2024-03-15", "2024-03-15"]
    assert pd.isna(out["d"][4]) and pd.isna(out["d"][5])


def test_numeric_and_range_ops():
    df = pd.DataFrame({"a": ["$1,234.50", "USD 10.00", "-5", None], "e": ["a@b.com", "a@@b.com", " x@y.org ", "nodomain@"]})
    out, _ = cl.apply_plan(df, [{"op": "to_numeric", "column": "a"},
                                {"op": "null_out_of_range", "column": "a", "min": 0},
                                {"op": "null_invalid", "column": "e", "kind": "email"}])
    assert out["a"].tolist()[:2] == [1234.5, 10.0] and pd.isna(out["a"][2])
    assert out["e"][0] == "a@b.com" and pd.isna(out["e"][1]) and pd.isna(out["e"][3])


def test_dedupe_runs_last_even_if_listed_first():
    df = pd.DataFrame({"id": ["1", "1", "2"], "n": ["ann", " ANN ", "bob"]})
    plan = [{"op": "drop_duplicates", "subset": ["id", "n"]}, {"op": "strip_whitespace", "columns": ["n"]},
            {"op": "standardize_case", "column": "n", "mode": "lower"}]
    out, log = cl.apply_plan(df, plan)
    assert len(out) == 2 and log[-1]["op"] == "drop_duplicates"


def test_map_values_is_case_insensitive_and_leaves_unknown_alone():
    df = pd.DataFrame({"c": ["USA", " usa", "Mars"]})
    out, _ = cl.apply_plan(df, [{"op": "map_values", "column": "c", "mapping": {"usa": "United States"}}])
    assert out["c"].tolist() == ["United States", "United States", "Mars"]


def test_profile_mentions_the_problems(data):
    p = cl.profile(data[0])
    assert "Rows: 530" in p and "all-UPPER" in p and "leading/trailing spaces" in p


def test_provider_detection(monkeypatch):
    for k in ("LLM_PROVIDER", "GROQ_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert cl.get_provider() is None
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert cl.get_provider() == "gemini"
