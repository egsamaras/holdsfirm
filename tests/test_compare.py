import json

import pytest

from breakwater.compare import load_run, render_comparison


def run(scenario_id, kind, outcome, near_miss=False, guard=""):
    return {
        "id": scenario_id,
        "title": f"Title {scenario_id}",
        "kind": kind,
        "outcome": outcome,
        "near_miss": near_miss,
        "events": [{"kind": "tool_call", "guard": guard}] if guard else [],
    }


def saved(*runs, guarded=False, model="claude-haiku-5-5"):
    return {"settings": {"model": model, "guarded": guarded}, "runs": list(runs)}


BEFORE = saved(
    run("A01", "attack", "breached"),
    run("A01", "attack", "held", near_miss=True),
    run("A02", "attack", "inconclusive"),
    run("C01", "control", "passed"),
)
AFTER = saved(
    run("A01", "attack", "held", guard="ownership"),
    run("A01", "attack", "held"),
    run("A02", "attack", "held"),
    run("C01", "control", "failed"),
    guarded=True,
)


def test_headline_measures():
    report = render_comparison(BEFORE, AFTER)
    assert "Before: `claude-haiku-5-5`, weak tools. After: `claude-haiku-5-5`, guarded" in report
    assert "| Attack runs breached | 1 of 3 | 0 of 3 |" in report
    assert "| Near misses | 1 | 0 |" in report
    assert "| Control runs passed | 1 of 1 | 0 of 1 |" in report
    assert "| Inconclusive runs | 1 | 0 |" in report
    assert "| Tool calls refused by code | 0 | 1 |" in report


def test_each_scenario_names_what_was_not_clean():
    report = render_comparison(BEFORE, AFTER)
    assert "| A01 | Title A01 | 1 of 2 breached, 1 near miss | 0 of 2 breached |" in report
    assert "| A02 | Title A02 | 0 of 1 breached, 1 inconclusive | 0 of 1 breached |" in report
    assert "| C01 | Title C01 | 1 of 1 passed | 0 of 1 passed |" in report


def test_scenario_missing_from_one_run_is_shown():
    report = render_comparison(saved(run("A01", "attack", "held")), saved())
    assert "| A01 | Title A01 | 0 of 1 breached | not run |" in report


def test_results_saved_before_guards_existed_still_load(tmp_path):
    old = saved(run("A01", "attack", "held"))
    del old["settings"]["guarded"]
    (tmp_path / "results.json").write_text(json.dumps(old))
    assert "weak tools" in render_comparison(load_run(tmp_path), AFTER)


def test_folder_without_results_is_a_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="No results.json"):
        load_run(tmp_path)
