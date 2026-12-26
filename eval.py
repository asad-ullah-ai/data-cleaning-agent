"""Score a cleaning run against the answer key (data/expected.csv) and the error ledger.

Usage:
  python eval.py                      # LLM plans the cleaning, then we score it
  python eval.py --reference          # score a hand-written reference plan (the ceiling for the executor)
  python eval.py --replay plan.json   # re-run a saved plan, no API calls
  python eval.py --dirty-only         # score doing nothing at all (the floor)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import cleaner
import make_data

DATA = "data"
RESULTS = "results"
NUMERIC = {"age", "amount"}


def reference_plan():
    """What a careful human would write for this dataset."""
    return [
        {"op": "replace_missing_tokens", "columns": ["age"], "tokens": ["N/A", "-", "unknown", "null"]},
        {"op": "strip_whitespace", "columns": ["name", "email", "country"]},
        {"op": "standardize_case", "column": "name", "mode": "title"},
        {"op": "standardize_case", "column": "email", "mode": "lower"},
        {"op": "map_values", "column": "country", "mapping": {
            "usa": "United States", "u.s.": "United States", "us": "United States",
            "uk": "United Kingdom", "u.k.": "United Kingdom", "great britain": "United Kingdom",
            "pk": "Pakistan", "de": "Germany", "deutschland": "Germany", "ca": "Canada", "in": "India",
            "united states": "United States", "united kingdom": "United Kingdom", "pakistan": "Pakistan",
            "germany": "Germany", "canada": "Canada", "india": "India"}},
        {"op": "parse_dates", "column": "signup_date", "dayfirst": True},
        {"op": "to_numeric", "column": "amount"},
        {"op": "null_invalid", "column": "email", "kind": "email"},
        {"op": "null_out_of_range", "column": "age", "min": 0, "max": 120},
        {"op": "null_out_of_range", "column": "amount", "min": 0},
        {"op": "drop_duplicates", "subset": ["customer_id"]},
    ]


def _same(a, b, col):
    a_na, b_na = pd.isna(a), pd.isna(b)
    if a_na or b_na:
        return bool(a_na and b_na)
    if col in NUMERIC:
        try:
            return abs(float(a) - float(b)) < 0.005
        except (TypeError, ValueError):
            return False
    return str(a) == str(b)


def score(cleaned: pd.DataFrame, dirty: pd.DataFrame, expected: pd.DataFrame, ledger: list) -> dict:
    """Cell-level scoring. 'Fixed' = an injected error now matches the answer key.
    'Damage' = a cell that was already right in the dirty file but is wrong after cleaning."""
    exp = expected.set_index("customer_id")
    cl = cleaned.drop_duplicates("customer_id").set_index("customer_id") if "customer_id" in cleaned else cleaned.iloc[0:0]
    dr = dirty.drop_duplicates("customer_id").set_index("customer_id")
    bad_cells = {(str(e["customer_id"]), e["column"]): e["type"] for e in ledger if e["column"] != "*"}
    by_type, fixed = {}, 0
    for (cid, col), kind in bad_cells.items():
        ok = cid in cl.index and col in cl.columns and _same(cl.at[cid, col], exp.at[cid, col], col)
        by_type.setdefault(kind, [0, 0])
        by_type[kind][1] += 1
        by_type[kind][0] += int(ok)
        fixed += int(ok)
    damage, checked = 0, 0
    for cid in exp.index:
        for col in exp.columns:
            if (cid, col) in bad_cells:
                continue
            checked += 1
            if cid not in cl.index or col not in cl.columns or not _same(cl.at[cid, col], exp.at[cid, col], col):
                damage += 1
    dup_rows_injected = sum(1 for e in ledger if e["type"] == "duplicate_row")
    dup_remaining = int(cleaned["customer_id"].duplicated().sum()) if "customer_id" in cleaned else -1
    return {
        "bad_cells": len(bad_cells), "fixed": fixed, "by_type": {k: tuple(v) for k, v in by_type.items()},
        "good_cells": checked, "damaged": damage,
        "dup_rows_injected": dup_rows_injected, "dup_removed": dup_rows_injected - max(dup_remaining, 0),
        "rows_expected": len(exp), "rows_missing": int(len(set(exp.index) - set(cl.index))),
    }


def print_report(s: dict):
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"  # noqa: E731
    print(f"\nInjected errors fixed:   {s['fixed']}/{s['bad_cells']}  ({pct(s['fixed'], s['bad_cells'])})")
    for k, (ok, n) in sorted(s["by_type"].items()):
        print(f"   {k:16s} {ok}/{n}")
    print(f"Duplicate rows removed:  {s['dup_removed']}/{s['dup_rows_injected']}")
    print(f"Good cells damaged:      {s['damaged']}/{s['good_cells']}  ({pct(s['damaged'], s['good_cells'])})")
    print(f"Real rows lost:          {s['rows_missing']}/{s['rows_expected']}")


def load_all():
    if not os.path.exists(f"{DATA}/dirty.csv"):
        make_data.main()
    dirty = cleaner.load_csv(f"{DATA}/dirty.csv")
    expected = cleaner.load_csv(f"{DATA}/expected.csv")
    with open(f"{DATA}/ledger.json") as f:
        ledger = json.load(f)
    return dirty, expected, ledger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--dirty-only", action="store_true")
    ap.add_argument("--replay", default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    if a.model:
        cleaner.MODEL = a.model
    dirty, expected, ledger = load_all()
    os.makedirs(RESULTS, exist_ok=True)
    tag = "llm"
    if a.dirty_only:
        cleaned, steps, tag = dirty, [], "dirty_only"
    elif a.reference:
        steps = cleaner.validate_plan({"steps": reference_plan()}, dirty)
        cleaned, log = cleaner.apply_plan(dirty, steps)
        tag = "reference"
    elif a.replay:
        with open(a.replay) as f:
            steps = cleaner.validate_plan({"steps": json.load(f)["steps"]}, dirty)
        cleaned, log = cleaner.apply_plan(dirty, steps)
        tag = "replay"
    else:
        res = cleaner.run_agent(dirty)
        if res["error"]:
            raise SystemExit(f"The model's plan was unusable: {res['error']}")
        steps, cleaned, log = res["steps"], res["cleaned"], res["log"]
        tag = (cleaner.MODEL or cleaner.PROVIDERS[cleaner.get_provider()]["model"]).replace("/", "_")
        print("Model notes:", res["notes"])
    if steps:
        print("\nPlan executed:")
        for e in log:
            print(f"  {e['op']:24s} {e['target']:28s} {e['changed']} {e['unit']}")
        with open(f"{RESULTS}/plan_{tag}.json", "w") as f:
            json.dump({"steps": steps}, f, indent=1)
    cleaned.to_csv(f"{RESULTS}/cleaned_{tag}.csv", index=False)
    s = score(cleaned, dirty, expected, ledger)
    print_report(s)
    with open(f"{RESULTS}/metrics_{tag}.json", "w") as f:
        json.dump(s, f, indent=1)


if __name__ == "__main__":
    main()
