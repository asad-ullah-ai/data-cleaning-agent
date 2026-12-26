"""AI data-cleaning agent.

1. profile(df)          deterministic summary of every column (shapes, top values, ranges)
2. make_plan(df, llm)   the LLM reads the profile and returns a cleaning PLAN as JSON
3. validate_plan(...)   the plan may only use whitelisted operations on existing columns
4. apply_plan(df, plan) our own pandas code executes the plan and logs every change

The LLM never writes or runs code: it only picks from a fixed menu of safe operations.
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd

PROVIDERS = {
    "anthropic": {"key": "ANTHROPIC_API_KEY", "model": "claude-haiku-5-5", "base_url": None},
    "groq": {"key": "GROQ_API_KEY", "model": "openai/gpt-oss-120b", "base_url": "https://api.groq.com/openai/v1"},
    "gemini": {"key": "GEMINI_API_KEY", "model": "gemini-2.5-flash", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
}
MODEL = os.environ.get("LLM_MODEL")

# Operations run in this fixed order no matter how the model lists them (duplicates last).
OP_ORDER = ["replace_missing_tokens", "strip_whitespace", "standardize_case", "map_values", "parse_dates",
            "to_numeric", "null_invalid", "null_out_of_range", "drop_duplicates"]

SYSTEM = """You are a data-cleaning planner. You are given a profile of a CSV file. Reply with ONLY a JSON object
in a ```json block: {"steps": [ ... ], "notes": "one short sentence"}.
Each step is one of these operations (use exactly these names and keys):
- {"op": "replace_missing_tokens", "columns": [..], "tokens": ["N/A", "-", ...]}   disguised missing values -> blank
- {"op": "strip_whitespace", "columns": [..]}                                      trim and collapse spaces
- {"op": "standardize_case", "column": "c", "mode": "title" | "lower" | "upper"}
- {"op": "map_values", "column": "c", "mapping": {"usa": "United States", ...}}    keys lower-case; fixes spelling variants
- {"op": "parse_dates", "column": "c", "dayfirst": true|false}                      any date text -> YYYY-MM-DD
- {"op": "to_numeric", "column": "c"}                                               removes currency symbols and commas
- {"op": "null_invalid", "column": "c", "kind": "email"}                            invalid values -> blank
- {"op": "null_out_of_range", "column": "c", "min": 0, "max": 120}                  impossible numbers -> blank
- {"op": "drop_duplicates", "subset": [..]}                                         keep the first of repeated rows
Rules: only fix problems you can see in the profile. Never invent values. If a value is wrong and cannot be
recovered, blank it instead of guessing. For map_values, map EVERY variant you see to one canonical spelling.
Use drop_duplicates with a key column (such as an id) when the profile shows repeated ids."""


# ---------------------------------------------------------------- loading and profiling
def load_csv(source) -> pd.DataFrame:
    """Read everything as text so nothing is silently converted; blanks stay blank."""
    return pd.read_csv(source, dtype=str, keep_default_na=False).replace({"": np.nan})


def _shape(v: str) -> str:
    s = re.sub(r"[A-Za-z]+", "a", str(v))
    return re.sub(r"\d+", "9", s)


def profile(df: pd.DataFrame, max_values: int = 15) -> str:
    """Plain-text profile the LLM can read: shapes of values, frequent values, numeric range."""
    lines = [f"Rows: {len(df)}   Columns: {len(df.columns)}"]
    lines.append(f"Fully identical rows: {int(df.duplicated().sum())}")
    for c in df.columns:
        s = df[c]
        nn = s.dropna().astype(str)
        lines.append(f"\nColumn '{c}': {len(nn)} non-blank, {len(s) - len(nn)} blank, {nn.nunique()} unique")
        if nn.nunique() < len(nn):
            lines.append(f"  repeated values: {int((nn.value_counts() > 1).sum())} values appear more than once")
        shapes = nn.map(_shape).value_counts().head(6)
        lines.append("  value shapes (a=letters, 9=digits): " + "; ".join(
            f"'{sh}' x{n} e.g. {nn[nn.map(_shape) == sh].iloc[0]!r}" for sh, n in shapes.items()))
        if nn.nunique() <= 40:
            lines.append("  all values: " + ", ".join(f"{v!r}x{n}" for v, n in nn.value_counts().items()))
        else:
            rare = nn.value_counts(ascending=True).head(max_values).index.tolist()
            lines.append(f"  sample of unusual values: {rare}")
        num = pd.to_numeric(nn.str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
        if num.notna().mean() > 0.6:
            lines.append(f"  numeric-looking range after stripping symbols: min {num.min():g}, max {num.max():g}")
        letters = nn[nn.str.contains(r"[A-Za-z]", regex=True)]
        if len(letters):
            up, lo = int(letters.map(lambda v: v == v.upper()).sum()), int(letters.map(lambda v: v == v.lower()).sum())
            lines.append(f"  letter case: {up} all-UPPER, {lo} all-lower, {len(letters) - up - lo} mixed/Title")
        pad = int((nn != nn.str.strip()).sum())
        if pad:
            lines.append(f"  {pad} values have leading/trailing spaces")
    return "\n".join(lines)


# ---------------------------------------------------------------- LLM planning
def get_provider():
    forced = os.environ.get("LLM_PROVIDER")
    if forced:
        return forced
    for name, cfg in PROVIDERS.items():
        if os.environ.get(cfg["key"]):
            return name
    return None


def _with_retry(fn, tries: int = 4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            limited = getattr(e, "status_code", None) == 429 or "RateLimit" in type(e).__name__
            if not limited or i == tries - 1:
                raise
            time.sleep(8 * (i + 1))


def call_llm(messages) -> str:
    provider = get_provider()
    if provider not in PROVIDERS:
        raise RuntimeError("No API key found. Set GROQ_API_KEY, GEMINI_API_KEY or ANTHROPIC_API_KEY.")
    cfg = PROVIDERS[provider]
    model = MODEL or cfg["model"]
    base_url = os.environ.get("LLM_BASE_URL") or cfg["base_url"]
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()
        resp = _with_retry(lambda: client.messages.create(model=model, max_tokens=3000, system=SYSTEM, messages=messages))
        return resp.content[0].text
    from openai import OpenAI

    client = OpenAI(api_key=os.environ[cfg["key"]], base_url=base_url)
    msgs = [{"role": "system", "content": SYSTEM}] + messages
    resp = _with_retry(lambda: client.chat.completions.create(model=model, messages=msgs, max_tokens=4000, temperature=0))
    return resp.choices[0].message.content or ""


def parse_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    body = (m.group(1) if m else text).strip()
    if not body.startswith("{"):
        a, b = body.find("{"), body.rfind("}")
        if a == -1 or b == -1:
            raise ValueError("No JSON object found in the reply.")
        body = body[a:b + 1]
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("The reply is JSON but not an object.")
    return data


# ---------------------------------------------------------------- plan validation
def _cols(step, key, df):
    cols = step.get(key)
    if isinstance(cols, str):
        cols = [cols]
    if not isinstance(cols, list) or not cols:
        raise ValueError(f"{step['op']}: '{key}' must be a non-empty list of column names")
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"{step['op']}: unknown column '{c}'. Columns are: {list(df.columns)}")
    return cols


def validate_plan(plan: dict, df: pd.DataFrame) -> list:
    """Return a clean list of steps or raise ValueError. Anything outside the whitelist is rejected."""
    steps = plan.get("steps")
    if not isinstance(steps, list):
        raise ValueError("The plan needs a 'steps' list.")
    if len(steps) > 40:
        raise ValueError("Too many steps (max 40).")
    clean = []
    for st in steps:
        if not isinstance(st, dict) or st.get("op") not in OP_ORDER:
            raise ValueError(f"Unknown operation: {st.get('op') if isinstance(st, dict) else st!r}. Allowed: {OP_ORDER}")
        op = st["op"]
        if op in ("replace_missing_tokens", "strip_whitespace"):
            out = {"op": op, "columns": _cols(st, "columns", df)}
            if op == "replace_missing_tokens":
                toks = st.get("tokens")
                if not isinstance(toks, list) or not all(isinstance(t, str) for t in toks):
                    raise ValueError("replace_missing_tokens: 'tokens' must be a list of strings")
                out["tokens"] = toks
        elif op == "standardize_case":
            if st.get("mode") not in ("title", "lower", "upper"):
                raise ValueError("standardize_case: mode must be title, lower or upper")
            out = {"op": op, "column": _cols(st, "column", df)[0], "mode": st["mode"]}
        elif op == "map_values":
            mp = st.get("mapping")
            if not isinstance(mp, dict) or not mp or len(mp) > 300 or not all(isinstance(k, str) and isinstance(v, str) for k, v in mp.items()):
                raise ValueError("map_values: 'mapping' must be a non-empty object of text to text (max 300 entries)")
            out = {"op": op, "column": _cols(st, "column", df)[0], "mapping": mp}
        elif op == "parse_dates":
            out = {"op": op, "column": _cols(st, "column", df)[0], "dayfirst": bool(st.get("dayfirst", True))}
        elif op == "to_numeric":
            out = {"op": op, "column": _cols(st, "column", df)[0]}
        elif op == "null_invalid":
            if st.get("kind") != "email":
                raise ValueError("null_invalid: only kind 'email' is supported")
            out = {"op": op, "column": _cols(st, "column", df)[0], "kind": "email"}
        elif op == "null_out_of_range":
            lo, hi = st.get("min"), st.get("max")
            for v in (lo, hi):
                if v is not None and not isinstance(v, (int, float)):
                    raise ValueError("null_out_of_range: min and max must be numbers")
            if lo is None and hi is None:
                raise ValueError("null_out_of_range: give min and/or max")
            out = {"op": op, "column": _cols(st, "column", df)[0], "min": lo, "max": hi}
        else:  # drop_duplicates
            sub = st.get("subset")
            out = {"op": op, "subset": _cols(st, "subset", df) if sub else list(df.columns)}
        clean.append(out)
    return clean


# ---------------------------------------------------------------- execution
EMAIL_RE = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


def _canon(v):
    """Compare values by meaning: the text '123.45' and the number 123.45 are the same cell value."""
    if pd.isna(v):
        return None
    try:
        return float(str(v).strip())
    except ValueError:
        return str(v)


def _changed(before: pd.Series, after: pd.Series) -> int:
    b, a = before.reset_index(drop=True), after.reset_index(drop=True)
    return int(sum(_canon(x) != _canon(y) for x, y in zip(b, a)))


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")


def _apply_step(df: pd.DataFrame, st: dict):
    """Run one validated step. Returns (new_df, human-readable log entry)."""
    op = st["op"]
    df = df.copy()
    if op == "drop_duplicates":
        key = df[st["subset"]].apply(lambda col: col.astype("string").str.strip().str.lower()).fillna("")
        mask = key.duplicated(keep="first")
        out = df[~mask].reset_index(drop=True)
        return out, {"op": op, "target": ",".join(st["subset"]), "changed": int(mask.sum()), "unit": "rows dropped"}
    targets = st.get("columns") or [st["column"]]
    total = 0
    for c in targets:
        before = df[c].copy()
        s = df[c]
        if op == "replace_missing_tokens":
            toks = {t.strip().lower() for t in st["tokens"]}
            st_s = s.astype("string").str.strip().str.lower()
            df[c] = s.mask(st_s.isin(toks) | (st_s == ""))
        elif op == "strip_whitespace":
            df[c] = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        elif op == "standardize_case":
            t = s.astype("string")
            df[c] = {"title": t.str.title(), "lower": t.str.lower(), "upper": t.str.upper()}[st["mode"]]
        elif op == "map_values":
            mp = {k.strip().lower(): v for k, v in st["mapping"].items()}
            key = s.astype("string").str.strip().str.lower()
            df[c] = key.map(mp).fillna(s)
        elif op == "parse_dates":
            t = s.astype("string").str.strip()
            iso = t.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)  # ISO dates are unambiguous: never let dayfirst swap them
            parsed = pd.Series(pd.NaT, index=t.index, dtype="datetime64[ns]")
            if iso.any():
                parsed[iso] = pd.to_datetime(t[iso], format="%Y-%m-%d", errors="coerce")
            rest = t.notna() & ~iso
            if rest.any():
                parsed[rest] = pd.to_datetime(t[rest], format="mixed", dayfirst=st.get("dayfirst", True), errors="coerce")
            df[c] = parsed.dt.strftime("%Y-%m-%d")
        elif op == "to_numeric":
            df[c] = _num(s)
        elif op == "null_invalid":
            t = s.astype("string").str.strip()
            df[c] = s.mask(t.notna() & ~t.str.match(EMAIL_RE, na=False))
        elif op == "null_out_of_range":
            n = _num(s)
            bad = pd.Series(False, index=n.index)
            if st.get("min") is not None:
                bad |= n < st["min"]
            if st.get("max") is not None:
                bad |= n > st["max"]
            df[c] = n.mask(bad)
        total += _changed(before.astype("object"), df[c].astype("object"))
    return df, {"op": op, "target": ",".join(targets), "changed": total, "unit": "cells changed"}


def apply_plan(df: pd.DataFrame, steps: list):
    """Execute validated steps in the safe fixed order. Returns (cleaned_df, log)."""
    ordered = sorted(steps, key=lambda s: OP_ORDER.index(s["op"]))
    log = []
    for st in ordered:
        df, entry = _apply_step(df, st)
        log.append(entry)
    return df, log


# ---------------------------------------------------------------- the agent
def make_plan(df: pd.DataFrame, llm=None, max_retries: int = 1):
    """Ask the model for a plan; if it is unusable, show it the error once. Returns (steps, notes, error)."""
    llm = llm or call_llm
    messages = [{"role": "user", "content": "Data profile:\n\n" + profile(df)}]
    err = None
    for _ in range(max_retries + 1):
        reply = llm(messages)
        try:
            plan = parse_json(reply)
            return validate_plan(plan, df), str(plan.get("notes", "")), None
        except Exception as e:  # noqa: BLE001 - fed back to the model
            err = f"{type(e).__name__}: {e}"
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That plan could not be used ({err}). Return only the corrected JSON."}]
    return [], "", err


def run_agent(df: pd.DataFrame, llm=None) -> dict:
    steps, notes, err = make_plan(df, llm)
    if err:
        return {"steps": [], "notes": notes, "log": [], "cleaned": df, "error": err}
    cleaned, log = apply_plan(df, steps)
    return {"steps": steps, "notes": notes, "log": log, "cleaned": cleaned, "error": None}
