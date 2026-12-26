"""Build a clean customer table, then deliberately corrupt it and keep a ledger of every injected error.

Outputs (in data/):
  dirty.csv     - what the agent sees
  expected.csv  - what a perfect cleaner would produce (unrecoverable cells are blank)
  ledger.json   - every injected error: customer_id, column, type
"""
import json
import os
import random
from datetime import date, timedelta

import pandas as pd

SEED = 7
N = 500
OUT = "data"

FIRST = ["Ayesha", "Bilal", "Carla", "Daniel", "Elena", "Farhan", "Grace", "Hamza", "Irene", "Jamal", "Kiran", "Liam",
         "Maria", "Nadia", "Omar", "Priya", "Qasim", "Rosa", "Sana", "Tariq", "Uma", "Victor", "Wasim", "Xenia", "Yusuf", "Zara"]
LAST = ["Khan", "Ahmed", "Smith", "Garcia", "Muller", "Patel", "Brown", "Ali", "Singh", "Lopez", "Wilson", "Raza",
        "Taylor", "Malik", "Davies", "Shah", "Clark", "Iqbal", "Baker", "Hussain"]
DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "example.org"]
COUNTRIES = ["United States", "United Kingdom", "Pakistan", "Germany", "Canada", "India"]
VARIANTS = {
    "United States": ["USA", "U.S.", "united states", "US"],
    "United Kingdom": ["UK", "U.K.", "united kingdom", "Great Britain"],
    "Pakistan": ["PK", "pakistan", "PAKISTAN"],
    "Germany": ["DE", "germany", "Deutschland"],
    "Canada": ["CA", "canada", "CANADA"],
    "India": ["IN", "india", "INDIA"],
}
COLUMNS = ["customer_id", "name", "email", "signup_date", "country", "age", "amount"]


def build_clean(rng):
    rows = []
    start = date(2022, 1, 1)
    for i in range(N):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        cid = 1001 + i
        rows.append({
            "customer_id": str(cid), "name": f"{first} {last}",
            "email": f"{first.lower()}.{last.lower()}{cid}@{rng.choice(DOMAINS)}",
            "signup_date": (start + timedelta(days=rng.randint(0, 1460))).isoformat(),
            "country": rng.choice(COUNTRIES), "age": str(rng.randint(18, 75)),
            "amount": f"{rng.uniform(5, 2500):.2f}",
        })
    return rows


def reformat_date(iso, rng):
    d = date.fromisoformat(iso)
    styles = ["%B %d, %Y", "%d-%b-%Y"] + (["%d/%m/%Y"] if d.day >= 13 else [])  # slash style only when unambiguous
    return d.strftime(rng.choice(styles))


def main():
    rng = random.Random(SEED)
    clean = build_clean(rng)
    dirty = [dict(r) for r in clean]
    expected = [dict(r) for r in clean]
    ledger = []

    def pick(k):
        return rng.sample(range(N), k)

    def log(i, col, kind):
        ledger.append({"customer_id": clean[i]["customer_id"], "column": col, "type": kind})

    # names: stray spaces / wrong case (recoverable)
    for i in pick(30):
        n = clean[i]["name"]
        dirty[i]["name"] = rng.choice([n.upper(), n.lower(), f"  {n}  ", n.replace(" ", "   ")])
        log(i, "name", "name_format")
    # emails: invalid (unrecoverable -> blank) and messy case/spaces (recoverable)
    idx = pick(25)
    for i in idx[:15]:
        e = clean[i]["email"]
        dirty[i]["email"] = rng.choice([e.replace("@", ""), e.replace("@", "@@"), e.split("@")[0] + "@", e.rsplit(".", 1)[0]])
        expected[i]["email"] = ""
        log(i, "email", "invalid_email")
    for i in idx[15:]:
        e = clean[i]["email"]
        dirty[i]["email"] = rng.choice([f" {e.upper()} ", e.upper(), f"{e} "])
        log(i, "email", "email_format")
    # dates: mixed formats (recoverable)
    for i in pick(150):
        dirty[i]["signup_date"] = reformat_date(clean[i]["signup_date"], rng)
        log(i, "signup_date", "date_format")
    # countries: variants (recoverable)
    for i in pick(80):
        dirty[i]["country"] = rng.choice(VARIANTS[clean[i]["country"]])
        log(i, "country", "country_variant")
    # age: impossible values and disguised missing (both unrecoverable -> blank)
    idx = pick(18)
    for i in idx[:8]:
        dirty[i]["age"] = rng.choice(["250", "999", "-3", "180", "130"])
        expected[i]["age"] = ""
        log(i, "age", "age_outlier")
    for i in idx[8:]:
        dirty[i]["age"] = rng.choice(["N/A", "-", "", "unknown", "null"])
        expected[i]["age"] = ""
        log(i, "age", "missing_token")
    # amounts: text with symbols (recoverable) and negatives (unrecoverable -> blank)
    idx = pick(110)
    for i in idx[:100]:
        v = float(clean[i]["amount"])
        dirty[i]["amount"] = rng.choice([f"${v:,.2f}", f"USD {v:,.2f}", f"{v:,.2f} $"])
        log(i, "amount", "amount_text")
    for i in idx[100:]:
        dirty[i]["amount"] = f"-{clean[i]['amount']}"
        expected[i]["amount"] = ""
        log(i, "amount", "negative_amount")

    # duplicate rows: 30 copies, half with cosmetic differences
    dup_src = rng.sample(range(N), 30)
    extra = []
    for k, i in enumerate(dup_src):
        copy = dict(dirty[i])
        if k % 2:
            copy["name"] = rng.choice([copy["name"].upper(), f" {copy['name']} ", copy["name"].lower()])
        extra.append(copy)
        ledger.append({"customer_id": clean[i]["customer_id"], "column": "*", "type": "duplicate_row"})
    all_rows = dirty + extra
    rng.shuffle(all_rows)

    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(all_rows, columns=COLUMNS).to_csv(f"{OUT}/dirty.csv", index=False)
    pd.DataFrame(expected, columns=COLUMNS).to_csv(f"{OUT}/expected.csv", index=False)
    with open(f"{OUT}/ledger.json", "w") as f:
        json.dump(ledger, f, indent=1)
    cells = [e for e in ledger if e["column"] != "*"]
    print(f"Wrote {len(all_rows)} dirty rows ({N} real + {len(extra)} duplicates); {len(cells)} corrupted cells + {len(extra)} duplicate rows")


if __name__ == "__main__":
    main()
