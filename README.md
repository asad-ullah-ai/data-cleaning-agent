# AI Data Cleaning Agent

Upload a messy CSV. An LLM reads a profile of the data and proposes a **cleaning plan**. You review it, approve it, and it runs. The model never writes or runs code: it can only pick from a fixed menu of safe operations, and the plan is validated before anything executes.

Because the messy data is generated from a clean table, every injected mistake is recorded. That means the agent can be **scored**: how many errors did it fix, and did it break anything that was already correct?

## How it works

1. **Profile**: plain pandas summarises every column (value shapes, case, spaces, ranges, repeated ids).
2. **Plan**: the LLM returns JSON steps such as `map_values`, `parse_dates`, `null_out_of_range`, `drop_duplicates`.
3. **Validate**: unknown operations or columns are rejected. A bad plan is sent back to the model once with the error.
4. **Execute**: our own pandas code runs the steps in a fixed safe order (duplicates last) and logs how many cells each step changed.
5. **Approve**: in the Streamlit app a human sees the plan before it runs.

Design choice: a whitelist of operations instead of "let the model write pandas code". Same idea as a SELECT-only validator for generated SQL: the model is useful, but the dangerous part stays in code I control.

## The test data

`make_data.py` builds 500 clean customers, then corrupts them (seeded, so it is reproducible) and adds 30 duplicate rows:

| Error type | Count | Fix is recoverable? |
|---|---|---|
| Mixed date formats | 150 | yes |
| Amounts as text (`$1,234.50`, `USD 10.00`) | 100 | yes |
| Country spelling variants (USA, U.S., us) | 80 | yes |
| Names in wrong case or with extra spaces | 30 | yes |
| Emails with wrong case or spaces | 10 | yes |
| Invalid emails | 15 | no: should be blanked |
| Impossible ages (250, -3) | 8 | no: should be blanked |
| Disguised missing ages (`N/A`, `-`) | 10 | no: should be blanked |
| Negative amounts | 10 | no: should be blanked |
| Duplicate rows | 30 | yes |

Rule for unrecoverable values: **blank them, never guess**.

## Scoring (`eval.py`)

- **Errors fixed**: an injected bad cell now matches the answer key.
- **Good cells damaged**: a cell that was right before cleaning but wrong after. This catches an over-eager cleaner.
- **Duplicates removed** and **real rows lost**.

| Run | Errors fixed | Good cells damaged | Duplicates removed |
|---|---|---|---|
| Do nothing (floor) | 3 / 413 | 9 / 2587 | 0 / 30 |
| Hand-written reference plan (ceiling of the executor) | 413 / 413 | 0 / 2587 | 30 / 30 |
| **LLM-written plan** (Groq `openai/gpt-oss-120b`) | **403 / 413 (97.6%)** | **0 / 2587** | **30 / 30** |

All three rows are measured; the plan the model wrote and its metrics are saved as `llm_plan_gpt-oss-120b.json` and `llm_metrics_gpt-oss-120b.json`. The floor's 9 "damaged" cells are name-case differences inside duplicate copies, which an uncleaned file naturally has. The reference plan shows the executor can reach 100%, so any gap in the LLM row comes from the model's planning, not from the code.

## What the AI got wrong

The model fixed every error type except one: the **10 negative amounts**. Its plan converted `amount` to numbers but never added a range check, so the negative values stayed. It did not damage any good cell and did not lose any real row.

This is a judgement call as well as a miss: a negative amount can be a legitimate refund. In this dataset the answer key treats them as errors, so they count against the model. A real deployment would confirm the rule with the data owner, which is why the app shows the plan for approval before running it.

The score is from one run on one dataset, so treat it as a demonstration, not a benchmark.

## Run it

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...            # free key from console.groq.com (or GEMINI_API_KEY / ANTHROPIC_API_KEY)
python eval.py                     # LLM plans the cleaning, then it is scored
python eval.py --reference         # hand-written plan, no API call
python eval.py --replay llm_plan_gpt-oss-120b.json   # re-run the saved plan, no API call
streamlit run app.py
pytest                             # 12 tests, no API key needed (the LLM is faked)
```

Never put an API key in the code or in chat. Use an environment variable, Colab's hidden input, or Streamlit Secrets.

## Files

- `cleaner.py`: profile, LLM planning, plan validation, safe executor
- `make_data.py`: clean data, corruption, error ledger
- `eval.py`: scoring and command line
- `app.py`: Streamlit app with a human approval step
- `test_cleaner.py`: tests for the executor, validation, retry, scoring and the app's key paths
- `colab_run_with_outputs.ipynb`: the Colab run that produced the LLM numbers above
- `llm_plan_gpt-oss-120b.json`, `llm_metrics_gpt-oss-120b.json`: the saved LLM plan and its scores

The `data/` folder is not stored here: `make_data.py` (or the first `python eval.py`) generates it, and the seed makes it identical every time.

## Limits (honest)

- The demo is one synthetic customer table. Real files have stranger problems.
- Only 9 operations are supported, and only the `email` validity check exists.
- Dates like `03/04/2024` are ambiguous; the plan carries a `dayfirst` setting that a human should confirm.
- Planning depends on the model. Free models can miss a variant or over-map a value, which is exactly what the scoring is for.
