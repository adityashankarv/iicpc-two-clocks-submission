# Eval set sources and licences

`data/eval_set.jsonl` is a frozen, committed sample built by `scripts/make_eval_set.py`
(seed 1234). It is never regenerated during a benchmark run; its SHA-256 is recorded in
every results `meta.json`.

| Subset | Source | Licence | Rows used |
| --- | --- | --- | --- |
| `gsm8k` | OpenAI grade-school-math, `grade_school_math/data/test.jsonl` (https://github.com/openai/grade-school-math), source file SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` | MIT (c) 2021 OpenAI | 40 of 1319 |
| `humaneval` | OpenAI human-eval, `data/HumanEval.jsonl.gz` (https://github.com/openai/human-eval), source file SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` | MIT (c) OpenAI | 20 of 164 |

GSM8K rows keep the gold numeric answer, so each run reports GSM8K accuracy as a quality
score. HumanEval rows are used for speed and exact-match only; generated code is **not
executed** (pass@1 is NOT RUN).
