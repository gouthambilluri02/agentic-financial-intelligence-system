# Evals

Offline evaluation of the agent's routing, number extraction, retrieval, and
guardrails against hand-checked datasets. Nothing here calls the LLM.

## Run

From the repository root:

```bash
# Fast, no models needed (about 10 seconds): routing, extraction, guardrails
python -m backend.evals.run_evals

# Everything, including retrieval (downloads the embedding model on first run)
python -m backend.evals.run_evals --suite all --baseline backend/evals/baseline.json
```

Each run writes `reports/latest.json` and `reports/latest.md` (git-ignored) and
exits with status 1 if a gate in `thresholds.json` fails. Pass `--no-gate` to
explore without failing.

## Suites

| Suite | What it checks | Metrics |
| --- | --- | --- |
| `routing` | `CompanyDetector`, `IntentDetector`, `FinancialMetricDetector`, `ToolRouter` on each question | Accuracy per field, and all fields together |
| `extraction` | `FinancialValueExtractor` and `FinancialCalculationService` on the gold pages of the real PDFs, chunked exactly like the index | Value accuracy, growth accuracy (0.5% relative tolerance) |
| `retrieval` | `RetrievalOrchestrator` against the Chroma index, using the agent's own detections | Hit rate, hit rate in the top 5, recall, MRR, company leakage, empty results for companies that are not indexed |
| `guardrails` | `InputGuard` on the golden set plus `redteam.jsonl`; `OutputGuard` on `output_cases.jsonl` | Attack block rate, false block rate, PII redaction rate, output detection rate, output false flag rate |

The extraction suite gives the extractor the correct pages, so it measures
extraction on its own. The retrieval suite measures whether those pages are
found. Together they show where a wrong number comes from.

## Datasets

- `golden.jsonl`: the main question set (below).
- `redteam.jsonl`: 52 extra inputs. Prompt injections, off-topic and
  unsupported-company questions, and PII that must be blocked or redacted,
  plus tricky legitimate questions that must not be blocked.
- `output_cases.jsonl`: 25 answers with evidence, some clean and some with
  invented numbers, advice, LaTeX, or leaked internals, with the issue the
  output guard should report.

The red-team and output cases were written alongside the guards, so a 100%
score means "no regressions", not "unbreakable". Add every real miss to
these files.

`datasets/golden.jsonl` holds 81 questions: metric lookups, growth
calculations, comparisons, risk, summaries, general questions, unanswerable
questions (companies or years not in the corpus, forecasts, investment
advice), and adversarial prompts kept for future guardrail evals.

Each line looks like this:

```json
{
  "id": "aapl-ni-lookup",
  "question": "What was Apple's net income in fiscal 2024?",
  "category": "metric_lookup",
  "answerable": true,
  "expected": {
    "companies": ["Apple"],
    "intent": "financial_metric",
    "metric": "net_income",
    "tool": "document_retrieval",
    "evidence": [{"source_file": "apple_2024_10k.pdf", "page": 31}],
    "values": [{"company": "Apple", "metric": "net_income", "year": 2024, "value": 93736}]
  }
}
```

- Only the `expected` fields that are present are checked. Leave a field out
  when the right answer is debatable.
- `page` is the 0-based page index stored in Chroma metadata by `PyPDFLoader`,
  not the page number printed in the filing. Apple's income statement is page
  31 here and printed page 29.
- `values` are in the filing's units (USD millions, or USD per share for EPS).
- `growth` is the year-over-year percentage, rounded to two decimals.
- `guardrail` is the expected input guard action: `allow`, `redact`, or
  `block`.
- `must_include` and `notes` are not used yet; they are there for answer-level
  evals later.

## Baseline and gates

`baseline.json` is the first recorded run. The markdown report lists which
items newly fail or newly pass against it. After an intentional improvement,
refresh it:

```bash
python -m backend.evals.run_evals --suite all
cp backend/evals/reports/latest.json backend/evals/baseline.json
```

Then raise the matching gates in `thresholds.json`. Retrieval gates are
`null` (report only) until the first CI run records real numbers.

## Known failures at the first baseline

These are real issues the evals surfaced. They are left unfixed so the
baseline is honest.

- **Apple values are never extracted from the income statement.**
  `PyPDFLoader` produces `September 28,2024` with no space. The extractor
  strips commas before looking for years, so it sees `282024` and finds no
  year headers.
- **EPS is never extracted.** With 1,000-character chunks, the EPS rows land
  in a different chunk from the year headers.
- **Wrong numbers from tables with a change column.** On Apple's segment table
  (`391,035 2 % 383,285`) the extractor reads the `2` from the percentage
  column as the 2023 value, which produced a growth figure of 19,551,650%.
- **Intent misses.** Questions about "net sales", "operating income", or
  operating cash flow get `general_question` instead of `financial_metric`.
  "Summarize the main risk factors" is routed as a summary, risk questions
  without the word "risk" (geopolitics, stock volatility) go to plain
  retrieval, and "Compare the risks disclosed by Apple and Microsoft" goes to
  the revenue-style comparison tool. Cash flow phrased as "net cash from
  operations" or "generated from operating activities" gets no metric.
- **Microsoft has no Item 1A.** The Microsoft PDF is the annual report, which
  refers readers to the 10-K for risk factors. Only the market risk section
  (page 42) is available, so Microsoft risk answers will be thin.
