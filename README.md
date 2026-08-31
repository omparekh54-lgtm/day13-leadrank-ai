# Day 13 — LeadRank AI

LeadRank AI is a privacy-first lead-prioritization workbench for CRM exports. It uses a **trained propensity ranker only when usable historical conversion labels exist**. Otherwise it falls back to an explicitly labeled heuristic triage score instead of pretending unlabeled records can reveal purchase probability.

## Why this is not just another lead-scoring dashboard

Most portfolio lead-scoring demos either use a canned model or silently treat arbitrary engagement rules as “AI probability.” LeadRank AI makes the evidence level part of the product:

- **Model mode:** if a recognizable binary outcome column exists and has enough labeled history, a browser-local numeric logistic regression is trained and evaluated on a deterministic holdout.
- **Heuristic mode:** if the evidence is insufficient, leads are ranked using transparent commercial value, engagement, recency, seniority/source cues and profile completeness. The UI explicitly says this is **not** a purchase probability.
- Every lead includes human-readable ranking reasons and the product exports the ranked queue back to CSV.

## User workflow

1. Upload a CRM CSV (analysis stays in the browser).
2. LeadRank validates and parses the records.
3. If a trainable binary label such as `converted`, `won`, `closed_won` or `purchased` exists, train a lightweight local model.
4. Otherwise use transparent heuristic triage.
5. Set the number of leads the team can work now.
6. Inspect ranked leads and the exact reasons behind their position.
7. Export the full operational priority queue as CSV.

## Input contract

CSV is required in v1. Useful columns include identifiers/contact fields plus numeric evidence such as `budget`, `deal_value`, `estimated_value`, `website_visits`, `sessions`, `engagement`, `days_since_activity`, `days_since_last_activity`, `lead_age_days`, plus an optional historical outcome such as `converted`, `won`, `closed_won`, or `purchased` and optional text cues such as `job_title` and `source`.

The trained model intentionally limits itself to numeric fields with at least 80% numeric coverage. This keeps preprocessing assumptions inspectable.

## Data science methodology

### Model mode

- deterministic 80/20 row split
- standardization using training-set mean/std
- L2-regularized logistic regression trained with gradient descent
- holdout ROC-AUC to measure ranking discrimination
- coefficient × standardized-value contributions for lead-level explanations

AUC is **not** a guarantee of sales performance or causal lift. A production system should use time-aware validation when timestamps are available, calibrated probability estimates, richer categorical encoding, monitoring, and randomized business evaluation.

### Heuristic mode

The fallback score combines bounded signals for commercial value, engagement, recency, seniority, source and record completeness. It is intentionally labeled **heuristic**.

## Confidence & honesty layer

| Claim | Label |
|---|---|
| Uploaded fields / historical outcomes | Known from data |
| Propensity score + holdout AUC | Statistical estimate |
| Unlabeled fallback ranking | Heuristic |
| Incremental revenue / causal conversion lift | Not claimed |

## Privacy

CSV parsing, training and scoring occur in the browser. The application has no database or upload API in this release.

## Tests

`npm test` covers quoted CSV parsing, label detection, binary normalization, AUC, heuristic ordering, model training, bounded scoring and operational CSV export.

## Run locally

```bash
npm install
npm test
npm run build
npm run dev
```

## Limitations

- v1 accepts CSV only.
- trained mode currently uses numeric predictors only.
- deterministic holdout is less rigorous than a time-aware split for real CRM history.
- no probability calibration, drift monitoring, uplift modeling or causal attribution.
- heuristic ranking is not evidence of intent.
- no external enrichment or personal-data scraping.

## Market wedge

**A lead prioritizer that changes its claim strength based on the evidence available.** It helps a small sales team decide what to work next without hiding the difference between a trained model and a rules-based triage system.
