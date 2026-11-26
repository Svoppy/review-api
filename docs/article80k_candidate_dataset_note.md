# Article 80k candidate dataset: build and audit note

Status: locally built candidate for further methodological work; not yet a frozen benchmark and not used to train or evaluate a model.

## Build

The candidate was built from the repository's existing processed snapshots with `scripts/build_article_benchmark.py`, random seed 42, and source targets of 20,000 records each for Perekrestok, RuReviews, and Wildberries, plus all locally available MAiDE-up records (19,985). The MAiDE-up authentic/fake classes were both retained in full. The resulting JSONL has 79,985 rows (about 61 MB), SHA-256 `d730951345508e53031a4069dbf1e988983fd8903f6e453692e1ed112ac9d9ec`.

Rebuild command:

```sh
PYTHONPATH=src .venv312/bin/python scripts/build_article_benchmark.py \
  --output data/processed/joint_reviews.article80k.candidate.jsonl \
  --audit-output reports/audit/joint_reviews.article80k.candidate.audit.json \
  --seed 42 \
  --source-target perekrestok=20000 \
  --source-target rureviews=20000 \
  --source-target wildberries=20000 \
  --source-target maide_up=19985 \
  --source-require maide_up:authenticity_label:authentic=9985 \
  --source-require maide_up:authenticity_label:fake=10000
```

## What is in it

| Source | Rows | Sentiment distribution (negative / neutral / positive) | Authenticity labels |
|---|---:|---:|---|
| Perekrestok | 20,000 | 861 / 621 / 18,518 | none |
| RuReviews | 20,000 | 10,040 / 20 / 9,940 | none |
| Wildberries | 20,000 | 3,366 / 1,670 / 14,964 | none |
| MAiDE-up | 19,985 | 9,985 / 0 / 10,000 | 9,985 authentic / 10,000 fake |

Thus the candidate contains 60,000 Russian e-commerce reviews and 19,985 MAiDE-up hospitality reviews. Language totals are 62,000 Russian, 2,000 each for English, French, German, Italian, Korean, Romanian, Spanish, and Turkish, plus 1,985 Chinese. The split currently recorded in the audit is 63,891 train / 7,966 validation / 8,128 test.

## Audit findings and limits

- The audit reports 1,806 exact-text duplicate rows and 1,983 normalized-text duplicate rows. There is no exact-text, normalized-text, or record-ID overlap across the recorded partitions. This does not establish product-, user-, author-, or time-held-out independence.
- Sentiment has 1,849 / 230 / 232 neutral examples in train / validation / test. The small neutral share is a material limitation; macro-F1 and per-class precision/recall should be primary, with neutral-class uncertainty reported. Do not rebalance the test set after inspecting results.
- Authenticity is labeled only for MAiDE-up (19,985 rows), not for the 60,000 e-commerce records. These labels are inherited from the source's authenticity/provenance task and must not be described as verified fake-review fraud labels for marketplace reviews.
- Source and domain are strongly entangled with label availability: authenticity is hospitality-only; Russian e-commerce has sentiment-only annotations. Aggregate multitask scores therefore cannot by themselves demonstrate cross-domain transfer or joint-task benefit.
- The source quotas intentionally equalize the three e-commerce sources; they do not estimate the natural prevalence of platforms or review classes. Report this as a constructed research benchmark, not a representative sample of all e-commerce reviews.
- The local MAiDE-up snapshot has 19,985 rows rather than the nominal 20,000 target; all available rows were included. Verify exact dataset version, license, and provenance against the upstream source before publication.

## Recommended next actions before using in the article

1. Freeze source snapshot identifiers and checksums, licensing/redistribution notes, preprocessing, sampling, and deduplication rules in a data card.
2. Produce a separate product-held-out split for e-commerce and a group-held-out split for MAiDE-up hotels; keep the current split only as a clearly named record/text-grouped diagnostic if needed.
3. Add independent, human-adjudicated authenticity labels from e-commerce sources, with annotation guide, annotator count, agreement, and adjudication. Until then, report authenticity results only on MAiDE-up and explicitly limit the claim.
4. Improve neutral sentiment coverage only using a documented sampling plan and source-aware train/validation design; do not alter the held-out test after model development.
5. Re-run the complete audit on the final frozen version, then train/evaluate under the preregistered protocol. The present audit and dataset are candidate-preparation artifacts, not experimental results.

The machine-readable audit is `reports/audit/joint_reviews.article80k.candidate.audit.json`.
