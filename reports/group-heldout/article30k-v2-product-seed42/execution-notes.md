# article30k-v2 preparation record

## Status

The corrected corpus and product-held-out partitions are materialized. An
authorized one-epoch engineering pilot completed on MPS using seed 11 and the
ordinary text-disjoint split. It is not a confirmatory experiment and its
metrics are not article results. The legacy corpus, legacy reports, checkpoints,
and `models/latest` were not changed.

## Frozen data inputs

| Artifact | Records | SHA-256 |
|---|---:|---|
| Raw RuReviews source `data/raw/rureviews/women-clothing-accessories.3-class.balanced.csv` | 90,000 rows; 1 empty review excluded | `db226708d966a1506560136ef85b33ea326eaf6119465d4b1edb5bf9395330fd` |
| Normalized RuReviews v2 `data/processed/rureviews.v2.jsonl` | 89,999 | `1655cbf6cb8a24ea891a61d8d992bb34b035671d376f0d551ec6f579cfce6ad3` |
| Article corpus v2 `data/processed/joint_reviews.article30k.v2.jsonl` | 30,000 | `9467a71a8f3eb0909a13bc4d2f2a28e19e35b323e5686129454f4f887d3d87d1` |

The source typo `neautral` is normalized to `neutral`. RuReviews v2 contains
30,000 negative, 30,000 neutral, and 29,999 positive reviews; one empty raw
review row was skipped with an aggregate warning. No review text is copied into
this record.

The 30,000-row sample retains the prior source quotas: 10,000 Perekrestok,
3,000 RuReviews, 7,000 MAiDE-up, and 10,000 Wildberries. Seed: 42. The
RuReviews sample contains 1,026 negative, 1,004 neutral, and 970 positive
examples. The combined sentiment labels are imbalanced by source; report
source-level support rather than treating this corpus as globally balanced.
Authenticity/provenance labels remain available only for MAiDE-up hotel-review
examples and mean human-authored versus AI-generated text, not deceptive versus
genuine e-commerce reviews.

## Product-held-out split

The partition was produced from the v2 corpus with `product_id`, seed 42, and
explicit `--missing-group drop`. RuReviews has no product IDs, so all 3,000 of
its records are excluded from this product-held-out experiment (but remain in
the v2 corpus). The 27,000 retained rows partition into train 20,987, valid
2,580, and test 3,433. The current audit at
`reports/group-heldout/article30k-v2-product-seed42-summary/audit.json` reports
zero overlap in source-scoped product IDs, normalized text, and connected
components, and includes group-size summaries. Its SHA-256 is
`90533edfec2b13c27fa2a061dc9d0329b5e60eb6350096a54a530e8e3ae51f08`.

Therefore this split cannot support a RuReviews result. In addition, the
one-epoch pilot used the ordinary seed-42 random split over the same full v2
corpus. Reconstructing that split and matching source-scoped record IDs shows
that 2,718 of the 3,433 product-heldout test rows were in pilot training, 348
were in pilot validation, and 367 were in pilot test. The product-heldout
partition is structurally valid but its test set is now contaminated by prior
model development; do not present it as a pristine confirmatory test. A future
test must use newly collected, independently held-out entities/data not used
by the pilot, or be explicitly labeled exploratory. Evaluate RuReviews
separately on a text-grouped holdout; do not merge its scores or describe the
product-held-out result as covering all four sources.

## Matched architecture subset (engineering only)

The common-label builder materialized all 7,000 MAiDE-up records with both
sentiment and human-vs-AI provenance labels at
`data/processed/joint_reviews.article30k.v2.matched-both-labels.jsonl`.
Its SHA-256 is
`35cb5b1e53912d671cb0c9f7b10332882ada68e72c8e10b0a951935fba2b21fa`.
An entity-heldout split was generated directly from this subset:
5,683 train / 602 validation / 715 test, with no product, normalized-text, or
component overlap. However, all 715 test rows were exposed in the earlier
random-split pilot (563 train / 73 validation / 79 test). This split is only
for engineering or explicitly exploratory retraining; it cannot provide a
confirmatory test result.

## Mandatory gates before training

1. The user selected a matched architecture comparison. Before any smoke or
   confirmatory run, verify the matched config uses the common-label input,
   seeded no-replacement sampler, same per-task loss coefficient, exact row
   order, optimizer-step schedule, shared head architecture, and last-step
   checkpoint policy. Current full-corpus pipeline results are not an isolated
   architecture effect.
2. Pin and record the exact XLM-R and tokenizer Hub revision. The current model
   name alone does not identify an immutable checkpoint revision.
3. Freeze the exact training code/config snapshot and hashes for this v2 run;
   the source tree currently contains unrelated and task-related uncommitted
   changes, so the repository commit alone is not a sufficient code snapshot.
4. Confirm a usable MPS device in the training Python environment. The
   sandboxed process could not see Metal, but a read-only host-side check on
   2026-10-19 confirmed Apple M2 Pro, Metal support, PyTorch 2.14.0, and MPS
   available (device count 1). The v2 preflight was repeated outside the
   sandbox and reports `ready_to_train=true`.
5. The pilot used `configs/model.article30k.v2-pilot.yaml` and completed one
   epoch in approximately 61 minutes. Its observed training loss was 0.3304
   and validation mean Macro-F1 was 0.8411. These are engineering diagnostics,
   not reportable final performance. The CLI evaluated the ordinary split's
   test partition and wrote it to the pilot report; treat that test partition
   as exposed and do not reuse it for confirmatory statistics. Exact source-
   scoped ID matching also shows product-heldout test exposure: 2,718 of 3,433
   rows were in pilot train, 348 in pilot validation, and 367 in pilot test.
   That partition is exploratory, not a pristine confirmatory test.
6. The trainers now record both requested and effective devices in new reports.
   The completed pilot predates that report-field addition, so its own report
   does not prove the effective device; the successful host-side MPS preflight
   and the authorized run environment establish that this pilot used MPS.
   The next comparison is designated as a matched architecture study, but its
   implementation must first align heads, sampling, per-task exposure, optimizer
   updates, and checkpoint rules. Historical metrics are not outcomes for this
   v2 corpus. Do not use the contaminated product-heldout test for confirmatory
   claims.

## Pilot artifact

- Export: `models/multiseed/article30k-v2-random-pilot/multitask/seed-11`
- Input SHA-256: `9467a71a8f3eb0909a13bc4d2f2a28e19e35b323e5686129454f4f887d3d87d1`
- Model/tokenizer revision: `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`
- Training seed: 11; split seed: 42; split sizes: 23,990 / 3,025 / 2,985
- Checkpoint `model.pt` SHA-256:
  `5cf20f1e766e829ccdac4e8782e3ede56d66b74cb656868f34133e93043e3d96`
- Export `manifest.json` SHA-256:
  `e355854ce7740c13a08f5c2bf0a7e065869ead9d07e8a6064544f88a1ebad5fb`

## Related artifacts

- `reports/audit/joint_reviews.article30k.v2.audit.json` — ordinary
  text-disjoint split audit for the full 30,000-row corpus.
- `reports/group-heldout/article30k-v2-product-seed42-summary/audit.json` —
  structurally validated product-held-out split, exclusions, and entity-group
  size summaries; its test is not pristine after the pilot.
- `reports/preflight/article30k-v2-pilot-pinned.json` — successful MPS
  readiness report for the pinned pilot configuration.
- `docs/group_heldout_evaluation_protocol.md` — general protocol; update its
  example command to make the RuReviews exclusion explicit before submission.
