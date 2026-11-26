# Matched architecture comparison protocol (draft)

## Decision and scope

The next experiment is a matched comparison between one shared-encoder
multitask model and two single-task controls. It is intended to estimate the
effect of joint task optimization on the *available labels*, not to establish
real-world e-commerce deception detection. In the current data, authenticity
labels mean human-authored versus AI-generated hotel-review text and occur only
in MAiDE-up.

## Primary comparison: common-label subset

Use the exact same MAiDE-up records carrying both sentiment and provenance
labels in all three arms. The filtered 7,000-row common-label dataset is
materialized at `data/processed/joint_reviews.article30k.v2.matched-both-labels.jsonl`
(SHA-256 `35cb5b1e53912d671cb0c9f7b10332882ada68e72c8e10b0a951935fba2b21fa`)
with an entity-heldout partition of 5,683 train, 602 validation, and 715 test
rows. Sentiment support in this 7,000-row subset is 3,522 negative, 3,478
positive, and zero neutral examples. This split is for engineering/exploratory
work only: the pilot used a
random split over the full v2 corpus, and ID matching found all 715 held-out
rows were exposed (563 in pilot train, 73 in pilot validation, 79 in pilot
test). The wider 30k product-heldout test is also exposed: 2,718/3,433 rows
were in pilot train, 348 in validation, and 367 in test. Do not use either
partition for confirmatory claims.

A confirmatory test requires a newly collected/frozen external set of unseen
entities. If no such set is available, report any retraining on the existing
split as exploratory. Independently labeled deceptive-versus-genuine
e-commerce reviews are additionally required before claiming real-review
authenticity detection; MAiDE-up alone only supports AI-text provenance.
The current article's fixed-split estimand and the full acceptance criteria
for a future fresh test are specified in
docs/research_scope_and_fresh_test_spec.md. In brief, the new test must be
independent of all prior project training, validation, pilot, and test data;
be deduplicated and grouped according to the declared generalization claim;
have a frozen label/analysis manifest; and remain uninspected until models,
thresholds, and analysis code are frozen. If both tasks are claimed jointly,
both labels must be present on the same test records. A three-class sentiment
claim requires support for all three sentiment classes.

## Required matching controls

| Control | Frozen rule |
|---|---|
| Inputs | Identical common-label train/validation row IDs in each arm; same deterministic per-seed batch order and no-replacement exposure |
| Encoder | XLM-R base at revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`; same initialization per seed |
| Heads | Single-task controls use the same pooling, dropout, and MLP head definition as their corresponding multitask head; only the other task's head/loss is absent |
| Optimization | Same batch size, gradient accumulation, effective optimizer steps, optimizer, LR, weight decay, scheduler, warmup, clipping, epochs, and task-specific class weights; normalize and match each task-loss coefficient across MTL and single-task controls |
| Randomness | Predeclared training seeds `[11, 21, 42, 84, 126]`; split remains fixed and separate from training seeds |
| Checkpoints | Fixed number of optimizer steps and last-step checkpoint for the primary comparison; validation is diagnostic only. No test-driven selection or threshold tuning |
| Metrics | Report full configured-label Macro-F1 and a separate supported-label Macro-F1 over classes present in the true labels; also provide per-class precision/recall/F1, balanced accuracy, confusion matrix, and class support. Export prediction JSONL for evaluated partitions |
| Uncertainty | Paired comparisons on identical test examples; bootstrap by held-out entity/product, not by individual review alone. Report seed variability separately from entity-level uncertainty |

The shared MTL encoder necessarily receives gradients from both tasks, whereas
each single-task encoder receives gradients from one. This is the treatment
being compared. Normalize the MTL objective as the mean of the two task losses;
apply the corresponding per-task coefficient to each single-task objective so
the per-task head-loss scale is matched. The shared encoder still receives the
combined gradient direction, which is the intended treatment. Do not add
sampling, head, exposure, or checkpoint-selection differences to that
treatment.

Prediction artifacts contain one row per labeled review and include source,
source-scoped record ID, an available product/entity group ID, true and
predicted labels, and class probabilities in configured class order. They omit
review text and other input metadata. Record IDs and available group IDs are
emitted as stable source/field-scoped SHA-256 pseudonyms, preserving joins and
group bootstrap while avoiding raw identifiers. Test artifacts are omitted
when `--skip-test-evaluation` is active. Full configured-label Macro-F1 continues to score every configured
class, assigning zero F1 to a class absent from true labels. Supported-label
Macro-F1 averages only classes with nonzero true support; a prediction into an
unsupported class still counts as a false negative for the true class and
lowers its F1.

## Separate secondary analysis

Sentiment on the wider three-source e-commerce subset may be evaluated as a
separate full-pipeline analysis, not merged with the primary matched
comparison. The current product split excludes all 3,000 RuReviews rows because
they lack `product_id`; they remain in the corpus. A RuReviews text-grouped
evaluation must also prevent the 14 normalized-text overlaps with Perekrestok
from crossing partitions (or purge their counterpart rows). Report source and
class support separately; the current group-test has no MAiDE neutral examples.

## Implementation and acceptance gates

1. Wire the matched single-task model through the CLI/config and use the same
   seeded, shuffled, no-replacement order in all three arms.
2. Add an explicit `last` checkpoint policy and persist the fixed optimizer
   step count, per-task labeled examples, initialization digests, and training
   device in every report.
3. Add tests proving the three arms see identical row IDs and optimizer-step
   counts for a seed, that only the intended task loss contributes in each
   single-task arm, and that encoder/task-head initialization hashes match.
4. Run a short train/validation-only smoke test; never score the existing
   product-heldout test as confirmatory. Compare reports/manifests and verify
   identical encoder starts before requesting approval for the full five-seed
   run.
5. Freeze the external test, label protocol, group IDs, and analysis plan
   before evaluation. If this cannot be obtained, explicitly downgrade the
   study to exploratory and narrow the manuscript claims.

## Current state

The user selected the matched-architecture study. The parser, v2 corpus,
gradient accumulation fix, model revision pinning, group-split generator,
common-label subset, shared single-task head class, last-checkpoint option,
deterministic single-task shuffle, initialization digests, supported-label
Macro-F1, per-example prediction export, and test-evaluation skip switch are
implemented. A one-seed/one-epoch smoke completed on host MPS; it verifies
matching data/order/steps/encoder initialization but is not a performance
comparison. Its test was skipped. The validation partition has no neutral
sentiment examples; in fact the entire 7,000-row common-label dataset contains
3,522 negative and 3,478 positive sentiment labels, with zero neutral. The
matched sentiment smoke is therefore binary only. The fixed three-class
Macro-F1 must be accompanied by the supported-label score and class support;
neither is confirmatory. Validation prediction JSONL now exists for all three
arms (602 rows each); MTL predictions were reconstructed from its saved
checkpoint using validation-only CPU inference, and single-task artifacts
were re-encoded with pseudonymous identifiers. This post-processing did not
read or score test. Do not infer matched performance from this one-seed,
one-epoch smoke. Remaining gates are five-seed training, a fresh external test
set, and human-vs-AI versus deceptive-vs-genuine label-scope confirmation. No
confirmatory training has been run or authorized.
