# Group-held-out evaluation protocol (opt-in)

The published article30k results use the existing random, duplicate-text-grouped
80/10/10 partition. That split prevents exact normalized review text from crossing
partitions, but it does **not** prevent the same hotel/product or reviewer from
appearing in both train and test. It must not be described as entity-independent
generalization.

For the `article30k-v2` corpus, the materialized product split is structurally
disjoint, but its test was later found to overlap the authorized pilot's random
split: 2,718 test records were in pilot training, 348 in pilot validation, and
367 in pilot test. Treat results on this test as exploratory, not confirmatory.
A confirmatory claim requires a new test set of unseen entities that has not
been used by the pilot or subsequent model development.

## Data-only split generation

`scripts/create_group_heldout_splits.py` materializes an alternative partition and
an audit manifest; it does not train or evaluate a model and does not alter the
legacy split or its metrics. Use `--dry-run` to print the audit without writing any
partition files:

```bash
python scripts/create_group_heldout_splits.py \
  --input data/processed/joint_reviews.article30k.jsonl \
  --group-field product_id --split-seed 42 --missing-group drop --dry-run
```

Example materialization commands:

```bash
python scripts/create_group_heldout_splits.py \
  --input data/processed/joint_reviews.article30k.jsonl \
  --output-dir reports/group-heldout/article30k-product-seed42 \
  --group-field product_id --split-seed 42 --missing-group drop

python scripts/create_group_heldout_splits.py \
  --input data/processed/joint_reviews.article30k.jsonl \
  --output-dir reports/group-heldout/article30k-user-seed42 \
  --group-field user_id --split-seed 42 --missing-group drop
```

Missing entity IDs are an error by default. `--missing-group drop` is an explicit
choice to exclude those records; the audit reports excluded counts by source. This
matters especially for reviewer-held-out evaluation because the MAiDE-up hotel
records do not have reviewer IDs. Product/reviewer identifiers are source-scoped
to avoid accidentally equating coincidentally identical IDs from unrelated sites.
The splitter uses indivisible connected components: records sharing either the
requested source-scoped entity ID or exact normalized text stay together. This
prevents entity leakage and duplicate-text leakage simultaneously, including when
a duplicated text body connects two otherwise distinct entities.

For the current article30k composition, all 3,000 RuReviews records lack
`product_id`. The commands above therefore use `--missing-group drop` and exclude
those records from the product-held-out experiment; its result does not cover
RuReviews. Keep the full corpus intact and evaluate RuReviews sentiment under a
separate text-grouped protocol, or report the full-corpus text-disjoint experiment
as a separate result. Never describe the product-held-out score as covering all
four sources.

The procedure assigns approximately 10% of components to test with
`GroupShuffleSplit`, then approximately 1/9 of the remainder to validation. Entity
groups have unequal sizes, so row-level proportions can deviate materially from
80/10/10. No stratification is guaranteed. Inspect `audit.json` for split sizes,
source/label support, excluded records, and the explicit zero-overlap checks before
using a split. A missing class in a held-out partition makes that task's score
undefined or incomplete; do not silently combine it with the random-split result.

## Required model experiment before making a generalization claim

1. Freeze the input SHA-256, model/tokenizer revision, code/config snapshot, split
   manifest, seeds, and analysis plan for every run. A repository commit alone is
   insufficient when the source tree is dirty.
2. For an architecture estimand, use the exact common-label records in all arms,
   match encoder initialization, pooling and task-head design, minibatch order,
   per-task labeled exposure, effective optimizer steps and training settings.
   Use a fixed-step/last-checkpoint rule in the primary comparison; validation is
   diagnostic only. Record per-task example exposure and optimizer updates.
3. Treat hotel/product-held-out and reviewer-held-out as separate evaluations; state
   the represented domains/sources and the missing-ID exclusion. Do not infer
   performance on MAiDE-up reviewer-held-out data when it was excluded for lacking
   reviewer identifiers.
4. Keep validation for model selection only. Compute final metrics on the held-out
   test set after all tuning. Report per-class precision/recall/F1, macro-F1,
   balanced accuracy, confusion matrices, support, and confidence intervals. If
   comparing models, use paired predictions on the same examples and account for
   clustering by entity (e.g. cluster bootstrap); an example-wise bootstrap is not
   an entity-independent interval.
5. Repeat model initialization across predeclared seeds, but do not treat seeds on
   one fixed split as independent dataset samples. Report the fixed split and seed
   variation separately. An additional untouched domain/site is needed to support
   broader external-validity claims.

The current common-label intersection (both labels present) is MAiDE-up hotel
reviews only. Any architecture conclusion from it is limited to joint sentiment
and human-vs-AI provenance on that domain; it does not establish e-commerce fake
review detection. The product-heldout test from article30k-v2 is already
pilot-exposed, as noted above.

## Connecting the materialized partitions to training (not run here)

The training CLI accepts `--split-dir` (alias `--precomputed-splits`) for baseline,
single-task, and multitask commands. It requires the `audit.json` produced beside
the three JSONL files. Before constructing a model, it verifies the source corpus
SHA-256 and row count; the selected group field and allowed missing-ID exclusions;
exact canonical record membership/coverage; and zero source-scoped `record_id`,
normalized-text, and entity overlap. The manifest and its hash, actual split sizes,
partition-file hashes, excluded-row counts, and overlap counts are stored in
`train_report.json` as
`split_provenance`. Existing random splitting remains the default and retains its
previous metrics/path.

Example five-seed run using the product-held-out partitions (this command starts
training when run):

```bash
python scripts/run_multiseed_experiments.py \
  --input data/processed/joint_reviews.article30k.jsonl \
  --config configs/model.article30k.mac_m2_16gb.yaml \
  --split-dir reports/group-heldout/article30k-product-seed42 \
  --split-seed 42 \
  --models multitask single-task-sentiment single-task-authenticity \
  --train-seeds 11 21 42 84 126 \
  --output-root models/multiseed/article30k-product-heldout \
  --report-dir reports/multiseed/article30k-product-heldout
```

For one direct run from the repository root, use `PYTHONPATH=src python -m
reviewguard.training multitask --input data/processed/joint_reviews.article30k.jsonl
--config configs/model.article30k.mac_m2_16gb.yaml --split-dir
<split-directory> --split-random-state 42 --train-random-state 11 --export-dir
models/group-heldout/multitask/seed-11` or the analogous `single-task --task
sentiment` command with the same split arguments. The split seed must match the
manifest. Use the separate
`--train-random-state` for initialization and training order; changing it does not
change the already materialized partitions. Reusing an old multiseed report with
`--skip-existing` is refused when its split-manifest hash differs.

## Existing training-protocol confounds to disclose or eliminate

The current multitask trainer defaults to source-balanced sampling with replacement;
the single-task trainer uses ordinary shuffled batches. They also see different
effective training sets for authenticity (the single-task baseline filters to
labeled records, while the multitask run carries sentiment-only examples). Thus
the current comparison is a comparison of complete pipelines, not an isolated
causal test of shared versus separate task heads. A confirmatory architecture
comparison should either match the task-specific examples and optimization budget,
or explicitly label sampling/data exposure as part of the treatment and report it.
No retraining or new numerical results are implied by generating the group splits.
