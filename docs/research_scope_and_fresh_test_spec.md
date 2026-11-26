# Research scope and fresh-test specification

## Scope decision

The current article reports two related but distinct tasks on a constructed
30,000-record corpus:

1. sentiment classification on reviews from four sources, with mixed
   rating-derived and automatically assigned labels; and
2. human-authored versus AI-generated text provenance on the 7,000-record
   MAiDE-up hotel-review subset.

The second label is authorship/generation provenance. It is not a label for
truthfulness, paid or incentivized reviews, spam, coordinated manipulation, or
fraud. The current article must not describe its empirical result as
e-commerce authenticity or deception detection. Real-review manipulation, if
included in the dissertation, is a separate target requiring separate data,
labels, protocol, and evaluation.

The current seven-thousand-row matched-architecture smoke is a narrower
engineering check: MAiDE-up hotel reviews only, one seed, one epoch, with
binary negative/positive sentiment and no neutral examples. Its validation
scores are not merged into the article's historical five-seed tables.

## Research question for the current article

**Primary question.** Under the study's fixed text-grouped split, what
task-specific performance does partial-label multitask XLM-RoBERTa achieve
for sentiment in the constructed mixed-source corpus and for human-versus-AI
provenance in the MAiDE-up hotel-review subset, relative to the implemented
TF-IDF and single-task Transformer baselines?

This is a descriptive, exploratory question. It does not estimate population
performance, the causal effect of parameter sharing, non-inferiority, or
generalization to unseen entities, sources, domains, languages, or generators.

### Sub-questions

1. What are the task-specific Macro-F1, accuracy, per-class results, and class
   supports under the fixed split?
2. How do the observed multitask scores compare with the implemented
   single-task and TF-IDF configurations, and what uncertainty is visible
   across five training seeds and paired example resampling?
3. How do results vary descriptively by source, language, and class support,
   and which properties of labels, recurring entities, and training
   configuration constrain interpretation?

### Scope boundaries

- Sentiment means agreement with the constructed corpus's heterogeneous
  sentiment targets; rating-derived targets are not equivalent to independent
  human annotation of text polarity.
- Provenance means the MAiDE-up human-authored versus AI-generated label for
  hotel-review text only.
- No result establishes detection of deceptive human reviews or the
  truthfulness of review claims.
- Five seeds on one split are repeated model fits, not five independent test
  samples. Existing text-grouped test metrics remain exploratory because
  source-scoped product/hotel and user identifiers recur across partitions.
- The one-seed matched smoke is an implementation check only; its held-out
  partition was exposed by the earlier pilot and its sentiment subset has no
  neutral class.

## Requirements for a future fresh confirmatory test

No model may score a test set as confirmatory until every gate below is met.

### Candidate audit: unused MAiDE-up hotel groups

A read-only inventory found 570 rows across 230 `product_id` groups that are
outside the MAiDE-up 7,000-row selection in the article30k-v2/matched pool.
The inventory is not itself a fresh test. Although it is disjoint from the
article30k v1/v2 and matched-architecture inputs by ID/text and product group,
it overlaps earlier pilot artifacts: 35 rows across 34 groups overlap the
trained `joint_reviews.pilot1k.jsonl` input; 86 rows overlap
`joint_reviews.pilot.jsonl`; 17 overlap `joint_reviews.balanced6k.jsonl`; and
214 overlap the older `joint_reviews.maide7k.jsonl` selection. Counts overlap
and are not additive. The pilot reports do not retain per-row train/validation/
test membership, so the safe rule is to treat all 34 pilot1k-overlap groups as
exposed; this leaves 458 rows across 196 groups. A stricter purge against all
older pilot-like processed artifacts leaves 164 rows across 80 groups.

These filtered remainders are candidates only, not an approved or evaluated
test. Their `product_id` groups are inferred from hotel names, and the stricter
remainder has only 164 rows with limited language coverage; validate group-ID
semantics, label support, rights, and a frozen protocol before deciding whether
it is useful. If accepted, it can address only same-release, within-source
unseen-hotel generalization—not new-source, new-generator, or deceptive-review
generalization. Do not score either remainder or call it confirmatory until all
gates below are met.

### 1. Target and data rights

- Decide which target is being validated before collecting or selecting data:
  human-vs-AI authorship provenance, or deceptive/incentivized-vs-genuine
  e-commerce reviews. Do not combine them under an “authenticity” label.
- For provenance, verify authorship from documented collection/generation
  records, not annotator guesses from style. Keep generator, prompt, source,
  date, and hotel/entity metadata when the data terms permit.
- For deception, define independent evidence tiers and an annotation/quality
  review protocol. MAiDE-up labels cannot be repurposed for this target.
- Record source terms, permitted research use and redistribution, ethics
  approval or exemption, privacy/PII handling, retrieval/collection date,
  immutable data version, and file hashes before model evaluation.

### 2. Independence and split integrity

- Use reviews, entities, and provenance evidence not used in any prior
  training, validation, pilot, threshold selection, or model debugging.
  Existing project test partitions—including the product-heldout and matched
  smoke partitions—are not fresh tests.
- Deduplicate against every project corpus and prior experiment using
  source-scoped record IDs, exact text, normalized text, and a documented
  near-duplicate procedure. Resolve or purge cross-partition matches before
  freezing the test.
- For claims about new entities, keep every source-scoped product/hotel in one
  partition; keep reviewers grouped where IDs are meaningful. For claims
  about new sources, generators, prompts, or time periods, hold those factors
  out explicitly and report each stratum separately.
- Freeze the test row IDs, labels, group assignments, and manifest/hash before
  training. A custodian should keep test labels hidden from model developers
  until model, configuration, calibration, thresholds, and analysis code are
  frozen. No repeated test peeking or tuning.

### 3. Labels and coverage

- Evaluate a task only on examples with its target label. If the study claims
  a joint two-task result, the independent test must carry both labels for the
  same review records; otherwise report the task-specific evaluations
  separately and do not imply a joint test.
- For a three-class sentiment claim, require nonzero support for negative,
  neutral, and positive in the fresh test and report support by source. If
  neutral is absent in the target population/sample, narrow the claim to
  binary sentiment rather than treating absent-class F1 as evidence about a
  three-class model.
- Distinguish rating-derived, automatically assigned, and directly annotated
  targets. Do not pool metrics across different target definitions without a
  predeclared rationale.
- Determine sample size before collection/evaluation from a stated precision
  or power target that accounts for entity clustering and class/source
  coverage. Do not invent a sample-size target from the observed smoke.

### 4. Frozen training and analysis

- Compare MTL and single-task controls on the same eligible training and
  validation records, encoder initialization per seed, pooling/head
  architecture, batch order, task-specific label exposure, class weighting,
  optimizer schedule/steps, and checkpoint rule. The shared gradient is the
  intended architectural treatment.
- Predeclare seeds, primary and secondary metrics, any multiplicity handling,
  stopping/checkpoint policy, and calibration procedure. Fit thresholds and
  calibrators on validation only.
- Evaluate every arm on the same untouched test examples. Report per-task
  Macro-F1, balanced accuracy, per-class precision/recall/F1, confusion
  matrices, and support. If probabilities are used, report predeclared
  calibration metrics and preserve class order.
- Separate seed variability from entity-cluster uncertainty. Use a
  product/hotel-cluster bootstrap or another justified cluster-aware method;
  example-level intervals alone are descriptive when entities recur.
- Score the locked test once after all artifacts are frozen. Any test-driven
  change makes that test exploratory and requires a new confirmatory set.

## Readiness

The question and acceptance criteria are now specified, but an approved fresh
test set, rights/ethics clearance, label collection, and confirmatory model
runs do not yet exist. The audited MAiDE-up remainders (458 rows/196 groups
under the model-input exclusion, or 164 rows/80 groups under the broader
processed-artifact purge) are unevaluated candidates only. Before either is
used, validate inferred group IDs, label/language coverage, all-artifact
near-duplicate independence, rights, and the frozen protocol; any resulting
test would remain same-release and within-source. The current article may
present historical fixed-split results only with the exploratory limitations
above. The Amazon recruitment evidence dataset is a candidate for a separate
deception study, but its review-text reuse terms need confirmation before
download or use.
