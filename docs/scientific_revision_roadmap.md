# Scientific revision roadmap

## Review decision

**Major revision before submission.** The existing five-seed experiment is useful as a fixed-split benchmark, but it does not isolate the effect of multitask architecture, establish non-inferiority to single-task models, or validate generalization to unseen entities, sources, domains, or independently labeled deceptive reviews. The current results remain reportable if their scope is made explicit and no new results are implied.

## Work packages

| Priority | Work package | Actions | Acceptance evidence | State |
|---|---|---|---|---|
| P0 | Correct result/report contradictions | Regenerate the task-ablation narrative from the observed means and paired intervals; replace “authenticity” where the target is actually MAiDE-up human-authored vs AI-generated; do not claim positive transfer. | Generated report agrees with its tables, means, deltas, confidence intervals, and p-values. | Implemented and regenerated |
| P0 | Define the measured target precisely | Describe the provenance label as human-authored vs AI-generated hotel-review text from MAiDE-up; distinguish it from truthfulness, spam, paid/deceptive reviews, and review authenticity in the broad sense. | Title, objective, research questions, limitations, conclusion, and system warnings use consistent target semantics. | Scope narrowed in LaTeX; report/code warnings aligned |
| P0 | Correct the split/generalization claim | Preserve the verified text-duplicate audit, add the product/hotel and user overlap audit as a distinct diagnostic, and state that text-disjoint is not entity-disjoint. | Counts and overlap procedure are reproducible from the released processed input; no overlap is called leakage without evidence of direct target leakage. | Implemented in LaTeX and regenerated report |
| P0 | Repair reproducibility statement | Identify the run's dirty working tree and original training snapshot accurately; record data/config digests, software/device information, and which source files changed during the run. Never relabel a later commit as the training snapshot. | Manifest and article can be reconciled to the archived run; unavailable raw/model artifacts are explicitly noted. | Implemented in manuscript; exact code-diff hash is still absent from the old run manifest |
| P1 | Test entity-disjoint generalization | Add an opt-in group-held-out evaluation by product/hotel, and separately by user where IDs have a defensible meaning; preserve source/domain and class support reporting. Re-train each selected seed using groups, not merely re-score the existing checkpoint. | Separate test results, split sizes, group counts, class support, and per-group uncertainty; a confirmatory test must be newly collected or otherwise never used in the pilot. | Split generator/audit implemented; existing test is pilot-exposed; fresh test requirements specified, data and retraining pending |
| P1 | Isolate multitask architecture | Match common labeled rows, encoder initialization, pooling/head architecture, sampler/batches, task-specific labeled exposure, optimizer steps and checkpoint rules across multitask and single-task arms. Keep full-corpus results as a separately labeled pipeline analysis. | Protocol table and run manifest show matched settings; paired per-seed predictions and entity-clustered intervals on a frozen, unexposed test; rerun all compared arms across predeclared seeds. | Smoke parity and validation-export gates passed for one seed; five-seed training and fresh-test inference pending |
| P1 | Replace informal “no material loss” language with a valid test | Predeclare a task-specific non-inferiority margin and test it on paired predictions. If no defensible margin can be justified, report only that the current test did not establish a difference. | Margin rationale, paired test, confidence interval, multiplicity handling, and explicit decision rule. | Requires decision + analysis |
| P1 | Account for clustered examples | Add group-level bootstrap or an equivalent cluster-aware uncertainty analysis for products/hotels (and users if valid); retain example-level metrics as descriptive. | Resampling unit, group counts, interval method, and random seed are documented. | Requires grouped predictions |
| P1 | Add calibrated/threshold metrics | Export per-example probabilities; report AUROC, PR-AUC, Brier score, calibration error/reliability plot, and threshold-specific precision/recall with threshold selected on validation only. | Probability artifacts, calibration protocol and plots; test set never used for threshold selection. | Validation probability artifacts implemented; calibration metrics, plots, and test evaluation pending |
| P1 | Validate provenance beyond synthetic generation | Evaluate on an independently collected/annotated real-review dataset with a clearly defined label (e.g., deceptive vs non-deceptive), domain and source holdouts, and annotation agreement. | Dataset documentation, annotation protocol, agreement metric, and external test results. | New data / study |
| P2 | Improve data provenance and governance | Document the exact MAiDE-up subset-selection rule, dataset/card versions, source licenses, ID normalization and privacy/PII handling; verify availability of each referenced source. | Reproduction instructions, source-level counts and license/privacy checklist. | Planned |
| P2 | Align deployment claims with evidence | Call outputs uncalibrated model scores until calibration is done; retain human review, truncation, domain and label-scope warnings; do not use for automatic sanctions. | API schema and UI copy clearly label the score and study domain; smoke-check response examples. | Manuscript wording and UI/API warnings updated; response smoke-check remains |
| P2 | Complete authorship and disclosures | Ask authors to confirm Aigul Meirmanova's actual CRediT contribution, funding and conflict statements; do not infer authorship roles from supervisor status. | Author-approved CRediT, funding and conflict statements for the target venue. | Requires author confirmation |
| P3 | Finalize submission package | Verify citations/DOIs, ensure text–table–figure consistency, render and inspect every DOCX page, compile LaTeX and reconcile DOCX/PDF to the same source revision. | Clean compile, checked references, visually inspected final pages, matching version identifiers. | After P0/P1 |

## Execution order

1. Complete the no-new-training corrections (P0): fix contradictory report prose, harmonize target terminology, add the entity-overlap caveat, and correct reproducibility and API-score wording.
2. Freeze an experimental protocol before running models: choose grouping keys, define source/entity holdouts, matching rules, the non-inferiority margin (or remove that hypothesis), primary metrics, and cluster-aware inference.
3. Implement and validate the matched training path; use the current article30k-v2 group split only for engineering/exploratory runs because its test overlaps the pilot. For confirmation, collect/freeze a genuinely unseen external test before any model scoring. Produce per-example probabilities and entity metadata needed for calibration and clustered uncertainty.
4. Add independent real-review provenance data and annotation only if the dissertation timeline and ethics/data permissions allow it; until then, explicitly limit the claim to AI-text provenance in MAiDE-up.
5. Obtain author confirmation for CRediT and disclosures, then synchronize the LaTeX, DOCX, PDF, bibliography, manifests and release notes and perform final visual/citation QA.

## Current evidence boundary

The reported corpus uses 7,000 MAiDE-up hospitality examples for the provenance task and 23,000 e-commerce examples for sentiment only. The pilot used a random split over the full v2 corpus. Exact record-ID matching shows that 2,718/3,433 product-heldout test rows were in pilot training, 348 in pilot validation, and 367 in pilot test; this product test is not pristine and must be considered exploratory. The five historic seeds share one fixed split. Historic training arms use different sampling behavior, and no per-example probability release is available for calibration or AUC-style analysis. Consequently, existing metrics are fixed-protocol benchmark results; planned matched-protocol, fresh external test, non-inferiority, calibration and real-review findings must not be written as completed until their runs and analyses exist.

## Execution update (2026-10-19)

- RuReviews normalization now recognizes the source label typo `neautral`,
  parses quoted multiline/tabbed TSV records, rejects malformed labels/quoting,
  and skips empty review rows with an aggregate warning while preserving source
  row numbering. The focused data-pipeline suite passed (29 tests).
- A new 30,000-row versioned corpus was built at
  `data/processed/joint_reviews.article30k.v2.jsonl`; the old corpus and its
  reports remain unchanged. Its SHA-256 is
  `9467a71a8f3eb0909a13bc4d2f2a28e19e35b323e5686129454f4f887d3d87d1`.
- Gradient accumulation was corrected for final partial windows in both
  Transformer trainers. Numerical checks confirmed the expected per-window
  gradient means and optimizer-step counts.
- Article30k configs now pin XLM-R/tokenizer revision
  `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`; training exports record this
  revision. A product-held-out split was generated with explicit missing-ID
  handling: 27,000 rows remain, and all 3,000 RuReviews rows are excluded from
  this split because they have no `product_id`. The full corpus retains them.
- An authorized one-epoch MPS engineering pilot completed in about 61 minutes
  (seed 11; validation mean Macro-F1 0.8411). It is not confirmatory and must
  not be reported as final performance. The pilot also evaluated the ordinary
  split test partition. Exact source-scoped record-ID matching against the
  product-heldout partition found 2,718 test rows in pilot train, 348 in pilot
  validation, and 367 in pilot test. Therefore that product-heldout test is
  structurally disjoint but pilot-exposed; any evaluation on it is exploratory,
  not confirmatory.
- Preflight confirms MPS is available on the host and v2 data are trainable.
  New training reports now record both requested and resolved devices. The
  completed pilot predates this reporting fix, so its own report lacks that
  field; the successful host-side MPS preflight and authorized run environment
  establish that it ran on MPS. The user selected a matched architecture
  comparison for the next phase. Shared head code, deterministic shuffling,
  fixed-last checkpoint policy, initialization digests, and test-skip controls
  are now in place; full trainer-to-trainer parity still needs end-to-end tests.
  The common-label subset and a direct
  product-heldout split were materialized (5,683/602/715). All 715 product-test
  rows were exposed by the pilot (563 train, 73 validation, 79 test). The clean
  common-label subset is MAiDE-up hotel reviews only. A new, unseen external
  test is required for confirmatory claims. Calibration/probability exports,
  clustered inference, and independent e-commerce deception labels remain
  outstanding. No new result is implied for the article until those gates and
  analyses are completed.

## Execution update (2026-10-19, matched smoke)

- The approved one-epoch-per-arm, train/validation-only smoke completed for
  multitask, sentiment-only, and provenance-only arms on host MPS. The first
  attempt inside the restricted sandbox failed before training because Metal
  was hidden from Python; the exact command then completed with host MPS access.
  No test predictions or test metrics were produced.
- Across all three reports, the input digest is
  `35cb5b1e53912d671cb0c9f7b10332882ada68e72c8e10b0a951935fba2b21fa`, the
  split manifest digest is
  `75f344dbfb903b136758348a03eae94d7488e560efb5d99f04ee7f35732b46ec`, the
  training-row order digest is
  `cf2454065456ae81cb0ac0df5a91dd71042ead1ec8d02f075f713febd07bb8a2`, and
  each arm reports 5,683 training rows and 711 optimizer steps. All report the
  same encoder initialization digest. Test metrics are empty and the skip flag
  is true for each arm. These checks support matched data/order/step/start
  controls for this smoke only; they do not establish five-seed parity or
  comparative performance.
- The run took approximately 56 minutes. Validation was explored only to
  verify execution. The sentiment validation partition contains 284 negative,
  zero neutral, and 318 positive labels. Therefore the fixed three-class
  Macro-F1 (~0.62) is not a valid headline comparison for this subset; report
  class support and use an explicitly defined supported-label metric or change
  the primary analysis before any result is reported.
- The common-label matched dataset has 7,000 rows with 3,522 negative and
  3,478 positive sentiment labels and no neutral examples. This arm therefore
  tests binary sentiment only; the configured three-class Macro-F1 penalizes
  the unsupported neutral label and must not be used as a headline measure.
- The smoke is engineering-only: one seed, one epoch, and a test partition
  already exposed by earlier pilot work. Its validation values are not article
  results. Five-seed matched training, confirmation on a fresh unseen test,
  cluster-aware uncertainty, calibration analysis, and independently labeled
  real-review deception evaluation remain outstanding.
- The manuscript scope was narrowed to sentiment on the constructed
  mixed-source corpus and human-versus-AI provenance on MAiDE-up hotel
  reviews. It explicitly excludes claims about review truthfulness,
  paid/deceptive reviews, and e-commerce fraud detection. The research
  question and fresh-test acceptance criteria are specified in
  docs/research_scope_and_fresh_test_spec.md. No test data were collected,
  no historical article metrics were replaced, and no new training was run.
