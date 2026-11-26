# Single-Task vs Multitask Ablation

This report provides a descriptive comparison of the complete single-task and multitask training pipelines, alongside the classical baseline. Because the pipelines differ in training setup, the comparison does not isolate the encoder architecture alone.

Here, provenance denotes the MAiDE-up dataset distinction between human-authored and AI-generated hotel reviews. It is not a general measure of truthfulness, deception, or review authenticity.

## Summary Table

| Task | Baseline Macro-F1 | Single-task Macro-F1 | Multitask Macro-F1 | Multitask vs Single-task | Multitask vs Baseline |
|---|---:|---:|---:|---|---|
| `Sentiment` | 0.7161 +/- 0.0000 | 0.7721 +/- 0.0087 | 0.7709 +/- 0.0087 | no clear difference (p=0.8016, 95% CI [-0.0105, 0.0081]) | significant gain (p=0.0005, 95% CI [0.0337, 0.0732]) |
| `Provenance` | 0.8998 +/- 0.0000 | 0.9571 +/- 0.0088 | 0.9526 +/- 0.0094 | no clear difference (p=0.1829, 95% CI [-0.0109, 0.0020]) | significant gain (p=0.0005, 95% CI [0.0305, 0.0749]) |

## Interpretation

### Sentiment

- Baseline macro-F1: `0.7161 +/- 0.0000`; single-task macro-F1: `0.7721 +/- 0.0087`; multitask macro-F1: `0.7709 +/- 0.0087`.
- Multitask vs single-task: `-0.0013` macro-F1; no clear difference (p=0.8016, 95% CI [-0.0105, 0.0081]).
- Multitask vs baseline: `+0.0548` macro-F1; significant gain (p=0.0005, 95% CI [0.0337, 0.0732]).
- The paired comparison with the single-task Transformer is inconclusive under the reported test; this is not an equivalence or non-inferiority result. The gain over the classical baseline is a model-family comparison and does not establish positive transfer from multitask learning.

### Provenance

- Baseline macro-F1: `0.8998 +/- 0.0000`; single-task macro-F1: `0.9571 +/- 0.0088`; multitask macro-F1: `0.9526 +/- 0.0094`.
- Multitask vs single-task: `-0.0046` macro-F1; no clear difference (p=0.1829, 95% CI [-0.0109, 0.0020]).
- Multitask vs baseline: `+0.0528` macro-F1; significant gain (p=0.0005, 95% CI [0.0305, 0.0749]).
- The paired comparison with the single-task Transformer is inconclusive under the reported test; this is not an equivalence or non-inferiority result. The gain over the classical baseline is a model-family comparison and does not establish positive transfer from multitask learning.

## Article-ready takeaway

- Both Transformer variants outperform the classical baseline in the reported point estimates, with the multitask-vs-baseline paired comparisons statistically significant in this fixed test split.
- The multitask model is numerically below the single-task model on both tasks; neither paired comparison is statistically decisive under the reported procedure.
- The multitask and single-task point estimates are numerically close, but the reported tests do not establish equivalence, non-inferiority, or competitiveness. The comparison remains descriptive and conditional on this one split and the differing pipeline setups.

## Split entity-overlap audit

The audit reconstructs the existing text-grouped split with seed `42` (sizes: train=23,975, valid=3,013, test=3,012). It reports normalized-text overlap separately from source-scoped metadata identifiers.

| Split pair | Normalized text overlap | Shared product/hotel identifiers | Shared user identifiers |
|---|---:|---:|---:|
| `train vs valid` | 0 | 1,492 | 192 |
| `train vs test` | 0 | 1,438 | 187 |
| `valid vs test` | 0 | 510 | 99 |

Shared product/hotel or user identifiers are metadata overlap, not exact-text overlap. They do not alone prove leakage or contamination; they motivate a separate entity-held-out evaluation. Identifiers are source-scoped and raw values are not emitted.

The companion `scripts/create_group_heldout_splits.py` utility and `docs/group_heldout_evaluation_protocol.md` define an opt-in group-held-out evaluation. This is an evaluation-design artifact only; no model was trained or scored on such a split in this report.

