# Experiment Summary

- Input: `data/processed/joint_reviews.article30k.v2.matched-both-labels.jsonl`
- Fixed split seed: `42`
- Training seeds: `11, 21, 42`
- Evaluation scope: validation-only exploratory run; validation metrics are exploratory.
- Test evaluation: intentionally skipped; no test metrics are reported.

## Validation metrics (exploratory)

| Model | Task | Full-label Macro-F1 | Supported-label Macro-F1 | Accuracy | Support | Class support |
|---|---|---:|---:|---:|---:|---|
| `multitask` | `authenticity` | 0.9469 +/- 0.0059 | 0.9469 +/- 0.0059 | 0.9474 +/- 0.0058 | 602 | authentic: 285, fake: 317 |
| `multitask` | `sentiment` | 0.6251 +/- 0.0006 | 0.9377 +/- 0.0010 | 0.9380 +/- 0.0010 | 602 | negative: 284, neutral: 0, positive: 318 |
| `single-task-authenticity` | `authenticity` | 0.9429 +/- 0.0061 | 0.9429 +/- 0.0061 | 0.9435 +/- 0.0060 | 602 | authentic: 285, fake: 317 |
| `single-task-sentiment` | `sentiment` | 0.6210 +/- 0.0040 | 0.9315 +/- 0.0060 | 0.9319 +/- 0.0060 | 602 | negative: 284, neutral: 0, positive: 318 |

