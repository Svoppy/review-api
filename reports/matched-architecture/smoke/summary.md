# Experiment Summary

- Input: `data/processed/joint_reviews.article30k.v2.matched-both-labels.jsonl`
- Fixed split seed: `42`
- Training seeds: `11`
- Evaluation scope: one-seed engineering smoke; validation metrics are exploratory.
- Test evaluation: intentionally skipped; no test metrics are reported.

## Validation metrics (exploratory)

| Model | Task | Full-label Macro-F1 | Supported-label Macro-F1 | Accuracy | Support | Class support |
|---|---|---:|---:|---:|---:|---|
| `multitask` | `authenticity` | 0.9295 +/- 0.0000 | 0.9295 +/- 0.0000 | 0.9302 +/- 0.0000 | 602 | authentic: 285, fake: 317 |
| `multitask` | `sentiment` | 0.6199 +/- 0.0000 | 0.9298 +/- 0.0000 | 0.9302 +/- 0.0000 | 602 | negative: 284, neutral: 0, positive: 318 |
| `single-task-authenticity` | `authenticity` | 0.9379 +/- 0.0000 | 0.9379 +/- 0.0000 | 0.9385 +/- 0.0000 | 602 | authentic: 285, fake: 317 |
| `single-task-sentiment` | `sentiment` | 0.6221 +/- 0.0000 | 0.9332 +/- 0.0000 | 0.9336 +/- 0.0000 | 602 | negative: 284, neutral: 0, positive: 318 |

Matched dataset sentiment support across 7,000 records: negative=3522, neutral=0, positive=3478. The full three-class Macro-F1 retains neutral with zero support.
