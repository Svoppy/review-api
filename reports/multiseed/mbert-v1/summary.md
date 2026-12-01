# Experiment Summary

- Input: `data/processed/joint_reviews.article30k.jsonl`
- Fixed split seed: `42`
- Training seeds: `11, 21, 42`

## Test Macro-F1

| Model | Task | Macro-F1 | Accuracy |
|---|---|---:|---:|
| `multitask` | `authenticity` | 0.9457 +/- 0.0087 | 0.9457 +/- 0.0087 |
| `multitask` | `sentiment` | 0.7538 +/- 0.0032 | 0.8857 +/- 0.0024 |

