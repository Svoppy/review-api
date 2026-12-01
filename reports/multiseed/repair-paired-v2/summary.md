# Experiment Summary

- Input: `data/processed/joint_reviews.article30k.v2.jsonl`
- Fixed split seed: `42`
- Training seeds: `11, 21, 42`

## Test Macro-F1

| Model | Task | Macro-F1 | Accuracy |
|---|---|---:|---:|
| `multitask` | `authenticity` | 0.9363 +/- 0.0022 | 0.9364 +/- 0.0022 |
| `multitask` | `sentiment` | 0.7802 +/- 0.0091 | 0.8777 +/- 0.0057 |

