# Experiment Summary

- Input: `data/processed/joint_reviews.article30k.jsonl`
- Fixed split seed: `42`
- Training seeds: `11, 21, 42`

## Test Macro-F1

| Model | Task | Macro-F1 | Accuracy |
|---|---|---:|---:|
| `multitask` | `authenticity` | 0.9543 +/- 0.0057 | 0.9543 +/- 0.0057 |
| `multitask` | `sentiment` | 0.7739 +/- 0.0034 | 0.8983 +/- 0.0013 |

