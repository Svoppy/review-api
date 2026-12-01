# Experiment Summary

- Input: `data/processed/joint_reviews.article30k.jsonl`
- Fixed split seed: `42`
- Training seeds: `11, 21, 42`

## Test Macro-F1

| Model | Task | Macro-F1 | Accuracy |
|---|---|---:|---:|
| `multitask` | `authenticity` | 0.9581 +/- 0.0058 | 0.9581 +/- 0.0058 |
| `multitask` | `sentiment` | 0.7765 +/- 0.0101 | 0.9028 +/- 0.0066 |

