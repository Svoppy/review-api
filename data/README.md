# Data Acquisition Notes

This folder is intentionally empty in git. Real datasets should be downloaded or prepared locally.

## Current local state

The current workspace contains local raw copies only for:

- `RuReviews`
- `Perekrestok Reviews`
- `MAiDE-up`
- `Wildberries Review Dataset` (downloaded as research/non-commercial material; provenance is stored alongside raw export)

The collection pipeline also supports a public, de-identified Wildberries research dataset. It is not included in git; retrieve it explicitly through `scripts/download_public_datasets.py --datasets wildberries`. Its CC BY-NC-SA 4.0 licence permits research/non-commercial use with attribution and share-alike requirements.

An additional source, Yandex Geo Reviews 2023, is retrieved from the pinned Hugging Face mirror of Yandex's published dataset using `scripts/download_yandex_geo_reviews.py`. The script writes a separate, privacy-minimized corpus to `data/processed/yandex_geo_reviews.jsonl` and a machine-readable report to `reports/audit/yandex_geo_reviews.audit.json`. This is a Russian local-business review corpus, not an e-commerce product corpus. It is intended only for a separate sentiment/domain-shift analysis; it has no authenticity labels and must not be folded into the e-commerce authenticity training set. The upstream card identifies the dataset as MIT-licensed and the upstream README describes academic/research use. The script pins the source revision, drops organization names and addresses, hashes entity identifiers for grouping, excludes unrated rows, and redacts phone/email patterns. Use `scripts/deduplicate_review_corpus.py` against the intended model-development corpus before treating it as an external holdout; a deduplicated version against the prior article80k candidate is also saved locally.

There is no local `data/raw/opspam/` directory in this snapshot, and no local `FraudYelpDataset` review-text export has been prepared yet.

## Intended dissertation dataset stack

### Sentiment

- `RuReviews`: <https://github.com/sismetanin/rureviews>
- `Perekrestok Reviews`: <https://huggingface.co/datasets/lapki/perekrestok-reviews>
- `KazSAnDRA`: <https://github.com/IS2AI/KazSAnDRA>
- `Yandex Geo Reviews 2023` (external local-business sentiment benchmark only): <https://github.com/yandex/geo-reviews-dataset-2023>

### Authenticity

- `FraudYelpDataset`: <https://www.dgl.ai/dgl_docs/generated/dgl.data.FraudDataset.html>
- `OpSpam`: <https://myleott.com/op-spam.html>
- `MAiDE-up`: <https://huggingface.co/datasets/MichiganNLP/MAiDE-up>

## Local convention

Store raw files under task-specific subfolders, for example:

```text
data/raw/rureviews/
data/raw/perekrestok/
data/raw/fraudyelp/
data/raw/opspam/
data/raw/maide_up/
data/raw/wildberries/
```

Only the first three of those directories are currently present in this workspace. The Yandex dataset is streamed from its pinned public Hugging Face revision and normalized directly; organization addresses and names are not persisted in the processed export.

After normalization, export unified records into:

```text
data/processed/
```

## Unified schema target

Each processed record should contain:

- `text`
- `sentiment_label`
- `authenticity_label`
- `language`
- `domain`
- `source`
- `metadata`

## FraudYelp local export contract

For this repository, `FraudYelpDataset` is treated as a local text-export integration rather than a raw graph loader.

Recommended local filenames:

```text
data/raw/fraudyelp/reviews.jsonl
data/raw/fraudyelp/reviews.csv
data/raw/fraudyelp/yelp_reviews.jsonl
```

Each row should already contain review text plus a fraud label field. The current loader does not claim to consume arbitrary upstream DGL graph artifacts directly.
