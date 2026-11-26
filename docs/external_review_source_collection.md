# External review-source collection log

Collection date: 2026-10-19. Scope: add a legally and methodologically defensible source without changing the existing `article30k`/`article80k` evidence or launching training.

## Added source

Yandex Geo Reviews Dataset 2023 was selected as an openly published, pinned source for a separate Russian local-business sentiment/domain-shift corpus. The upstream release describes 500,000 unique reviews from January–July 2023, organization reviews from Russia, and phone/email PII cleaning; its repository contains an MIT license. The Hugging Face mirror also advertises MIT and exposes 500,000 rows. We do not use direct live-site scraping.

The collection script pins revision `02366bc66bd43aa69e707747487ec8f3c22cac84`; it retains the review text, 1–5 rating, rubric/category, and a truncated SHA-256 entity-group identifier. It drops organization names and addresses, stores no reviewer IDs, redacts phone/email patterns, and excludes rating 0 because it cannot be mapped to a 1–5 sentiment class. Rating-derived sentiment is weak supervision, not human text annotation. `authenticity_label` remains null for every row. The corpus is kept separate from e-commerce and authenticity experiments.

The downloaded revision had 500,000 source rows. We excluded 200 records with rating 0 and retained 499,800. The resulting rating-derived sentiment counts are 46,439 negative, 21,686 neutral, and 431,675 positive. The script found 139 exact-text and 144 normalized-text duplicate rows within the corpus, 275,679 organization groups, and redacted 4,552 email/phone-pattern matches. A comparison against the complete earlier `joint_reviews.article80k.candidate.jsonl` found 63 exact and 67 normalized text overlaps. A second artifact removes normalized duplicates within Yandex and all normalized overlaps against that entire reference pool; this is a conservative pool-level purge, not a claim that all reference rows were model training data.

Reproduce with:

```sh
PYTHONPATH=src .venv312/bin/python scripts/download_yandex_geo_reviews.py
```

Outputs:

- `data/processed/yandex_geo_reviews.jsonl`
- `reports/audit/yandex_geo_reviews.audit.json`
- `data/processed/yandex_geo_reviews.article80k_deduped.jsonl`
- `reports/audit/yandex_geo_reviews.article80k_deduped.audit.json`

Deduplicate against a different corpus with:

```sh
.venv312/bin/python scripts/deduplicate_review_corpus.py \
  --input data/processed/yandex_geo_reviews.jsonl \
  --reference data/processed/joint_reviews.article80k.candidate.jsonl \
  --output data/processed/yandex_geo_reviews.article80k_deduped.jsonl \
  --audit-output reports/audit/yandex_geo_reviews.article80k_deduped.audit.json
```

## Sources reviewed but not merged

- **KazSAnDRA**: academically relevant and declares CC BY 4.0; 180,064 reviews, including 30,289 under the `Market` domain, with Russian/Kazakh and 1–5 scores. The identity of the `Market` source platform is not disclosed in the repository description, and the Hugging Face download requires accepting a contact-information sharing gate. Do not ingest/re-distribute the subset until source provenance/reuse scope is confirmed with the dataset authors. The rating supports sentiment only, not authenticity.
- **`akanat/russian_reviews_dataset`**: README reports about 112k Russian and 6.7k Kazakh reviews and an MIT repository license, but the referenced collection code reportedly used a non-public marketplace API. A code-repository license does not establish rights to the underlying reviews; exclude pending rights/provenance confirmation.
- **AI-Forever `ru-reviews-classification`**: derived from RuReviews; treat as potentially overlapping and do not count as an independent new source without row-level deduplication.
- **Google Maps, Yelp, and Tripadvisor**: not selected for bulk scraping. Current API/terms impose copying, model-use, access-tier, or redistribution restrictions; obtain explicit authorization before considering them.
- **Wildberries/Yandex Market seller APIs**: only collect reviews for a seller account the researcher controls or has written permission to access; do not crawl other sellers' data.

## Interpretation boundary

This source expansion increases the available review material but does not add ground-truth deceptive-review labels. Do not describe ratings as authenticity evidence, or Yandex organization reviews as e-commerce product reviews. Any model evaluation on this corpus must be reported separately as rating-supervised sentiment transfer across domain, with the group identifier used to prevent organizations from crossing partitions.
