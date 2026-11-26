# Live marketplace review collection

The project now has a bounded collector for current reviews exposed through the
Wildberries and Yandex Market seller APIs. It does not scrape HTML pages or
access reviews belonging to sellers whose accounts the researcher does not
control or have written authorization to use.

## Configure access locally

Create API tokens in the seller account, with only the review/communication
scope needed. Do not commit tokens, put them in a config file, or send them in
chat. In a local zsh terminal, enter them without echoing:

```zsh
read -s "WB_API_TOKEN?Wildberries API token: "
export WB_API_TOKEN
export WB_API_TOKEN_TYPE="personal"
```

`WB_API_TOKEN_TYPE` accepts `personal`, `service`, `base_with_secret`, or
`base`. If omitted, the collector uses the conservative `base` rate limit
(five requests per hour); that can make large WB pulls take a long time. Set the
value to the token's actual documented type, not merely to speed up collection.

For Yandex Market, set the API key and business cabinet ID:

```zsh
read -s "YANDEX_MARKET_API_TOKEN?Yandex Market API key: "
export YANDEX_MARKET_API_TOKEN
export YANDEX_MARKET_BUSINESS_ID="YOUR_BUSINESS_ID"
```

## Run

From the repository root:

```sh
PYTHONPATH=src .venv312/bin/python scripts/collect_live_seller_reviews.py \
  --source all \
  --language ru \
  --max-rows 5000 \
  --confirm-authorized-account
```

If only one platform is available, choose `--source wildberries` or
`--source yandex_market`. The output is a new, separate JSONL corpus at
`data/processed/live_seller_reviews.jsonl`; a provenance/count audit is written
to `reports/audit/live_seller_reviews.audit.json`. Existing outputs are not
replaced unless `--overwrite` is explicitly passed.

The Yandex Market API call is limited to the latest 180 days per its documented
maximum six-month query interval, with API pagination. The collector hashes
platform review and product identifiers, discards reviewer names/IDs, redacts
email and phone patterns, and drops image/video URLs. It also deduplicates
normalized text across the selected sources. Review rating is only a weak
sentiment label (1–2 negative, 3 neutral, 4–5 positive). Authenticity remains
unknown; the collector does not establish that any review is genuine or fake.

Before using the collected text for model training, sharing it, or publishing a
redistributed corpus, verify the current marketplace API terms and obtain any
required permission. API access to a seller's own reviews is not by itself a
license to redistribute those reviews. Manually review the output for personal
information not covered by the basic email/phone redaction and document the
collection date, filters, exclusions, API/token scope, and consent basis in the
research protocol.
