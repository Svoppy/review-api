from __future__ import annotations

"""Collect recent reviews from seller accounts the researcher is authorized to access.

This intentionally uses official seller APIs only. It does not crawl public pages,
collect other sellers' records, or send replies/actions to the marketplaces.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx

from reviewguard.data import map_rating_to_sentiment, normalize_text


WB_API = "https://feedbacks-api.wildberries.ru/api/v1/feedbacks"
YANDEX_API = "https://api.partner.market.yandex.ru/v2/businesses/{business_id}/goods-feedback"
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")


def redact_pii(text: str) -> tuple[str, int]:
    text, emails = EMAIL_RE.subn("[EMAIL]", text)
    text, phones = PHONE_RE.subn("[PHONE]", text)
    return text, emails + phones


def stable_digest(value: Any) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:20]


def normalize_wb_review(row: Mapping[str, Any], language: str) -> dict[str, Any] | None:
    text = normalize_text(row.get("text"))
    rating = row.get("productValuation")
    if not text or rating in (None, ""):
        return None
    try:
        rating = int(rating)
    except (TypeError, ValueError):
        return None
    if rating not in range(1, 6):
        return None
    text, redactions = redact_pii(text)
    review_id = row.get("id")
    if review_id in (None, ""):
        return None
    product_details = row.get("productDetails") or {}
    product_id = product_details.get("nmId") or row.get("nmId")
    return {
        "text": text,
        "source": "wildberries_seller_api",
        "language": language,
        "domain": "e_commerce",
        "sentiment_label": map_rating_to_sentiment(rating),
        "authenticity_label": None,
        "record_id": f"wb_{stable_digest(review_id)}",
        "title": None,
        "product_id": f"wb_product_{stable_digest(product_id)}" if product_id else None,
        "user_id": None,
        "rating": float(rating),
        "metadata": {
            "collection_method": "official_seller_api",
            "created_at": row.get("createdDate"),
            "sentiment_label_origin": "rating_heuristic",
            "rating_mapping": "1-2 negative; 3 neutral; 4-5 positive",
            "source_record_id": "sha256-truncated; original ID discarded",
            "pii_redaction_matches": redactions,
        },
    }


def normalize_yandex_market_review(row: Mapping[str, Any], language: str) -> dict[str, Any] | None:
    description = row.get("description") or {}
    text = normalize_text(" ".join(
        str(description.get(field) or "")
        for field in ("comment", "advantages", "disadvantages")
    ))
    statistics = row.get("statistics") or {}
    rating = statistics.get("rating")
    if not text or rating in (None, ""):
        return None
    try:
        rating = int(rating)
    except (TypeError, ValueError):
        return None
    if rating not in range(1, 6):
        return None
    review_id = row.get("feedbackId")
    if review_id in (None, ""):
        return None
    text, redactions = redact_pii(text)
    identifiers = row.get("identifiers") or {}
    offer_id = identifiers.get("offerId")
    return {
        "text": text,
        "source": "yandex_market_seller_api",
        "language": language,
        "domain": "e_commerce",
        "sentiment_label": map_rating_to_sentiment(rating),
        "authenticity_label": None,
        "record_id": f"ym_{stable_digest(review_id)}",
        "title": None,
        "product_id": f"ym_product_{stable_digest(offer_id)}" if offer_id else None,
        "user_id": None,
        "rating": float(rating),
        "metadata": {
            "collection_method": "official_seller_api",
            "created_at": row.get("createdAt"),
            "sentiment_label_origin": "rating_heuristic",
            "rating_mapping": "1-2 negative; 3 neutral; 4-5 positive",
            "source_record_id": "sha256-truncated; original ID discarded",
            "pii_redaction_matches": redactions,
        },
    }


def _request_json(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    params: Mapping[str, Any] | None = None,
    json_body: Mapping[str, Any] | None = None,
    retries: int = 3,
) -> dict[str, Any]:
    for attempt in range(retries + 1):
        response = client.request(
            method, url, headers=headers, params=params, json=json_body, timeout=30.0
        )
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == retries:
                response.raise_for_status()
            delay = response.headers.get("Retry-After")
            try:
                seconds = min(60.0, max(1.0, float(delay))) if delay else 2.0 ** attempt
            except ValueError:
                seconds = 2.0 ** attempt
            time.sleep(seconds)
            continue
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object from {url}")
        return payload
    raise RuntimeError(f"Request retries exhausted for {url}")


def fetch_wildberries(
    client: httpx.Client,
    token: str,
    *,
    max_rows: int,
    language: str,
    request_interval: float = 0.35,
    request_json: Callable[..., dict[str, Any]] = _request_json,
) -> list[dict[str, Any]]:
    headers = {"Authorization": token}
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    take = min(max_rows, 500)
    request_count = 0
    for is_answered in (False, True):
        skip = 0
        while len(records) < max_rows:
            if request_count:
                time.sleep(request_interval)
            payload = request_json(
                client, "GET", WB_API, headers=headers,
                params={"isAnswered": str(is_answered).lower(), "take": take, "skip": skip},
            )
            request_count += 1
            rows = (payload.get("data") or {}).get("feedbacks") or []
            for row in rows:
                rid = str(row.get("id") or "")
                if not rid or rid in seen_ids:
                    continue
                seen_ids.add(rid)
                record = normalize_wb_review(row, language)
                if record is not None:
                    records.append(record)
                    if len(records) >= max_rows:
                        break
            if len(rows) < take or not rows:
                break
            skip += len(rows)
    return records


def fetch_yandex_market(
    client: httpx.Client,
    token: str,
    business_id: str,
    *,
    max_rows: int,
    language: str,
    request_json: Callable[..., dict[str, Any]] = _request_json,
) -> list[dict[str, Any]]:
    headers = {"Api-Key": token}
    url = YANDEX_API.format(business_id=business_id)
    # The API permits at most six months per query; keep the initial pull bounded.
    now = datetime.now(timezone.utc)
    query_params: dict[str, Any] = {"limit": 50}
    query_body = {
        "reactionStatus": "ALL",
        "dateTimeFrom": (now - timedelta(days=180)).isoformat(timespec="seconds"),
        "dateTimeTo": now.isoformat(timespec="seconds"),
    }
    page_token: str | None = None
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    while len(records) < max_rows:
        params = dict(query_params)
        if page_token:
            params["pageToken"] = page_token
        payload = request_json(
            client, "POST", url, headers=headers, params=params, json_body=query_body
        )
        if payload.get("status") not in (None, "OK"):
            raise RuntimeError(f"Yandex Market API returned status={payload.get('status')!r}")
        result = payload.get("result") or {}
        rows = result.get("feedbacks") or []
        for row in rows:
            rid = str(row.get("feedbackId") or "")
            if not rid or rid in seen_ids:
                continue
            seen_ids.add(rid)
            record = normalize_yandex_market_review(row, language)
            if record is not None:
                records.append(record)
                if len(records) >= max_rows:
                    break
        page_token = (result.get("paging") or {}).get("nextPageToken")
        if not page_token or not rows:
            break
        time.sleep(0.35)
    return records


def deduplicate_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen_text: set[str] = set()
    output: list[dict[str, Any]] = []
    duplicate_count = 0
    for record in records:
        normalized = normalize_text(record["text"]).casefold()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in seen_text:
            duplicate_count += 1
            continue
        seen_text.add(digest)
        output.append(record)
    return output, duplicate_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect reviews from authorized Wildberries/Yandex Market seller APIs."
    )
    parser.add_argument("--source", choices=("all", "wildberries", "yandex_market"), default="all")
    parser.add_argument("--language", default="unknown", help="Language code only if known, e.g. ru")
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=Path("data/processed/live_seller_reviews.jsonl"))
    parser.add_argument("--audit-output", type=Path, default=Path("reports/audit/live_seller_reviews.audit.json"))
    parser.add_argument("--overwrite", action="store_true", help="Replace the selected output files")
    parser.add_argument(
        "--confirm-authorized-account", action="store_true",
        help="Confirm every selected token belongs to a seller account you control or are authorized to access",
    )
    args = parser.parse_args()
    if args.max_rows < 1:
        parser.error("--max-rows must be positive")
    if not args.confirm_authorized_account:
        parser.error("Pass --confirm-authorized-account only for seller accounts you control or are authorized to access")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output already exists (use --overwrite to replace): {args.output}")
    if args.audit_output.exists() and not args.overwrite:
        parser.error(f"Audit output already exists (use --overwrite to replace): {args.audit_output}")

    selected = {"wildberries", "yandex_market"} if args.source == "all" else {args.source}
    configurations = {
        "wildberries": (os.environ.get("WB_API_TOKEN"), None),
        "yandex_market": (os.environ.get("YANDEX_MARKET_API_TOKEN"), os.environ.get("YANDEX_MARKET_BUSINESS_ID")),
    }
    missing = [
        name for name in selected
        if not configurations[name][0] or (name == "yandex_market" and not configurations[name][1])
    ]
    available = selected - set(missing)
    if not available:
        parser.error(
            "No selected source has credentials configured. Set WB_API_TOKEN and/or "
            "YANDEX_MARKET_API_TOKEN plus YANDEX_MARKET_BUSINESS_ID in your local shell. "
            "Do not paste tokens into chat."
        )
    if missing:
        print(f"Skipping sources without local credentials: {', '.join(sorted(missing))}", file=sys.stderr)

    wb_token_type = os.environ.get("WB_API_TOKEN_TYPE", "base").strip().lower()
    wb_intervals = {
        "personal": 0.35,
        "service": 0.35,
        "base_with_secret": 0.35,
        "base": 12 * 60,
    }
    if "wildberries" in available and wb_token_type not in wb_intervals:
        parser.error(
            "WB_API_TOKEN_TYPE must be personal, service, base_with_secret, or base "
            "(default: base; conservative five-requests-per-hour pacing)."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    per_source_limit = max(1, args.max_rows // len(available))
    with httpx.Client(follow_redirects=False) as client:
        if "wildberries" in available:
            rows = fetch_wildberries(
                client, configurations["wildberries"][0], max_rows=per_source_limit,
                language=args.language, request_interval=wb_intervals[wb_token_type],
            )
            collected.extend(rows)
            source_counts["wildberries"] = len(rows)
        if "yandex_market" in available and len(collected) < args.max_rows:
            rows = fetch_yandex_market(
                client, configurations["yandex_market"][0], configurations["yandex_market"][1],
                max_rows=args.max_rows - len(collected), language=args.language,
            )
            collected.extend(rows)
            source_counts["yandex_market"] = len(rows)

    unique, duplicate_count = deduplicate_records(collected)
    temp_path = args.output.with_suffix(args.output.suffix + ".part")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            for record in unique:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        temp_path.replace(args.output)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    audit = {
        "collection_method": "official_seller_api",
        "sources": sorted(available),
        "source_counts_before_text_deduplication": dict(source_counts),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "period": "latest available reviews; Yandex Market query limited to last 180 days",
        "rows_received_after_field_validation": len(collected),
        "duplicate_text_rows_removed": duplicate_count,
        "output_rows": len(unique),
        "sentiment_label_origin": "rating-derived weak supervision; not human annotation",
        "authenticity_label": "null for every record; platform reviews are not ground truth for fraud/authenticity",
        "privacy": "author names and IDs discarded; source review/product IDs hashed; email/phone patterns redacted",
        "authorization_scope": "seller account controlled by the researcher or explicitly authorized for research access",
        "output_path": str(args.output),
    }
    args.audit_output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
