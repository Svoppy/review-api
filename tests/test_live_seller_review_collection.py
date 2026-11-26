from scripts.collect_live_seller_reviews import (
    deduplicate_records,
    fetch_wildberries,
    fetch_yandex_market,
    normalize_wb_review,
    normalize_yandex_market_review,
)


def test_wb_normalizer_drops_author_redacts_pii_and_leaves_authenticity_unknown():
    record = normalize_wb_review(
        {
            "id": "review-1",
            "text": "Хороший товар, пишите me@example.org или +7 700 123 45 67",
            "productValuation": 5,
            "createdDate": "2026-10-01T10:00:00Z",
            "userName": "buyer-name",
            "productDetails": {"nmId": 12345},
        },
        "ru",
    )
    assert record is not None
    assert record["source"] == "wildberries_seller_api"
    assert record["sentiment_label"] == "positive"
    assert record["authenticity_label"] is None
    assert record["user_id"] is None
    assert record["record_id"] != "review-1"
    assert "buyer-name" not in str(record)
    assert "[EMAIL]" in record["text"] and "[PHONE]" in record["text"]


def test_yandex_market_normalizer_combines_review_fields_and_hashes_ids():
    record = normalize_yandex_market_review(
        {
            "feedbackId": 77,
            "createdAt": "2026-10-01T10:00:00Z",
            "author": "buyer-name",
            "description": {"comment": "Нормально", "advantages": "Цена", "disadvantages": "Нет"},
            "statistics": {"rating": 3},
            "identifiers": {"offerId": "sku-1"},
        },
        "ru",
    )
    assert record is not None
    assert record["source"] == "yandex_market_seller_api"
    assert record["sentiment_label"] == "neutral"
    assert record["authenticity_label"] is None
    assert record["text"] == "Нормально Цена Нет"
    assert "buyer-name" not in str(record)
    assert record["record_id"] != "77"


def test_wildberries_fetch_paginates_over_both_answer_states():
    calls = []

    def fake_request(_client, method, url, **kwargs):
        calls.append((method, url, kwargs["params"]))
        is_answered = kwargs["params"]["isAnswered"]
        if kwargs["params"]["skip"] == 0:
            return {"data": {"feedbacks": [{
                "id": f"id-{is_answered}", "text": "review", "productValuation": 4,
                "productDetails": {"nmId": 1},
            }]}}
        return {"data": {"feedbacks": []}}

    rows = fetch_wildberries(
        None, "secret", max_rows=4, language="ru", request_interval=0, request_json=fake_request
    )
    assert len(rows) == 2
    assert [call[2]["isAnswered"] for call in calls] == ["false", "true"]


def test_yandex_market_fetch_follows_next_page_token():
    calls = []

    def fake_request(_client, method, url, **kwargs):
        calls.append((method, url, kwargs["params"].copy()))
        if len(calls) == 1:
            return {"status": "OK", "result": {
                "feedbacks": [{"feedbackId": 1, "description": {"comment": "one"}, "statistics": {"rating": 4}}],
                "paging": {"nextPageToken": "next"},
            }}
        return {"status": "OK", "result": {
            "feedbacks": [{"feedbackId": 2, "description": {"comment": "two"}, "statistics": {"rating": 2}}],
            "paging": {},
        }}

    rows = fetch_yandex_market(None, "secret", "123", max_rows=5, language="ru", request_json=fake_request)
    assert len(rows) == 2
    assert calls[0][2].get("pageToken") is None
    assert calls[1][2]["pageToken"] == "next"
    assert "/businesses/123/" in calls[0][1]


def test_normalized_duplicate_text_removed_across_sources():
    base = {"text": "Один отзыв", "record_id": "a", "source": "a"}
    duplicate = {"text": "  ОДИН   отзыв ", "record_id": "b", "source": "b"}
    output, duplicates = deduplicate_records([base, duplicate])
    assert len(output) == 1
    assert duplicates == 1
