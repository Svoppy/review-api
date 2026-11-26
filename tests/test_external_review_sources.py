from scripts.download_yandex_geo_reviews import build_dataset, normalize_yandex_row
from scripts.deduplicate_review_corpus import deduplicate_against_reference


def test_yandex_row_keeps_rating_as_sentiment_only_and_hashes_entity() -> None:
    row = {
        "text": "Отличное место, телефон +7 (700) 123-45-67, email me@example.org",
        "rating": 5,
        "name_ru": "Магазин у дома",
        "address": "Астана, улица Тестовая, 1",
        "rubrics": "Магазин продуктов",
    }

    record, redactions = normalize_yandex_row(row, 9)

    assert record is not None
    assert record["source"] == "yandex_geo"
    assert record["domain"] == "local_business"
    assert record["sentiment_label"] == "positive"
    assert record["authenticity_label"] is None
    assert record["record_id"] == "yandex_geo_000009"
    assert record["product_id"].startswith("org_")
    assert record["user_id"] is None
    assert record["metadata"]["domain_label"] == "Магазин продуктов"
    assert "Астана" not in str(record)
    assert "Магазин у дома" not in str(record)
    assert "[PHONE]" in record["text"]
    assert "[EMAIL]" in record["text"]
    assert redactions == 2


def test_yandex_rating_zero_is_excluded_not_mislabeled_negative() -> None:
    record, _ = normalize_yandex_row(
        {"text": "Нет оценки", "rating": 0, "name_ru": "A", "address": "B"},
        0,
    )
    assert record is None


def test_build_yandex_corpus_reports_rows_duplicates_and_rating_zero(tmp_path) -> None:
    rows = [
        {"text": "Хорошо", "rating": 5, "name_ru": "A", "address": "B", "rubrics": "Shop"},
        {"text": "Хорошо", "rating": 5, "name_ru": "A", "address": "B", "rubrics": "Shop"},
        {"text": "Без звезд", "rating": 0, "name_ru": "C", "address": "D", "rubrics": "Shop"},
    ]
    output = tmp_path / "yandex.jsonl"

    audit = build_dataset(rows, output)

    assert audit["input_rows_read"] == 3
    assert audit["output_rows"] == 2
    assert audit["excluded_empty_or_invalid_rating_rows"] == 1
    assert audit["exact_duplicate_rows"] == 1
    assert audit["unique_organization_groups"] == 1


def test_deduplicate_review_corpus_removes_normalized_reference_overlap(tmp_path) -> None:
    import json

    reference = tmp_path / "reference.jsonl"
    reference.write_text(
        json.dumps({"text": "Отзыв с пробелами"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    source = tmp_path / "source.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps({"text": "Отзыв   с пробелами", "record_id": "1"}, ensure_ascii=False),
                json.dumps({"text": "Новый текст", "record_id": "2"}, ensure_ascii=False),
                json.dumps({"text": "Новый   текст", "record_id": "3"}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "deduplicated.jsonl"

    audit = deduplicate_against_reference(source, reference, output)

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert audit["exact_text_matches_removed_or_overlapping"] == 0
    assert audit["normalized_text_matches_removed"] == 1
    assert audit["source_normalized_duplicate_rows_removed"] == 1
    assert audit["source_rows"] == 3
    assert audit["output_rows"] == 1
    assert records[0]["record_id"] == "2"
