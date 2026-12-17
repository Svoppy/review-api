"""Read-only check of the legacy RuReviews loader. Run from the repository root."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

raw = Path("data/raw/rureviews/women-clothing-accessories.3-class.balanced.csv")
stored = Path("data/processed/rureviews.jsonl")
sample = Path("data/processed/joint_reviews.article30k.jsonl")

# Physical line number -> last physical line of the real TSV record.
end_lines = set()
raw_labels = Counter()
with raw.open(encoding="utf-8-sig", newline="") as stream:
    reader = csv.reader(stream, delimiter="\t", strict=True)
    assert next(reader) == ["review", "sentiment"]
    for review, label in reader:
        end_lines.add(reader.line_num)
        raw_labels[label] += 1
print("Original labels:", raw_labels)

# Replicate normalize_sentiment_label and load_rureviews at 64cf0a58.
def legacy_label(value):
    key = value.strip().lower()
    if key in {"negative", "neg", "-1", "bad", "anger", "sadness"}:
        return "negative", "literal"
    if key in {"neutral", "neu", "0", "mixed"}:
        return "neutral", "literal"
    if key in {"positive", "pos", "1", "good", "joy"}:
        return "positive", "literal"
    match = re.search(r"-?\d+(?:\.\d+)?", key.replace(",", "."))
    if not match:
        return None, None
    rating = float(match.group())
    return ("negative" if rating <= 2 else "neutral" if rating < 4 else "positive"), "numeric fallback"

def normalize(text):
    return " ".join(text.split())

counts = Counter()
reasons = Counter()
neutral_texts = set()
with raw.open(encoding="utf-8") as stream, stored.open(encoding="utf-8") as old:
    next(stream)
    buffer = ""
    for line_no, line in enumerate(stream, 2):
        if not line.strip() and not buffer:
            continue
        buffer += line
        candidate = buffer.rstrip("\n")
        if "\t" not in candidate:
            continue
        text, field = candidate.rsplit("\t", 1)
        label, mode = legacy_label(field)
        if not label:
            continue
        if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
            text = text[1:-1].replace('""', '"')
        row = json.loads(next(old))
        assert (normalize(text), label) == (row["text"], row["sentiment_label"]), line_no
        counts[label] += 1
        if label == "neutral":
            reasons[(mode, "at record end" if line_no in end_lines else "inside record")] += 1
            neutral_texts.add(row["text"])
        buffer = ""
    assert next(old, None) is None
print("All", sum(counts.values()), "exported rows matched:", counts)
print("Neutral labels by origin:", reasons)
with sample.open(encoding="utf-8") as rows:
    texts = [x["text"] for x in map(json.loads, rows) if x["source"] == "rureviews" and x["sentiment_label"] == "neutral"]
print("Neutral entries in v1 sample:", len(texts), "matched to legacy neutral outputs:", sum(t in neutral_texts for t in texts))
