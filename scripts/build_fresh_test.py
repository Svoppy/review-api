"""Build and freeze an entity-disjoint test that no project model has trained, validated or been tuned on.

Components (each scored separately, never pooled across target definitions):
  * perekrestok / wildberries: rating-derived three-class sentiment, products
    (and Perekrestok users) absent from every project corpus, one review per product;
  * rureviews: the 900-text screened holdout from the repair sensitivity audit
    (scored before only by the two TF-IDF diagnostics, never by a Transformer);
  * maide_up: hotels absent from every project corpus, human-vs-AI provenance
    plus the binary source sentiment tag.

Screening against all project pools uses source-scoped product and user IDs,
normalized text identity, and whole-text token containment in both directions.
Review texts are written only under data/processed/fresh_test/ (local data);
the manifest under reports/fresh-test/ holds counts and hashes only.

Usage: PYTHONPATH=src .venv312/bin/python scripts/build_fresh_test.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_rureviews_repair_sensitivity import choose_holdout  # noqa: E402

DATA = ROOT / "data/processed"
OUT_DIR = DATA / "fresh_test"
MANIFEST = ROOT / "reports/fresh-test/manifest.json"
SEED = 42
PER_CLASS = {"perekrestok": 400, "wildberries": 400}
LABELS = ("negative", "neutral", "positive")
# joint_reviews.current is the full source union and article80k.candidate was
# built but never used to train, validate or evaluate any model
# (docs/article80k_candidate_dataset_note.md); neither defines exposure.
NOT_EXPOSING = {"joint_reviews.current.jsonl", "joint_reviews.article80k.candidate.jsonl"}
POOL_FILES = sorted(
    [p for p in DATA.glob("joint_reviews.*.jsonl") if p.name not in NOT_EXPOSING]
    + list((DATA / "learning_curves").glob("*.jsonl"))
    + list(DATA.glob("*.pilot*.jsonl"))
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm(text: str) -> str:
    return " ".join(str(text).casefold().split())


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def scoped(row: dict[str, Any], field: str) -> str | None:
    value = row.get(field)
    if value is None or str(value).strip() == "":
        return None
    return f"{row['source']}::{value}"


def contained_either_way(candidates: dict[str, Any], exposed: set[str]) -> set[str]:
    """Candidate texts contained in an exposed text, or containing a whole exposed text (>=3 tokens)."""
    flagged: set[str] = set()
    by_prefix: dict[tuple[str, ...], list[tuple[str, list[str]]]] = defaultdict(list)
    for text in candidates:
        tokens = text.split()
        by_prefix[tuple(tokens[:3])].append((text, tokens))
    for text in exposed:
        tokens = text.split()
        for start in range(len(tokens)):
            for width in (1, 2, 3):
                prefix = tuple(tokens[start : start + width])
                if len(prefix) != width:
                    continue
                for cand, full in by_prefix.get(prefix, ()):
                    if cand not in flagged and tokens[start : start + len(full)] == full:
                        flagged.add(cand)
    exposed_long = {t for t in exposed if len(t.split()) >= 3}
    for cand in candidates:
        if cand in flagged:
            continue
        tokens = cand.split()
        n = len(tokens)
        for width in range(3, n):
            if any(" ".join(tokens[s : s + width]) in exposed_long for s in range(0, n - width + 1)):
                flagged.add(cand)
                break
    return flagged


def main() -> int:
    exposed_products: set[str] = set()
    exposed_users: set[str] = set()
    exposed_texts: set[str] = set()
    pool_digests = {}
    for path in POOL_FILES:
        for row in iter_jsonl(path):
            exposed_texts.add(norm(row["text"]))
            for field, bucket in (("product_id", exposed_products), ("user_id", exposed_users)):
                key = scoped(row, field)
                if key:
                    bucket.add(key)
        pool_digests[str(path.relative_to(ROOT))] = sha256_file(path)

    rng = Random(SEED)
    components: dict[str, list[dict[str, Any]]] = {}
    audit: dict[str, Any] = {}

    for source, pool_name in (("perekrestok", "perekrestok.jsonl"), ("wildberries", "wildberries.jsonl")):
        candidates: dict[str, dict[str, Any]] = {}
        seen_texts: Counter = Counter()
        rows = [r for r in iter_jsonl(DATA / pool_name) if r.get("sentiment_label") in LABELS and norm(r["text"])]
        for r in rows:
            seen_texts[norm(r["text"])] += 1
        reasons: Counter = Counter()
        for r in rows:
            t = norm(r["text"])
            pid, uid = scoped(r, "product_id"), scoped(r, "user_id")
            if pid is None:
                reasons["no_product_id"] += 1
            elif pid in exposed_products:
                reasons["product_seen"] += 1
            elif uid is not None and uid in exposed_users:
                reasons["user_seen"] += 1
            elif t in exposed_texts:
                reasons["text_seen"] += 1
            elif seen_texts[t] > 1:
                reasons["repeated_text_in_pool"] += 1
            elif len(t.split()) < 3:
                reasons["fewer_than_3_tokens"] += 1
            else:
                candidates[t] = r
        by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t, r in candidates.items():
            by_product[scoped(r, "product_id")].append(r)
        # one review per product, chosen at random, then class quotas over products
        one_per_product = [rng.choice(sorted(v, key=lambda x: str(x["record_id"]))) for _, v in sorted(by_product.items())]
        by_class = {lab: [r for r in one_per_product if r["sentiment_label"] == lab] for lab in LABELS}
        chosen = []
        users_used: set[str] = set()
        contained_total = 0
        for lab in LABELS:
            pool = sorted(by_class[lab], key=lambda x: str(x["record_id"]))
            rng.shuffle(pool)
            # containment screening is costly; screen a 3x-quota prefix of the shuffled order
            prefix = pool[: 3 * PER_CLASS[source]]
            contained = contained_either_way({norm(r["text"]): r for r in prefix}, exposed_texts)
            contained_total += len(contained)
            picked = []
            for r in prefix:
                if norm(r["text"]) in contained:
                    continue
                uid = scoped(r, "user_id")
                if uid is not None and uid in users_used:
                    continue
                picked.append(r)
                if uid:
                    users_used.add(uid)
                if len(picked) == PER_CLASS[source]:
                    break
            chosen.extend(picked)
        reasons["token_containment_in_screened_prefix"] = contained_total
        components[source] = chosen
        audit[source] = {
            "pool_rows_with_label": len(rows),
            "excluded": dict(reasons),
            "eligible_products": len(by_product),
            "eligible_one_per_product_by_class": {k: len(v) for k, v in by_class.items()},
            "selected_by_class": dict(Counter(r["sentiment_label"] for r in chosen)),
        }

    holdout, ru_audit = choose_holdout()
    components["rureviews"] = [
        {
            "text": r.text,
            "source": "rureviews",
            "language": "ru",
            "domain": "ecommerce",
            "sentiment_label": r.label,
            "authenticity_label": None,
            "record_id": f"raw-ordinal:{r.ordinal}",
            "product_id": None,
            "user_id": None,
        }
        for r in holdout
    ]
    audit["rureviews"] = {"reused_holdout": ru_audit, "note": "scored before only by the TF-IDF repair diagnostic"}

    maide_rows = [r for r in iter_jsonl(DATA / "maide_up.jsonl") if r.get("authenticity_label") in {"authentic", "fake"}]
    m_reasons: Counter = Counter()
    m_cand: dict[str, dict[str, Any]] = {}
    m_counts = Counter(norm(r["text"]) for r in maide_rows)
    for r in maide_rows:
        t = norm(r["text"])
        pid = scoped(r, "product_id")
        if pid is None:
            m_reasons["no_hotel_id"] += 1
        elif pid in exposed_products:
            m_reasons["hotel_seen"] += 1
        elif t in exposed_texts:
            m_reasons["text_seen"] += 1
        elif m_counts[t] > 1:
            m_reasons["repeated_text_in_pool"] += 1
        else:
            m_cand[t] = r
    m_contained = contained_either_way(m_cand, exposed_texts)
    m_reasons["token_containment"] = len(m_contained)
    components["maide_up"] = sorted(
        (r for t, r in m_cand.items() if t not in m_contained), key=lambda x: str(x["record_id"])
    )
    audit["maide_up"] = {
        "pool_rows_with_provenance": len(maide_rows),
        "excluded": dict(m_reasons),
        "selected": len(components["maide_up"]),
        "hotels": len({scoped(r, "product_id") for r in components["maide_up"]}),
        "provenance_support": dict(Counter(r["authenticity_label"] for r in components["maide_up"])),
        "sentiment_support": dict(Counter(r["sentiment_label"] for r in components["maide_up"])),
        "languages": dict(Counter(r.get("language") for r in components["maide_up"])),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    file_digests = {}
    for name, rows in components.items():
        path = OUT_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        file_digests[name] = {"rows": len(rows), "sha256": sha256_file(path)}

    manifest = {
        "kind": "fresh_entity_disjoint_test",
        "frozen_before_training": True,
        "selection_seed": SEED,
        "code_sha256": sha256_file(Path(__file__)),
        "screening_pools": pool_digests,
        "exposed_counts": {
            "products": len(exposed_products),
            "users": len(exposed_users),
            "normalized_texts": len(exposed_texts),
        },
        "components": file_digests,
        "audit": audit,
        "analysis_plan": {
            "primary": "per-component Macro-F1 (sentiment: negative/neutral/positive; maide_up: provenance), paired v2-minus-v1 and multitask-minus-single-task",
            "uncertainty": "paired bootstrap over test records (one record per product), 2000 replicates; seed-averaged statistic",
            "checkpoint": "last optimizer step; no test-driven selection",
        },
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k in ("components", "audit")}, indent=1, ensure_ascii=False)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
