"""Additional non-fine-tuned comparison systems for the audit (blocks 1-2).

Subcommands
  char-tfidf   character n-gram TF-IDF + logistic regression, refit on the v1 and
               v2 seed-42 train partitions (no vocabulary dependence).
  probe        frozen multilingual sentence encoder + logistic regression
               (--encoder e5 | bge); C chosen on the v1 validation partition.

Every system writes reports/extra-systems/predictions/<system>.json with label
predictions for the evaluation sets
  v1_valid / v1_test   historical seed-42 split of the 30k v1 corpus
  fresh                frozen entity-disjoint fresh test (manifest-checked)
  kazsandra / yandex   rating-derived external sentiment tests (22,500 rows)
Predictions only (no text). Large embedding caches go under models/extra-systems/.

Usage (repository root):
  PYTHONPATH=src .venv312/bin/python scripts/run_extra_baselines.py char-tfidf
  PYTHONPATH=src .venv312/bin/python scripts/run_extra_baselines.py probe --encoder e5 --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from reviewguard.data.pipeline import load_unified_records
from reviewguard.training.splits import split_unified_records

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/extra-systems/predictions"
CACHE = ROOT / "models/extra-systems"
V1 = ROOT / "data/processed/joint_reviews.article30k.jsonl"
V2 = ROOT / "data/processed/joint_reviews.article30k.v2.jsonl"
EXTERNAL = {
    "kazsandra": ROOT / "data/processed/external_tests/kazsandra_market_test_22500.jsonl",
    "yandex": ROOT / "data/processed/external_tests/yandex_geo_test_22500.jsonl",
}
V1_SIZES = {"train": 23975, "valid": 3013, "test": 3012}
TASKS = {"sentiment": "sentiment_label", "authenticity": "authenticity_label"}
ENCODERS = {
    "e5": {
        "name": "intfloat/multilingual-e5-base",
        "revision": "d128750597153bb5987e10b1c3493a34e5a4502a",
        "pooling": "mean",
        "prefix": "query: ",
    },
    "bge": {
        "name": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "pooling": "cls",
        "prefix": "",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fresh_rows() -> list[dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("evaluate_fresh_test", ROOT / "scripts/evaluate_fresh_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module.load_fresh()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def v1_split() -> dict[str, list[dict[str, Any]]]:
    split = split_unified_records(load_unified_records(V1), random_state=42)
    sizes = {k: len(v) for k, v in split.items()}
    if sizes != V1_SIZES:
        raise SystemExit(f"v1 split mismatch: {sizes}")
    return split


def eval_sets(split_v1: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    sets = {"v1_valid": split_v1["valid"], "v1_test": split_v1["test"], "fresh": load_fresh_rows()}
    for name, path in EXTERNAL.items():
        sets[name] = load_jsonl(path)
    return sets


def macro_f1(truth, pred) -> float:
    return float(f1_score(truth, pred, average="macro", zero_division=0))


def write_system(name: str, payload: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload["runtime"] = {"python": platform.python_version(), "platform": platform.platform()}
    payload["code_sha256"] = sha256_file(Path(__file__))
    (OUT / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False))
    print(f"wrote {OUT / (name + '.json')}", flush=True)


def quick_scores(sets, preds) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for set_name, by_task in preds.items():
        for task, labels in by_task.items():
            field = TASKS[task]
            idx = [i for i, r in enumerate(sets[set_name]) if r.get(field) is not None]
            if idx:
                out[f"{set_name}:{task}"] = round(
                    macro_f1([sets[set_name][i][field] for i in idx], [labels[i] for i in idx]), 4
                )
    return out


def run_char_tfidf(args) -> None:
    split_v1 = v1_split()
    sets = eval_sets(split_v1)
    snapshots = {"v1": split_v1["train"], "v2": split_unified_records(load_unified_records(V2), random_state=42)["train"]}
    for snap, train in snapshots.items():
        start = time.time()
        preds: dict[str, dict[str, list[str]]] = {s: {} for s in sets}
        zero_feature: dict[str, int] = {}
        for task, field in TASKS.items():
            rows = [r for r in train if r.get(field) is not None]
            pipe = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            analyzer="char_wb",
                            ngram_range=(2, 5),
                            min_df=2,
                            max_features=200_000,
                            sublinear_tf=True,
                            lowercase=True,
                        ),
                    ),
                    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
                ]
            )
            pipe.fit([r["text"] for r in rows], [r[field] for r in rows])
            for set_name, set_rows in sets.items():
                if task == "authenticity" and set_name in EXTERNAL:
                    continue
                texts = [r["text"] for r in set_rows]
                preds[set_name][task] = pipe.predict(texts).tolist()
                if task == "sentiment" and set_name in EXTERNAL:
                    X = pipe.named_steps["tfidf"].transform(texts)
                    zero_feature[set_name] = int((X.getnnz(axis=1) == 0).sum())
        system = f"char_tfidf_{snap}"
        write_system(
            system,
            {
                "system": system,
                "kind": "char_wb 2-5 TF-IDF (min_df=2, max_features=200k, sublinear) + balanced logistic regression",
                "train_snapshot": str((V1 if snap == "v1" else V2).relative_to(ROOT)),
                "train_partition": "seed-42 train",
                "zero_feature_rows_external": zero_feature,
                "quick_macro_f1": quick_scores(sets, preds),
                "predictions": preds,
                "seconds": round(time.time() - start, 1),
            },
        )


def embed(encoder_key: str, texts: list[str], device: str, batch_size: int, max_length: int) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = ENCODERS[encoder_key]
    tokenizer = AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"])
    model = AutoModel.from_pretrained(spec["name"], revision=spec["revision"], dtype=torch.float32).to(device).eval()
    order = np.argsort([len(t) for t in texts])  # length-sorted batches for speed
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            ids = order[start : start + batch_size]
            enc = tokenizer(
                [spec["prefix"] + texts[i] for i in ids],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            hidden = model(**enc).last_hidden_state
            if spec["pooling"] == "mean":
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            else:
                vec = hidden[:, 0]
            vec = torch.nn.functional.normalize(vec, dim=-1)
            out[ids] = vec.float().cpu().numpy()
            if (start // batch_size) % 100 == 0:
                print(f"  {encoder_key}: {start + len(ids)}/{len(texts)}", flush=True)
    return out


def run_probe(args) -> None:
    split_v1 = v1_split()
    sets = {"v1_train": split_v1["train"], **eval_sets(split_v1)}
    cache_dir = CACHE / args.encoder
    cache_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    emb: dict[str, np.ndarray] = {}
    for set_name, rows in sets.items():
        path = cache_dir / f"{set_name}.npy"
        if path.exists() and np.load(path, mmap_mode="r").shape[0] == len(rows):
            emb[set_name] = np.load(path)
            continue
        print(f"embedding {set_name} ({len(rows)} rows) with {args.encoder} on {args.device}", flush=True)
        emb[set_name] = embed(args.encoder, [r["text"] for r in rows], args.device, args.batch_size, args.max_length)
        np.save(path, emb[set_name])

    preds: dict[str, dict[str, list[str]]] = {s: {} for s in sets if s != "v1_train"}
    chosen_c: dict[str, Any] = {}
    for task, field in TASKS.items():
        tr = [i for i, r in enumerate(sets["v1_train"]) if r.get(field) is not None]
        va = [i for i, r in enumerate(sets["v1_valid"]) if r.get(field) is not None]
        y_tr = [sets["v1_train"][i][field] for i in tr]
        y_va = [sets["v1_valid"][i][field] for i in va]
        best = None
        for c in (0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=42)
            clf.fit(emb["v1_train"][tr], y_tr)
            score = macro_f1(y_va, clf.predict(emb["v1_valid"][va]).tolist())
            if best is None or score > best[0]:
                best = (score, c, clf)
        chosen_c[task] = {"C": best[1], "valid_macro_f1": round(best[0], 4)}
        for set_name in preds:
            if task == "authenticity" and set_name in EXTERNAL:
                continue
            preds[set_name][task] = best[2].predict(emb[set_name]).tolist()
    spec = ENCODERS[args.encoder]
    system = f"probe_{args.encoder}"
    write_system(
        system,
        {
            "system": system,
            "kind": f"frozen {spec['name']}@{spec['revision']} ({spec['pooling']} pooling, L2-normalised, max_length={args.max_length}) + balanced logistic regression",
            "train_snapshot": str(V1.relative_to(ROOT)),
            "train_partition": "seed-42 train; C selected on seed-42 validation from {0.1, 1, 10}",
            "selected_C": chosen_c,
            "quick_macro_f1": quick_scores({k: v for k, v in sets.items() if k != "v1_train"}, preds),
            "predictions": preds,
            "seconds": round(time.time() - start, 1),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("char-tfidf")
    probe = sub.add_parser("probe")
    probe.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    probe.add_argument("--device", default="cpu")
    probe.add_argument("--batch-size", type=int, default=32)
    probe.add_argument("--max-length", type=int, default=192)
    args = parser.parse_args()
    {"char-tfidf": run_char_tfidf, "probe": run_probe}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
