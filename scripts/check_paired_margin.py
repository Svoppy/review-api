"""Read-only exploratory paired contrast for ReviewGuard. Run from repo root with NumPy.
Uses saved predictions, no retraining. Percentile intervals without multiplicity adjustment.
The unit for the pooled e-commerce test is one review, as in the manuscript.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

fresh = Path("data/processed/fresh_test")
reports = Path("reports/fresh-test")
manifest = json.loads((reports / "manifest.json").read_text())
pred = fresh / "predictions_cache.json"
assert hashlib.sha256(pred.read_bytes()).hexdigest() == json.loads(
    (reports / "randomization_test.json").read_text())["cache_sha256"]
cache = json.loads(pred.read_text())
rows = []
for component in ("perekrestok", "wildberries", "rureviews", "maide_up"):
    f = fresh / (component + ".jsonl")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == manifest["components"][component]["sha256"]
    rows.extend(map(json.loads, f.read_text().splitlines()))
assert len(rows) == 2863
idx = [i for i,row in enumerate(rows) if row["source"] in ("perekrestok","wildberries","rureviews")]
assert len(idx) == 2700
labels = ["negative","neutral","positive"]
def code(a):
    return np.array([labels.index(a[i]) for i in idx])
truth = code([r["sentiment_label"] for r in rows])
is_ru = np.array([rows[i]["source"] == "rureviews" for i in idx])
print("RuReviews class counts:", np.bincount(truth[is_ru]))
versions = ["v1","v2"]
seeds = [11,21,42]
systems = []
for v in versions:
    neural = [code(cache[f"models/multiseed/repair-paired-{v}/multitask/seed-{s}"]["sentiment"]) for s in seeds]
    correct = np.array([np.bincount(truth[is_ru & (p == truth)], minlength=3) for p in neural])
    print(v,"mean correct RuReviews (negative/neutral/positive):", correct.mean(axis=0))
    systems.append(neural + [code(cache["tfidf_"+v]["sentiment"])])
preds = np.array(systems)
# One 3 by 3 confusion matrix per model. Predictions are aligned on the same rows.
bins = 3 * truth + preds + 9 * np.arange(8).reshape(2,4,1)
def scores(sel):
    counts = np.bincount(bins[:,:,sel].reshape(-1), minlength=72).reshape(2,4,3,3)
    tp = np.diagonal(counts, axis1=2, axis2=3)
    return np.mean(2*tp / (counts.sum(axis=2)+counts.sum(axis=3)),axis=2)

def margin(f1):
    return f1[:,:3] - f1[:,3:4]

base = scores(slice(None))
report = json.loads((reports/"results.json").read_text())["scores"]
for i,v in enumerate(versions):
    for col,model in [(slice(0,3),"repair_"+v),(slice(3,4),"tfidf_"+v)]:
        assert np.allclose(base[i,col],report[model]["sentiment_ecommerce_pooled"]["macro_f1_by_seed"],rtol=0,atol=1e-12)
gaps = margin(base).mean(axis=1)
print("XLM-R minus TF-IDF per version:", gaps,"change:",gaps[1]-gaps[0])
n = len(idx)
rng = np.random.default_rng(20261217)
draws = []
for _ in range(10000):
    sel = rng.integers(n,size=n)
    pairs = rng.integers(3,size=3)
    a,b = margin(scores(sel))
    delta = b-a
    draws.append([delta.mean(),delta[pairs].mean()])
print("95% percentile intervals, first column records only, second records and paired seeds")
print(np.percentile(draws,[2.5,97.5],axis=0))
