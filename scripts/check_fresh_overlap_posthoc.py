"""Post hoc overlap and sensitivity check for the frozen fresh test (DG 2027 paper, Section IV-C).

Read-only: no retraining, no changes to the frozen test or caches. Verifies the
manifest digests, finds fresh-test records that contain a complete earlier text of
at least three tokens, re-computes the RuReviews and pooled e-commerce paired
bootstrap with and without those records, and prints the hotel language mix and
grouping-key statistics. Prints aggregates only.

Run from the repository root:
    .venv312/bin/python -B scripts/check_fresh_overlap_posthoc.py \
        > reports/fresh-test/posthoc_overlap_check.txt
Requires the local source pools, data/processed/fresh_test/ and the prediction cache.
"""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path.cwd()/'src'),str(Path.cwd()/'scripts')]
import evaluate_fresh_test as ev
from reviewguard.training.splits import split_unified_records
from build_fresh_test import contained_either_way, norm
manifest=json.loads(ev.MANIFEST.read_text())
fresh=ev.load_fresh()
exposed=set()
train={}
sources=collections.defaultdict(set)
for name,digest in manifest['screening_pools'].items():
    path=Path(name)
    assert ev.sha256_file(path)==digest
    rows=list(map(json.loads,path.read_text().splitlines()))
    for row in rows:
        t=norm(row['text'])
        exposed.add(t)
        sources[t].add(row['source'])
    if path.name in ('joint_reviews.article30k.jsonl','joint_reviews.article30k.v2.jsonl'):
        train[path.name]={norm(r['text']) for r in split_unified_records(rows,random_state=42)['train']}
flagged=set()
train_hit={k:set() for k in train}
lengths=collections.Counter()
source_counts=collections.Counter()
for i,r in enumerate(fresh):
    w=norm(r['text']).split()
    for a in range(len(w)-2):
        for b in range(a+3,len(w)+1):
            phrase=' '.join(w[a:b])
            if phrase in exposed:
                flagged.add(i)
                lengths[b-a]+=1
                source_counts.update(sources[phrase])
                for k,tr in train.items():
                    if phrase in tr: train_hit[k].add(i)
print('Flagged records:',len(flagged),collections.Counter(fresh[i]['_component'] for i in flagged))
print('Sequences by length:',lengths,'sources:',source_counts)
print('Records with a match in training:',{k:len(v) for k,v in train_hit.items()},'union:',len(set.union(*train_hit.values())))
print('Labels:',collections.Counter(fresh[i]['sentiment_label'] for i in flagged))
official=contained_either_way({norm(r['text']):1 for r in fresh}, exposed)
assert {norm(fresh[i]['text']) for i in flagged}==official
print('Confirmed with the project bidirectional filter.')
cache_file=Path('data/processed/fresh_test/predictions_cache.json')
assert ev.sha256_file(cache_file)==json.loads(Path('reports/fresh-test/randomization_test.json').read_text())['cache_sha256']
cache=json.loads(cache_file.read_text())
names=[key for v in ['v1','v2'] for key in ['tfidf_'+v]+[f'models/multiseed/repair-paired-{v}/multitask/seed-{s}' for s in (11,21,42)]]
code={s:i for i,s in enumerate(ev.SENT3)}
for view,seed in [('sentiment_rureviews',20261126),('sentiment_ecommerce_pooled',20260101)]:
    for excluded in (set(),flagged):
        idx=[i for i in ev.view_indices(fresh,view) if i not in excluded]
        y=np.array([code[fresh[i]['sentiment_label']] for i in idx])
        pred=np.array([[code[cache[k]['sentiment'][i]] for i in idx] for k in names])
        cells=3*y+pred
        def stats(sel):
            cm=np.array([np.bincount(row,minlength=9) for row in cells[:,sel]]).reshape(-1,3,3)
            f=(2*cm.diagonal(axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))).mean(axis=1)
            return np.array([f[5:].mean()-f[1:4].mean(),f[1:4].mean()-f[0],f[5:].mean()-f[4]])
        observed=stats(np.arange(len(y)))
        rng=np.random.default_rng(seed)
        ci=np.percentile([stats(rng.integers(0,len(y),len(y))) for _ in range(2000)],[2.5,97.5],axis=0)
        print(view,len(y),'(XLM-R v2-v1, XLM-R minus TF-IDF v1, XLM-R minus TF-IDF v2)')
        print('estimate, then lower and upper 95% paired record bootstrap bounds')
        print(np.vstack((observed,ci)).round(6))

snapshot=list(map(json.loads,Path('data/processed/joint_reviews.article30k.jsonl').read_text().splitlines()))
split=split_unified_records(snapshot,random_state=42)
known={x['product_id'] for x in split['train'] if x['source']=='maide_up'}
for flag in [True,False]:
    hotels=[x for x in split['test'] if x['source']=='maide_up' and (x['product_id'] in known)==flag]
    print('v1 seen:',flag,'Chinese/total',sum(x['language']=='zh' for x in hotels),len(hotels))
hotels=[x for x in fresh if x['source']=='maide_up']
print('fresh Chinese/total',sum(x['language']=='zh' for x in hotels),len(hotels))
authors=collections.Counter(x['user_id'] for x in snapshot if x['source']=='perekrestok')
print('Perekrestok author strings, most frequent count',len(authors),max(authors.values()))
for group in (snapshot,fresh):
    hotels=[x for x in group if x['source']=='maide_up']
    print('hotel grouping key equals title',sum(x['product_id']==x['title'] for x in hotels),len(hotels))
