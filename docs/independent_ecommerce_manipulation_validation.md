# Independent e-commerce review manipulation validation

## Decision

The current MAiDE-up provenance label and the dissertation's broader
e-commerce authenticity claim are different targets. MAiDE-up distinguishes
human-authored from AI-generated hotel-review text. It does not label paid,
deceptive, or otherwise manipulated human reviews. Keep those outcomes as
separate research targets.

The strongest public candidate found for a narrowly scoped real-world
manipulation study is the 2019–2020 Amazon recruitment evidence release
maintained by the study coauthors:

- [Dataset repository and README](https://github.com/bretthollenbeck/fake-reviews-data)
- [Primary evidence paper, He et al. (2022)](https://doi.org/10.1073/pnas.2211932119)

The paper reports directly observed seller recruitment and paid review
campaign evidence. The release includes review text, product/reviewer
classifications, campaign timing, and identifiers that make product-grouped
analysis possible. Its review-level labels are constructed from combinations
of evidence and classifier outputs. They are therefore evidence-derived labels,
not independent adjudications of every review. The release README also calls
campaign start an imperfect proxy and says Amazon deletion flags are unreliable
after 15 June 2020.

The source repository lists an MIT license, but it does not clearly state that
the license covers the underlying Amazon review text. Before downloading,
redistributing, or using the data in a public artifact, verify the data-use
terms with the source authors and the intended venue/institution. Do not scrape
Amazon or copy review text from secondary mirrors.

## Target and claim boundary

If adopted, name the target narrowly: **evidence-derived detection of
recruited/incentivized positive Amazon reviews in the 2019–2020 collection**.
This does not establish detection of all fake reviews, AI-generated reviews,
Kazakhstan or Russian e-commerce fraud, or dishonest claims in ordinary
consumer reviews.

The existing two-task model cannot be evaluated against this target by
relabeling MAiDE-up `authentic`/`fake` outputs. Human-vs-AI authorship and
recruited-review manipulation are separate axes. A study of the latter needs a
separate deception head/model and a matched architecture comparison for that
target, or the article must keep the narrower MAiDE-up provenance claim.

## Data and protocol gates

Complete these gates before constructing a test split or scoring a model:

1. Record the exact release URL, retrieval date, file hash, README revision,
   cited paper version, license text, and written institutional/venue decision
   on use and redistribution of review text.
2. Inspect the schema and missingness without using outcome metrics to choose a
   favorable subset. Preserve source review, product, reviewer, rating, and
   campaign-date fields where permitted; keep raw identifiers private if
   required by the license or ethics decision.
3. Publish a predeclared label rule with separate strict and sensitivity
   tiers. The rule must state how it uses product campaign evidence, reviewer
   classifications, ratings, and dates. Do not treat an unknown or missing
   field as evidence of a genuine review. Exclude ambiguous rows from the
   strict tier and report their count.
4. Split by `product_id` before model selection. Keep all reviews for a product
   in one partition. Hash normalized review text and ensure duplicates do not
   cross partitions or overlap any project corpus already used for training,
   validation, or model selection.
5. Freeze the test product IDs, row IDs, labels, and analysis plan. Do not tune
   thresholds, select checkpoints, or choose label rules using the test set.
6. Report product and review counts, class support, label-rule tier, source and
   time coverage, sensitivity analyses, per-class precision/recall/F1, PR-AUC,
   and product-clustered uncertainty. Treat example-level intervals as
   descriptive when multiple reviews share a product or reviewer.
7. If the release's license, label construction, or retained group IDs do not
   support the planned use, do not substitute a Kaggle mirror with unclear
   provenance. Narrow the paper's claim or design a separately approved
   annotation study.

## Alternatives and limits

DeRev is a small Amazon book-review benchmark with labels tied to suspect and
innocent book groups; it cannot provide a clean both-class product-heldout
test. YelpChi/YelpNYC/YelpZip retain business and reviewer identifiers, but
their labels reflect platform filtering and their domain is hospitality, so
they are proxy labels rather than verified e-commerce deception. AI-generated
review corpora, including MAiDE-up, test authorship provenance and should not
be presented as ground truth for paid deception.

## Current status

Source discovery is complete; the dataset has not been downloaded or added to
the repository. License scope, exact label construction, data-use approval,
and the dissertation's choice between the narrow provenance target and an
additional manipulation target remain unresolved. No external performance
result is available.
