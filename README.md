# FeedRank

FeedRank is a local, production-shaped personalized feed ranking system. It keeps the recommendation pipeline visible end to end:

```mermaid
flowchart LR
  E[Events] --> F[Feature state / EMA preferences]
  F --> C[Candidate generation]
  C --> H[Feature hydration]
  H --> R[Binary or multi-task ranker]
  R --> M[Multi-objective reranker]
  M --> B[Business / wellbeing signals]
  B --> O[Feed + trace + impression log]
  O --> E
```

The repository is a single-process local prototype, not a claim of production traffic or production lift. Its value is that the system boundaries, evaluation assumptions, ranking signals, and operational tradeoffs are inspectable.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -X utf8 -m uvicorn backend.main:app --reload
```

Open <http://127.0.0.1:8000>. On first startup the app creates a synthetic SQLite dataset under `data/`, trains local artifacts, and serves the frontend.

Docker:

```bash
docker compose up --build
```

The seed data is synthetic and deterministic at generation time. Interaction simulation is an explicit API action; experiment results are not pre-populated at startup.

## What is implemented

| Area | Implementation | Evidence / entry point |
|---|---|---|
| Persistence | SQLite + SQLAlchemy users, posts, interactions, impressions | `backend/db/database.py` |
| Candidate generation | NumPy two-tower model with FAISS when installed; deterministic fallback sources | `ml/neural_retrieval.py`, `backend/main.py` |
| Features | Circadian EMA affinity, time encodings, content quality, virality, category×time features | `ml/ranking_service.py` |
| Ranking | Binary XGBoost ranker plus optional four-head multi-task ranker | `ml/ranking_service.py`, `ml/multitask_ranker.py` |
| Reranking | Greedy category-diversity penalty and time-aware wellbeing bonus | `ml/feed_health.py` |
| Online updates | In-memory event queue and feature-store interface | `ml/event_pipeline.py` |
| Evaluation | Chronological splits, ROC-AUC, PR-AUC, Brier, NDCG@K, MAP@K, Recall@K | `ml/evaluation.py` |
| Experiments | Deterministic user assignment, observed impression/interaction accounting, SPRT | `ml/ab_testing.py`, `ml/observability.py` |
| Model lifecycle | Versioned local artifacts and active model metadata | `ml/model_registry.py` |
| Observability | Stage latency, p50/p95/p99, RPS, cache counters, score/diversity distributions | `/api/observability`, `/metrics` |
| Product surface | Feed simulator, user insights, retraining controls, ranking trace fields | `frontend/index.html` |

## Ranking request

`GET /api/feed/{user_id}` runs the serving path and returns:

- ranked posts with score, candidate source, task contributions, and numeric ranking signals;
- feed health: diversity, freshness, echo-chamber risk, wellbeing, and alerts;
- `trace` with a trace id, stage counts, stage latency, source coverage, model version, and total request latency;
- `retrieval` metadata and actual source coverage;
- optional replay payloads for the candidate, base-ranking, and final-feed states.

For a non-mutating preview/replay, use:

```text
/api/feed/0?hour=22&record_impression=false&include_replay=true
```

Normal feed serving records impressions because this local app is also an experimentation simulator. The explicit flag prevents replay and comparison calls from contaminating observed experiment data.

## Candidate generation

The active retriever trains a small two-tower model on engaged synthetic interactions and builds a FAISS inner-product index when available. The response records provenance from:

- `ANN_INTEREST`
- `TRENDING`
- `FRESHNESS`
- `EXPLORATION`
- `POPULARITY_FALLBACK`

The seed corpus is intentionally small, so sources can overlap. An item may therefore expose multiple `candidate_sources` instead of pretending that a single source was responsible.

## Ranking signals and explanations

Signals returned on each post are numeric and intentionally labelled as ranking signals, not causal explanations:

- engagement probability or multi-task blended score;
- circadian affinity for the user and requested hour;
- content quality and virality;
- diversity adjustment from the reranker;
- wellbeing adjustment from the requested hour.

Rule-based reason chips are a product explanation layer. They should not be interpreted as SHAP or causal attribution. Model artifact metadata and feature importance are exposed through `/api/model/status` and `/api/models`.

## Evaluation methodology

Training uses chronological train, validation, and final-test intervals. Early stopping selects the tree count on validation, the final model is refit on train plus validation, and the final test is used only for reported metrics. Circadian features are replayed before each event outcome; rows with equal timestamps share the same pre-event state. The persisted serving clock stops at the train/validation boundary.

Interactions carry a source: `synthetic_seed`, `synthetic_simulation`, or `observed`. Training chooses one cohort explicitly (`synthetic` or `observed`) and reports its source counts; old rows whose provenance cannot be recovered are marked `legacy_unknown` and excluded. The default demo trains on the synthetic cohort. Its labels follow known category/time/content formulas, so good offline metrics demonstrate pipeline behavior, not real-world recommendation lift. No synthetic results are presented as observed traffic or causal lift.

### Reproducible offline ranking walkthrough

From a clean checkout, use Python 3.11.18 (the pinned CI runtime), install the small CPU-only evaluation environment, then run the focused suite and benchmark from the repository root:

```bash
python -m venv .venv-evaluation
# Windows: .venv-evaluation\Scripts\activate
# Linux/macOS: source .venv-evaluation/bin/activate
python -m pip install -r requirements-evaluation.txt
python -m pytest -q tests/test_evaluation.py tests/test_offline_evaluation.py
python -m ml.offline_evaluation
```

The JSON report can be selected with `--json --seed 42 --ks 1,3,5`. CI uses Python 3.11.18 and installs the same pinned evaluation dependencies.

It compares the existing no-model EMA category fallback with smoothed item CTR from prior candidate exposures and a recency baseline (newest `created_at`, or last prior exposure when dates are absent). All rank only candidates listed in each timestamped slate, returning at most K. The default is a tiny hand-authored fixture: it checks evaluation mechanics only and says nothing about real users or product improvement. Equal timestamps stay together; each test batch is ranked before its outcomes update state for later batches. Recall@K is pooled clicked candidates ranked in the top K divided by all clicked candidates. NDCG@K is the mean over positive slates. Catalog coverage is unique recommended items divided by the union of catalog items available by evaluated impression time; undated catalog items are assumed available. Freshness reports mean item age in days and share no older than seven days, using only recommendations with `created_at`, plus the fraction of recommendations with timestamps. The synthetic slate fixture does not compute confidence intervals: its held-out split has three slates and three users, too little for useful uncertainty estimates. The separate KuaiRand observed-event evaluator reports user-cluster bootstrap intervals for its own larger cohort. Results are descriptive offline metrics, not causal lift. Because logged slates contain only items actually displayed, these scores cannot evaluate unseen candidate retrieval or establish how users would respond to a different slate.

For an optional public-data exercise, Microsoft says MIND-small is limited to **non-commercial research**, requires accepting its [Microsoft Research License Terms](https://msnews.github.io/) before download, and grants no additional intellectual-property rights in the underlying article documents. MIND-small contains only train and validation splits. Read and accept the terms yourself; this repository neither downloads data nor accepts terms on your behalf. The official [format description](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md?plain=1) documents five tab-separated behavior fields. Its news section says seven columns but lists and exemplifies eight; the importer accepts either width and reads only the article ID. To try the train split after you have independently accepted the terms:

```bash
python -m ml.mind_import --news path/to/MINDsmall_train/news.tsv --behaviors path/to/MINDsmall_train/behaviors.tsv --output mind_small.json --limit-impressions 10000 --confirm-research-license
python -m ml.offline_evaluation --dataset mind_small.json
```

For a validation file, use `--split validation` and the corresponding local `MINDsmall_dev` paths. The importer checks the documented TSV widths, omits article text, maps every MIND category to FeedRank's generic `news` category, and cannot report catalog freshness because the news TSV has no publication timestamp. It also does not initialize user preferences from the behavior history column: that column lists clicked IDs but has no per-click timestamps for FeedRank's time-specific EMA. The 10,000-impression default cap keeps the JSON export and CPU replay bounded; results are still only about the selected logged candidate slates. Clicks are observational, and the category mapping and exposure selection prevent claims about FeedRank's complete retrieval/ranking stack or causal lift. Keep the export local and obey the terms.

### Public-data access decision

The default slate-ranking command still uses only its tiny synthetic fixture. The official MIND download page requires each user to read and accept Microsoft's research license before download, so using MIND requires you to accept those terms yourself and provide local files; this repo does not click through or fetch them.

I also checked the [official ZOZO Open Bandit Dataset release](https://research.zozo.com/data.html) and its [small-sample documentation](https://github.com/st-tech/zr-obp/blob/master/obd/README.md). It is described as research data (the official page specifically names university/public research institutions and researchers); no separate dataset license was verified here. Its public small sample is 10,000 rows per campaign/policy, while the full release is described as 26 million rows. The listed schema has timestamps, item IDs, positions, clicks, and propensities, but no user ID or stable slate/impression key in the documented fields. It therefore cannot be safely grouped into exact multi-item slates for this evaluator, and it is not imported or downloaded.

The official [EB-NeRD challenge page](https://www.recsyschallenge.com/2024/) documents impression-level candidate lists, but describes a dataset with over 600 million impression logs and separate train/validation/test access. No registration, terms, or data access was completed.

### KuaiRand-Pure observed-exposure benchmark

KuaiRand-Pure provides a separate, CPU-feasible binary outcome-prediction path. The official [Zenodo record](https://zenodo.org/records/10439422) labels the dataset CC BY 4.0 and lists a 47.4 MB archive. The archive `LICENSE` and the [project repository LICENSE](https://github.com/ZRNB/kuairand/blob/main/LICENSE) say CC BY-SA 4.0. Until the curators resolve this discrepancy, use the more restrictive CC BY-SA 4.0 terms for local analysis, provide attribution, and do not redistribute the data or row-level derivatives. No click-through terms are required or accepted. The [official project description](https://kuairand.com/) recommends the larger 1K/27K sets for complete sequential work and cautions that Pure has incomplete sequential logs.

The evaluator uses only `log_random_4_22_to_5_08_pure.csv` rows with `is_rand=1` and one `tab` at a time (default 1). A row is one observed user/video exposure event. There is no impression/slate ID or ordered candidate list, so it does not invent slates, sample unexposed negatives, or report Recall/NDCG. The 0/1 target remains the source field name `is_click`: the official schema says it means a click in the two-column UI and valid-play in the single-column UI, but does not map `tab=1` to a UI type. The benchmark therefore predicts the recorded `is_click` outcome, not a uniform human click or policy value. It uses prior-only item popularity, prior user/video EMA, upload-date recency, and a fixed logistic event classifier. The logistic model is a new dataset-specific classifier, not the shipped FeedRank ranker. Its features exclude supplied aggregate user/video statistics to avoid uncertain point-in-time leakage. Model weights are fit on train only and frozen for validation and final test; test outcomes update sequential history only after their timestamp batch is scored. Results do not estimate causal lift, IPS/OPE, retrieval, or performance under another feed policy.

To reproduce from a clean checkout, first install the pinned dependencies above, then download and extract the archive into the ignored `data/` directory. The CLI verifies the official MD5 before evaluation and includes the SHA-256 in the aggregate report:

```powershell
New-Item -ItemType Directory -Force data/kuairand-pure | Out-Null
curl.exe -L --fail https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz -o data/kuairand-pure/KuaiRand-Pure.tar.gz
tar.exe -xzf data/kuairand-pure/KuaiRand-Pure.tar.gz -C data/kuairand-pure
python -m ml.kuairand_evaluation --tab 1 --seed 42 --test-fraction 0.2 --validation-fraction 0.1 --bootstrap-reps 100 --output data/kuairand-pure/report.json
```

The run reviewed for this README used the official archive (47,432,272 bytes; MD5 `0820331067a3784d9691136f772b35a7`; SHA-256 `c814bf6f3624c0cfae83c57de3df26b2ed206e5c57bab4c4dcbfabbabe20cbf0`). The `log_random` file contained 1,186,059 rows, all `is_rand=1`; tab 1 contributed 1,178,025 rows. The chronological split had 824,618 train, 117,802 validation, and 235,605 test rows. Test contained 21,641 users, 7,235 videos, and 42,736 positive `is_click` labels (18.14%). All test rows had a matching `upload_dt` date. Metrics below describe only that observed-exposure tab-1 cohort; confidence intervals are 95% user-cluster percentile bootstrap intervals with 100 replicates.

| Score on final test | ROC-AUC (95% CI) | Average precision (95% CI) | Log loss | Brier |
|---|---:|---:|---:|---:|
| Prior item popularity | 0.6497 (0.6468–0.6529) | 0.2898 (0.2838–0.2951) | 0.4527 | 0.1420 |
| Prior user/video EMA | 0.6497 (0.6465–0.6528) | 0.2898 (0.2849–0.2947) | 0.4527 | 0.1420 |
| Upload-date recency | 0.4954 (0.4922–0.4988) | 0.1800 (0.1770–0.1839) | — | — |
| Logistic event classifier | 0.7504 (0.7470–0.7537) | 0.4171 (0.4079–0.4237) | 0.4132 | 0.1290 |

Validation ROC-AUC / average precision were 0.7407 / 0.4100 for the logistic classifier, 0.6415 / 0.2884 for both popularity and user/video EMA, and 0.4957 / 0.1845 for recency. These are descriptive predictive scores on incomplete logged exposure data. The prior EMA and item popularity baselines are nearly identical on this cohort; the test result does not show a benefit from FeedRank's existing learned ranker.

The slate evaluator remains separate: its nine-slate fixture checks only chronological splitting, ranking metrics, and leakage mechanics. It cannot evaluate the app's trained model because no real linked slates with point-in-time ranker snapshots are supplied. The current app's deterministic A/B assignment has no measured selection probabilities; causal and IPS claims remain disabled.

The current app's existing model metrics are not a logged-slate policy comparison. New feed responses record an exact slate and point-in-time scoring inputs, but old rows remain unlinked. The deterministic A/B assignment has no measured selection probabilities; causal and IPS estimates remain disabled.

## Impression logging contract

`GET /api/feed/{user_id}` returns a `slate_id`; each displayed feed item includes its own `impression_id`. The dashboard and Feed Simulator render a Like action that posts `user_id`, `post_id`, `hour`, `impression_id`, and a client-generated UUID `event_id`. A later client event can use the same contract for clicks or hides; `event_type` is retained and `hidden` records hides. The API rejects unknown IDs, user/item mismatches, outcomes before the impression, and impressions older than seven days. Repeating an identical request with the same `event_id` is idempotent; reusing it for different data returns HTTP 409. Clients that omit `impression_id` or `event_id` remain backward compatible, but those interactions are respectively unlinked or lack retry deduplication.

The new `feed_slates` row records retrieved candidate IDs in source order, displayed IDs in final rank order, the ranker/policy version, feature schema version, user/time context, and the ranker input values plus source/score signals available at serve time. `feed_impressions.slate_id` joins the displayed rows to the slate. `selection_propensity` is explicitly `NULL`: current variant assignment is deterministic and no item-level randomization probability is measured. Do not use these logs for causal lift or IPS claims.

At startup, the schema migration adds nullable link/event fields to old tables. It never backfills historical impressions or outcomes; old links, event types, hides, and slate IDs stay `NULL` (unknown). `feature_schema_version` must be bumped when the serving feature contract changes. The saved snapshot supports exact displayed-order reconstruction and point-in-time feature auditing; it does not preserve model binaries or guarantee bit-for-bit score recomputation after dependencies or model artifacts change.

### Local learned-ranker score evaluation

`python -m ml.logged_slate_evaluation` reads the ignored local SQLite file `backend/data/feedrank.db`. It compares the binary ranker's **recorded `score_engage`** with smoothed popularity and item recency on the same, actually displayed items. The chronological test interval is never used to tune the ranker or popularity baseline. Reported metrics are macro NDCG@K, micro Recall@K, MRR over positive slates, candidate-set coverage, item freshness, and 95% user-cluster bootstrap intervals. The score is already stored at serving time, so this evaluates recorded predictions rather than reloading or retraining an artifact.

Run after collecting a local cohort:

```powershell
$asOf = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
python -m ml.logged_slate_evaluation --db backend/data/feedrank.db --as-of $asOf --test-fraction 0.25 --ks 5,10 --seed 42 --bootstrap-reps 500 --output data/learned-binary-eval.json
```

Only new exact slates with `ranker_scoring_mode="learned_binary"`, the current feature-schema version, and a finite stored binary score qualify. The report includes ranker training-source and policy-version counts. A slate is eligible only after seven days **and** when every displayed item has an explicit `source="observed"` `Interaction.engaged` event within that window. A missing event stays unknown and excludes the whole slate; generated/seed interactions cannot create labels. The Like action does not record a complete observed-engagement outcome for every card, so observed-engagement mode still needs a separate complete log (including explicit `engaged=false` events, not inferred non-clicks). The separate preference mode can use the new per-card Prefer/Avoid controls without relabeling them as engagement. Both need enough distinct timestamps for train and test. The database, row-level export, and JSON report are ignored by Git.

These are descriptive ranking metrics conditioned on the items the current retrieval/ranking/reranking stack chose to display. The evaluator does not score unshown retrieved candidates, reproduce final MMR order, estimate a replacement policy, measure calibration, or support causal lift/IPS; propensity remains null. No complete, feature-compatible real cohort is present in the current local database. The existing tiny synthetic slate fixture checks mechanics only.

### Explicit per-card preference judgments

Feed cards also offer **Prefer** and **Avoid** controls. Each sends `user_id`, `post_id`, the card's `impression_id`, an immutable `positive`/`negative` label, and a UUID to `POST /api/preference-judgments`. The API records the answer in `preference_judgments`, with source `explicit_user_preference`; it does not create an `Interaction`, update the EMA, or update A/B statistics. Duplicate retries are idempotent, conflicting second answers return HTTP 409, and unknown, wrong-owner, stale, or legacy impressions without a slate are rejected. Each displayed card needs an explicit answer; doing nothing is unknown, not a negative label. These are user-stated preferences, not clicks, organic engagement, or ground-truth relevance labels. The checked-in request fixture is synthetic and tests only the request contract.

To export only preference-labeled slates to a row-level JSON file in the ignored local `data/` directory and evaluate the same on-disk export:

```powershell
$asOf = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
python -m ml.logged_slate_evaluation --db backend/data/feedrank.db --label-source explicit_preference --as-of $asOf --test-fraction 0.25 --ks 5,10 --seed 42 --bootstrap-reps 500 --export-data data/preference-slate-export.json --output data/preference-evaluation.json
```

To rerun later from the local export, use `--dataset data/preference-slate-export.json --as-of $asOf`. The export contains user/item IDs, score snapshots, and subjective labels; keep it private and out of Git. The resulting metrics describe alignment of the recorded engagement score ordering with those explicit judgments on the already displayed cards. They are not model training results, preference ground truth, population-wide consensus, retrieval quality, or causal lift. `ranker_training_sources` remains in the report so a synthetic-trained model is visible.

### Public logged-slate data decision

I found no public dataset that can evaluate the shipped model without changing its feature meanings or accepting additional terms. The closest slate source is [EB-NeRD's official format](https://recsys.eb.dk/dataset/) (impression IDs, timestamps, in-view candidate IDs, clicked IDs), but access requires you personally to provide details and accept its [research-only license terms](https://recsys.eb.dk/assets/pdf/general_license_terms.pdf). Its news categories, article history and labels do not provide FeedRank's seven-category taxonomy, `quality`, `virality`, chronotype, or point-in-time EMA snapshot; adapting those would be a different model. [MIND](https://msnews.github.io/) likewise requires your personal acceptance of Microsoft's research license before download. Neither dataset was downloaded or used. KuaiRand-Pure remains the separate event-level outcome-prediction benchmark described above; its event rows are not impression slates.

To get an actual FeedRank score report, first run the local app with real observed interactions, train the binary ranker with `data_source=observed`, and let the updated server log learned-binary feed exposures. Then retain `backend/data/feedrank.db` locally for at least a week and make sure each displayed card receives a linked, explicit observed engaged/not-engaged outcome. If you prefer a portable adapter input instead of the SQLite file, supply those same tables: `feed_slates` (exact candidate/display IDs, timestamps, `feature_schema_version`, `policy_version`, `feature_snapshot`, `context_snapshot` with ranker mode/training source), `feed_impressions` (one row per displayed item with rank and `score_engage`), `interactions` (each outcome linked by `impression_id`, UTC time, `source=observed`, `engaged`), and `posts` (item `created_at`). Legacy rows with missing schema/model provenance remain unknown and are excluded.

### Local feedback smoke check

1. Start the app with `python -X utf8 -m uvicorn backend.main:app --reload`.
2. Open the Dashboard or Feed Simulator, select a user, and click **Like** on a served card.
3. In browser developer tools, verify the `POST /api/interactions` JSON contains the card's `impression_id` and an `event_id` UUID. The response should be `{ "ok": true }`.
4. Inspect `backend/data/feedrank.db`: the new `interactions` row should have the same `impression_id`, `event_type='like'`, `liked=1`, and that `event_id`. Retrying the identical request returns `duplicate: true` and does not add another row. A different payload reusing that event ID, or a fresh event against an exposure older than seven days, returns HTTP 409.

This UI check is manual because the repository has no browser automation/test harness; the Python API test exercises the same request payload and handler against an in-memory database.

Run checks:

```bash
python -X utf8 tests/smoke_test.py
python -m pytest -q
python -m compileall -q backend ml tests
```

The smoke suite covers EMA personalization, neural retrieval, multi-task training, sequential experimentation, observability, feed health/MMR, explanation fallback, and the large-scale data generator. Unit tests cover chronological boundaries, event-time feature replay, source selection, legacy-schema migration, and metric helpers.

## API surface

| Endpoint | Purpose |
|---|---|
| `GET /api/users` | Selectable users |
| `GET /api/posts` | Post catalog |
| `GET /api/feed/{user_id}` | Personalized feed, trace, health, and optional replay |
| `POST /api/interactions` | Log an observed interaction and update online state |
| `POST /api/preference-judgments` | Record a separate explicit per-card positive/negative preference judgment |
| `POST /api/simulate` | Explicitly generate synthetic interactions and retrain in background |
| `POST /api/model/train?data_source=observed` | Train on observed demo interactions; default is the synthetic cohort |
| `GET /api/insights/{user_id}` | Circadian profile and engagement-by-hour view |
| `GET /api/model/status` | Active model and training metrics |
| `GET /api/models` | Versioned model registry |
| `POST /api/models/{model_id}/activate` | Switch to a registered local artifact |
| `GET /api/ab/results` | Observed A/B and sequential test state |
| `POST /api/ab/reset` | Reset observed experiment state without synthetic data |
| `GET /api/observability` | Latency and operational dashboard data |
| `GET /metrics` | Prometheus-compatible text metrics |
| `GET /api/pipeline/events` | Recent event pipeline events |
| `GET /api/counterfactual` | Clipped model-score-ratio heuristic; not IPS or causal evaluation |

## Performance benchmarking

The server records measured stage latency for each request and aggregates p50/p95/p99 over a rolling window. The project does not publish fixed latency numbers because they depend on hardware, corpus size, Python/native library versions, model state, and whether startup training has completed.

Use `/api/observability` after exercising the feed endpoint. A dedicated scale benchmark is on the roadmap; until then, treat the values as local observations, not service-level objectives.

## Architecture decisions and limitations

- SQLite and in-memory state keep the project runnable with one command and make the boundaries easy to replace.
- The event queue and feature store are process-local and not safe as a multi-worker source of truth.
- The neural retriever is an educational NumPy implementation; its current trainer updates embedding tables but does not backpropagate through all tower weights.
- Candidate IDs in the older ALS implementation still assume dense IDs; the active retriever has an explicit mapping improvement on the roadmap.
- The reranker currently measures category repetition, not embedding-space similarity.
- CORS is open and there is no authentication or rate limiting because this is a local demo; those are deployment requirements.
- LLM explanations are optional and should remain secondary to structured ranking signals.

## Audit and roadmap

Start with [ENGINEERING_AUDIT.md](ENGINEERING_AUDIT.md) for repository/runtime findings, [ML_AUDIT.md](ML_AUDIT.md) for leakage and evaluation analysis, and [ROADMAP.md](ROADMAP.md) for the next engineering slices.
