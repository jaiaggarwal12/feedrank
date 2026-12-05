# FeedRank Engineering Audit

Audit date: 2026-09-27
Repository: `D:\feedrank_v3`
Scope: backend, ML modules, frontend, persistence, CI, Docker, tests, and runtime checks.

## Executive summary

FeedRank is a real single-process recommendation prototype: SQLite/SQLAlchemy persistence, a FastAPI serving layer, a learned ranking model, neural retrieval, multi-objective reranking, event processing, experiment bookkeeping, and a browser UI are all present. The main engineering gap is not missing vocabulary; it is that several components currently overstate their guarantees or are not wired to the same contracts.

The first implementation pass therefore prioritizes correctness and observability over adding more model types.

## Baseline findings

### Architecture

- The serving path is effectively `HTTP -> neural retrieval -> optional multi-task ranker -> MMR/wellbeing rerank -> persistence/metrics`.
- `ml/ranking_service.py` contains the original XGBoost ranker and circadian EMA state.
- `ml/neural_retrieval.py` is the active retrieval path at startup; `ml/retrieval.py` is an older ALS/FAISS implementation that remains available but is not the default.
- The event pipeline and feature store are in-memory process-local state. They are useful interfaces for a prototype, but are not durable or multi-worker safe.
- The frontend is a single compiled-in React-style page served from `frontend/index.html` or `frontend/dist/index.html`; it currently exposes four navigation pages, not all capabilities listed in the README.

### Runtime and test baseline

- `python -m pytest -q` could not complete in this environment: importing pandas triggered a native `pyarrow` access violation.
- `python tests/smoke_test.py` reached the first test but failed when the Windows CP1252 console encoded emoji output.
- `python -m pip check` reports unrelated global-environment conflicts, including `streamlit`/`starlette`, `protobuf`, and several Earth2 packages. The repository requirements are not isolated from the global Python installation.
- CI runs the smoke test with a Linux locale and does not run pytest; it also starts a server without a readiness loop or cleanup trap.

## Engineering issues

### High priority

1. **Frontend/API drift.** `frontend/index.html` calls `/api/generate-interactions` and `/api/model-status`, while the backend exposes `/api/simulate` and `/api/model/status`. Online retraining is therefore broken from the UI.
2. **Training leakage.** Both ranking implementations use random train/test splits and update the circadian clock from the complete interaction log before evaluation. This leaks future user preference state into the test features.
3. **Synthetic experiment contamination.** Startup seeds SPRT observations, and the A/B singleton auto-populates synthetic control/treatment lift. The dashboard can look statistically convincing before any feed has been served. This must be explicit simulation, never default state.
4. **Retrieval ID assumptions.** Retrieval arrays are sized by `max(id)+1` and index directly by database IDs. Sparse/non-zero-based IDs waste memory and can return the wrong vector or fail in larger datasets.
5. **Request side effects.** `GET /api/feed/{user_id}` writes impressions and updates experiment state. That can be intentional for a serving simulator, but it must be explicit in the API contract and separated from replay/preview calls.

### Medium priority

6. **Candidate provenance is missing.** The response reports only a backend name; individual candidates do not identify whether they came from ANN, popularity/trending, freshness, or exploration.
7. **Pipeline trace is incomplete.** Only three aggregate latency values are returned. There is no trace id, stage counts, model artifact, cache behavior, or before/after reranking view.
8. **Explainability is heuristic.** The response calls rule-based signals an explanation and does not expose model feature attribution. They should be labelled as ranking signals/contributions, with model-based attribution added where available.
9. **Freshness is an ID proxy.** `feed_health.freshness_score` treats larger post IDs as newer instead of using `created_at`.
10. **A/B accounting is impression-level but named session-level.** Every engaged interaction increments `engaged_sessions`; no session identifier is persisted.
11. **Counterfactual diagnostic is not IPS.** `/api/counterfactual` joins outcomes by user/post/hour rather than exact impression, and weights by model-score ratios rather than logged propensities. Its output is a descriptive heuristic, not off-policy or causal evaluation.
12. **Model state is singleton-only.** There is no artifact registry, active-version pointer, feature schema, or safe model switch.

### Lower priority

13. Broad `except Exception: pass` blocks in event callbacks hide operational failures.
14. CORS allows every origin and the API has no authentication/rate limit; acceptable for a local demo, unsafe as a deployment default.
15. Startup trains several models synchronously and uses fixed row limits; cold-start latency and failure isolation are not measured.
16. The README contains hard-coded performance and quality numbers that are not generated by the current codebase.

## Recommended implementation order

1. Make evaluation time-aware and remove implicit synthetic experiment data.
2. Repair frontend/API contracts and add deterministic request tracing.
3. Add candidate provenance, real freshness, and structured ranking signal breakdowns.
4. Add a lightweight model registry and active model metadata.
5. Add replay/preview APIs and before/after diversity comparisons.
6. Add isolated test/dependency execution and a CI readiness/cleanup path.
7. Only then consider more retrieval sources or larger model architectures.
