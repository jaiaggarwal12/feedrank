# FeedRank Roadmap

This roadmap is ordered by evidence and system integrity, not by the number of model names in the architecture diagram.

## Now: make the demo truthful and inspectable

- [x] Complete repository and runtime audit.
- [x] Replace random evaluation splits with chronological splits.
- [x] Remove automatic synthetic A/B/SPRT seeding.
- [x] Repair frontend/API contract mismatches.
- [x] Add structured pipeline trace and candidate provenance.
- [x] Add real timestamp-based freshness and honest metric metadata.
- [x] Add a lightweight model registry with an active artifact pointer.

## Next: make ranking changes measurable

- [x] Add a replay endpoint showing retrieved, base-ranked, and diversity-reranked candidates.
- [x] Add NDCG@K, MAP@K, Recall@K, PR-AUC, and calibration metrics to binary ranker evaluation outputs.
- [ ] Persist impression propensity and observed outcomes for valid counterfactual evaluation.
- [ ] Add creator diversity, novelty, coverage, and category-distribution drift.
- [ ] Add model/feature schema validation at load time.

## Later: scale the boundaries

- [ ] Replace dense-ID assumptions with explicit ID-to-row mappings in retrieval.
- [ ] Add multiple candidate sources (ANN, trending, freshness, exploration) behind a stable interface.
- [ ] Move online features and event processing to durable Redis/Kafka-compatible adapters.
- [ ] Add a dedicated benchmark command for P50/P95/P99 retrieval, ranking, reranking, and end-to-end latency at documented dataset sizes.
- [ ] Add isolated dependency locking and a CI service-readiness check with cleanup.

## Deliberately out of scope for the local prototype

- Microservices without an operational need.
- Claims about production traffic, real users, or causal lift.
- LLM-generated ranking explanations presented as causal reasons.
