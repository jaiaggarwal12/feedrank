# FeedRank ML Audit

Audit date: 2026-09-27

## Current methodology

The project contains three distinct learned components:

1. A binary XGBoost ranker in `ml/ranking_service.py` using content, circadian, temporal, and category/time interaction features.
2. A four-head XGBoost multi-task ranker in `ml/multitask_ranker.py` for like/share/watch/comment.
3. A NumPy two-tower retrieval model in `ml/neural_retrieval.py` trained with in-batch negatives and indexed with FAISS when available.

The feed endpoint currently prefers the neural retriever and multi-task ranker, then applies a greedy category penalty plus a wellbeing bonus.

## Validity findings

### Leakage and split design

- Ranking and multi-task training use random splits. Interactions from the same user and later time periods can be present in both partitions.
- The circadian EMA is warmed using all rows before splitting, so test features contain information from future events.
- Neural retrieval evaluates positives sampled from the same interaction frame used for training; its Recall@K is therefore an in-sample diagnostic, not a held-out estimate.
- The synthetic seed generator samples interactions from a formula that includes the same circadian matrix used by the ranker. This is useful for a controlled demo, but metrics must be described as synthetic-data metrics.

### Labels and objectives

- `engaged` is a synthetic binary label and is not equivalent to click, watch completion, or session value.
- Multi-task watch time is normalized by the global maximum, making the regression target sensitive to outliers.
- The online score blends model output and EMA affinity with a fixed 70/30 rule; the rule is not learned or calibrated.
- The MMR implementation is category repetition control, not embedding MMR. It should be named as a category-diversity reranker unless item embeddings are used for similarity.

### Evaluation gaps

The current training metrics primarily report AUC/MAE. The platform needs time-split metrics for:

- ROC-AUC and PR-AUC for binary heads;
- calibration/Brier score for probabilities;
- NDCG@K, MAP@K, and Recall@K grouped by user for ranking;
- retrieval Recall@K on a future holdout;
- category/creator diversity, novelty, coverage, and stage latency.

Metrics should include sample counts, split boundaries, seed, feature version, and model artifact version.

### Reproducibility

Some training paths use seed 42, but startup SPRT seeding uses an unseeded NumPy RNG and experiment data is persisted automatically. Reproducible experiments need an explicit seed, immutable input snapshot, deterministic assignment salt, and a resettable artifact directory.

## ML implementation decisions for this pass

- Use chronological splits based on interaction timestamps, with a documented fallback to row order when timestamps are unavailable.
- Warm online features only from the training interval; test features are scored against the feature state available at the split boundary.
- Report honest baseline and ranking metrics instead of hard-coded headline values.
- Keep rule-based ranking signals separate from causal claims and expose their numeric contributions.
- Keep synthetic simulation available, but make it an explicit action and label it in API responses.

## Limitations that remain

- The local dataset is synthetic and cannot establish production lift.
- No unbiased randomized logging propensity is currently persisted for every impression.
- The neural two-tower implementation updates embedding tables but does not backpropagate through its tower weights, so it is a lightweight educational retriever rather than a complete production trainer.
- Calibration and creator-level fairness analysis still need a dedicated dataset and policy definition.
