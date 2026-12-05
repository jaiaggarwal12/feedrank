"""
ml/multitask_ranker.py  —  Upgrade 5
=======================================
Multi-Task Ranking: Predict All Engagement Signals Simultaneously

Current system: binary engaged/not-engaged (too simple)
This module:    4 tasks trained jointly
  Task 1: P(like)           — binary classification (XGBoost)
  Task 2: P(share)          — binary classification (XGBoost)
  Task 3: E[watch_time]     — regression (XGBoost)
  Task 4: P(comment)        — binary classification (XGBoost)

Final ranking score combines all 4 predictions:
  score = w_like·P(like) + w_share·P(share) + w_watch·norm(watch_time) + w_comment·P(comment)

This mirrors YouTube's multi-task ranking (Zhao et al., 2019) and
Meta's MMOE (Ma et al., 2018 — Mixture of Experts).

Bonus: Counterfactual evaluation (Upgrade 6)
  Score-ratio-weighted observed-outcome diagnostic; not valid IPS or causal evaluation.
"""
import os, sys, copy, numpy as np, pandas as pd
from typing import Dict, List
import warnings; warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CATEGORIES = ["romantic","memes","fitness","tech","news","travel","study"]
CAT2IDX    = {c:i for i,c in enumerate(CATEGORIES)}

TASK_WEIGHTS = {
    "like":    0.35,
    "share":   0.30,
    "watch":   0.25,
    "comment": 0.10,
}

BASE_FEATURES = [
    "quality","virality",
    "hour_sin","hour_cos","dow_sin","dow_cos",
    "ema_affinity","circ_pop","is_peak",
    "is_night_owl","is_early_bird","is_normal",
]

def _cat_features(df):
    for c in CATEGORIES:
        df[f"cat_{c}"] = (df.category == c).astype(int)
    return df

ALL_FEATURES = BASE_FEATURES + [f"cat_{c}" for c in CATEGORIES] + \
               [f"{c[:4]}_{b}" for c in CATEGORIES
                for b in ["late","morn","noon","aftn","even","nigh"]]


class MultiTaskRanker:
    """
    4 XGBoost models trained jointly (shared features, separate heads).
    This is the "shared-bottom" multi-task architecture.
    """

    def __init__(self, circ_matrix, clock):
        self.circ = circ_matrix
        self.clock = clock
        self.models = {}   # task_name → XGBoost model
        self.scalers= {}   # for watch_time normalisation
        self.trained= False
        self.metrics= {}

    def _build_X(self, rows: List[Dict], clock=None) -> pd.DataFrame:
        clock = clock or self.clock
        records = []
        for r in rows:
            uid=r["user_id"]; hour=r["hour"]%24; cat=r["category"]
            ct=r.get("chronotype","normal")
            ema =clock.affinity(uid, hour, cat)
            cpop=float(self.circ[hour, CAT2IDX[cat]])
            bucket=("late" if hour in [22,23,0,1,2] else
                    "morn" if hour in [5,6,7,8] else
                    "noon" if hour in [12,13,14] else
                    "aftn" if hour in [15,16,17] else
                    "even" if hour in [18,19,20,21] else "nigh")
            feat={"quality":r["quality"],"virality":r["virality"],
                  "hour_sin":np.sin(2*np.pi*hour/24),"hour_cos":np.cos(2*np.pi*hour/24),
                  "dow_sin":np.sin(2*np.pi*r.get("dow",0)/7),"dow_cos":np.cos(2*np.pi*r.get("dow",0)/7),
                  "ema_affinity":ema,"circ_pop":cpop,
                  "is_night_owl":int(ct=="night_owl"),"is_early_bird":int(ct=="early_bird"),
                  "is_normal":int(ct=="normal"),
                  "is_peak":int(hour in [22,23,0,1,2] and ct=="night_owl" or
                                hour in [6,7,8,9] and ct=="early_bird" or
                                hour in [12,13,20,21] and ct=="normal"),
                  "category":cat}
            for c in CATEGORIES: feat[f"cat_{c}"]=int(cat==c)
            for bname in ["late","morn","noon","aftn","even","nigh"]:
                for c in CATEGORIES: feat[f"{c[:4]}_{bname}"]=int(cat==c and bucket==bname)
            records.append(feat)
        df=pd.DataFrame(records)
        avail=[f for f in ALL_FEATURES if f in df.columns]
        return df[avail]

    def train(self, db_session, n_rows: int = 200_000, data_source="synthetic"):
        """Train 4 XGBoost models on the interaction log."""
        import xgboost as xgb
        from sklearn.metrics import mean_absolute_error
        from evaluation import (binary_metrics, chronological_train_validation_test_split,
                                interaction_sources, replay_event_features, source_counts)
        from db.database import Interaction, Post, User

        print("  Loading training data for multi-task ranker …")
        rows = (db_session.query(Interaction, Post, User)
                .join(Post, Interaction.post_id == Post.id)
                .join(User, Interaction.user_id == User.id)
                .filter(Interaction.source.in_(interaction_sources(data_source)))
                .order_by(Interaction.created_at.asc(), Interaction.id.asc())
                .limit(n_rows).all())

        if len(rows) < 50:
            print("  ⚠ Not enough data for multi-task training")
            return

        train_rows, validation_rows, test_rows, split_info = chronological_train_validation_test_split(
            rows, timestamp_getter=lambda row: row[0].created_at)
        if not train_rows or not validation_rows or not test_rows:
            self.metrics={"data_source":data_source,"source_counts":source_counts(rows),
                          "split":split_info}
            print("  ⚠ Need at least three distinct event times for chronological evaluation")
            return

        def make_features(source):
            return [{"user_id":user.id,"category":post.category,
                      "quality":post.quality,"virality":post.virality,
                      "hour":inter.hour,"dow":inter.dow,"chronotype":user.chronotype}
                     for inter, post, user in source]

        def build_features(batch, clock):
            return self._build_X(make_features(batch), clock=clock).to_dict("records")

        def update_clock(row, clock):
            inter, post, user = row
            clock.update(user.id, inter.hour, post.category, inter.engaged)

        # Keep the online artifact state at the train+validation cutoff. Test
        # features replay prior test outcomes on a copy of this state.
        self.clock = copy.deepcopy(self.clock)
        self.clock._clocks = {}
        train_rows, train_features = replay_event_features(
            train_rows, self.clock, build_features, update_clock,
            timestamp_getter=lambda row: row[0].created_at)
        validation_rows, validation_features = replay_event_features(
            validation_rows, self.clock, build_features, update_clock,
            timestamp_getter=lambda row: row[0].created_at)
        test_clock = copy.deepcopy(self.clock)
        test_rows, test_features = replay_event_features(
            test_rows, test_clock, build_features, update_clock,
            timestamp_getter=lambda row: row[0].created_at)

        labels = {
            "like":    (np.array([int(i.liked) for i,_,_ in train_rows]),
                        np.array([int(i.liked) for i,_,_ in validation_rows]),
                        np.array([int(i.liked) for i,_,_ in test_rows])),
            "share":   (np.array([int(i.shared) for i,_,_ in train_rows]),
                        np.array([int(i.shared) for i,_,_ in validation_rows]),
                        np.array([int(i.shared) for i,_,_ in test_rows])),
            "comment": (np.array([int(i.commented) for i,_,_ in train_rows]),
                        np.array([int(i.commented) for i,_,_ in validation_rows]),
                        np.array([int(i.commented) for i,_,_ in test_rows])),
            "watch":   (np.array([float(i.watch_time) for i,_,_ in train_rows]),
                        np.array([float(i.watch_time) for i,_,_ in validation_rows]),
                        np.array([float(i.watch_time) for i,_,_ in test_rows])),
        }

        X_tr = pd.DataFrame(train_features)
        X_val = pd.DataFrame(validation_features)
        X_te = pd.DataFrame(test_features)
        X_tr_val = pd.concat([X_tr, X_val], ignore_index=True)
        xp = dict(max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  use_label_encoder=False, verbosity=0, random_state=42, n_jobs=-1)

        self.models = {}
        self.metrics = {"tasks": {}, "data_source":data_source,
                        "source_counts":source_counts(rows)}
        selected_rounds = {}
        for task, (y_tr, y_val, y_te) in labels.items():
            if task == "watch":
                train_max = float(y_tr.max()) or 1.0
                y_tr_n = y_tr / train_max
                y_val_n = y_val / train_max
                tuner = xgb.XGBRegressor(n_estimators=300, early_stopping_rounds=20,
                                         **xp, eval_metric="mae")
                tuner.fit(X_tr, y_tr_n, eval_set=[(X_val, y_val_n)], verbose=False)
                rounds = int(getattr(tuner, "best_iteration", 299)) + 1
                final_max = float(np.concatenate([y_tr, y_val]).max()) or 1.0
                y_tr_val_n = np.concatenate([y_tr, y_val]) / final_max
                y_te_n = y_te / final_max
                m = xgb.XGBRegressor(n_estimators=rounds, **xp, eval_metric="mae")
                m.fit(X_tr_val, y_tr_val_n, verbose=False)
                p = m.predict(X_te)
                m.set_params(n_jobs=1)
                mae = mean_absolute_error(y_te_n, p)
                self.metrics["tasks"][task] = {"mae": round(float(mae),4)}
                print(f"    {task:8s}  MAE={mae:.4f}")
                self.scalers["watch_max"] = final_max
            else:
                if len(np.unique(y_tr)) < 2:
                    self.metrics["tasks"][task] = {"status":"training interval has one class"}
                    continue
                tuner = xgb.XGBClassifier(n_estimators=300, early_stopping_rounds=20,
                                          **xp, eval_metric="logloss")
                tuner.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
                rounds = int(getattr(tuner, "best_iteration", 299)) + 1
                m = xgb.XGBClassifier(n_estimators=rounds, **xp, eval_metric="logloss")
                m.fit(X_tr_val, np.concatenate([y_tr, y_val]), verbose=False)
                p = m.predict_proba(X_te)[:,1]
                m.set_params(n_jobs=1)
                binary = binary_metrics(y_te, p)
                self.metrics["tasks"][task] = {
                    "auc": round(binary["auc"],4),
                    "pr_auc": round(binary["pr_auc"],4),
                    "brier": round(binary["brier"],4),
                }
                print(f"    {task:8s}  AUC={binary['auc']:.4f} PR-AUC={binary['pr_auc']:.4f}")
            self.models[task] = m
            selected_rounds[task] = rounds

        self.trained = True
        self.metrics["n_train"] = len(X_tr_val)
        self.metrics["n_validation"] = len(X_val)
        self.metrics["n_test"] = len(X_te)
        self.metrics["selected_rounds"] = selected_rounds
        self.metrics["split"] = split_info
        self.metrics["weights"] = TASK_WEIGHTS
        print(f"  ✅ Multi-task ranker trained on {len(X_tr):,} rows")

    def score(self, feat_rows: List[Dict]) -> np.ndarray:
        """
        Score posts with multi-task model.
        Returns combined score array.
        """
        scores, _ = self.score_with_breakdown(feat_rows)
        return scores

    def score_with_breakdown(self, feat_rows: List[Dict]):
        """Predict all task heads once and return scores plus contributions."""
        if not self.trained or not feat_rows:
            return np.zeros(len(feat_rows)), [{} for _ in feat_rows]
        X = self._build_X(feat_rows)
        scores = np.zeros(len(feat_rows))
        breakdown = [{} for _ in feat_rows]
        for task, w in TASK_WEIGHTS.items():
            m = self.models.get(task)
            if m is None: continue
            if task == "watch":
                p = np.clip(m.predict(X) / max(self.scalers.get("watch_max",30)/30, 1), 0, 1)
            else:
                p = m.predict_proba(X)[:,1]
            scores += w * p
            for index, value in enumerate(p):
                breakdown[index][task] = {"p":round(float(value),4),
                                          "weight":w,
                                          "contribution":round(float(value*w),4)}
        return scores, breakdown

    def score_breakdown(self, feat_row: Dict) -> Dict:
        """Per-task score breakdown for explainability."""
        return self.score_with_breakdown([feat_row])[1][0] if self.trained else {}


# ─────────────────────────────────────────────────────────────────────────────
# Upgrade 6: Score-ratio diagnostic (not IPS)
# ─────────────────────────────────────────────────────────────────────────────

class CounterfactualEvaluator:
    """
    Descriptive heuristic that reweights observed outcomes by a ratio of model
    scores. Those scores are not logging propensities, and the outcomes are not
    linked to exact impression slates, so this is not IPS or off-policy evaluation.
    """

    def estimate(self, feed_impressions: List[Dict],
                 new_policy_scores: Dict[int, float],  # post_id → score
                 logging_policy_scores: Dict[int, float]) -> Dict:
        """
        Compute a clipped score-ratio diagnostic, not an expected-policy reward.
        
        feed_impressions: list of {post_id, engaged, score (logging policy score)}
        new_policy_scores: dict of post_id → score under new policy
        logging_policy_scores: dict of post_id → score under logging policy
        """
        if not feed_impressions:
            return {
                "method": "clipped_model_score_ratio_heuristic",
                "valid_ips": False,
                "score_ratio_weighted_engagement": 0.0,
                "observed_engagement_rate": 0.0,
                "relative_score_weighted_difference_pct": 0.0,
                "n_observations": 0,
                "n_clipped": 0,
                "clip_rate": 0.0,
                "claim_limit": "Model scores are not logging propensities and outcomes are not linked to exact slates; this is not IPS, off-policy evaluation, or causal lift.",
            }

        total_weighted = 0.0
        total_observed = 0.0
        n_clipped = 0
        MAX_WEIGHT = 10.0  # clip extreme model-score ratios

        for imp in feed_impressions:
            pid     = imp["post_id"]
            engaged = float(imp.get("engaged", 0))
            log_score = max(logging_policy_scores.get(pid, 0.1), 0.01)
            new_score = new_policy_scores.get(pid, log_score)

            weight = min(new_score / log_score, MAX_WEIGHT)
            if weight == MAX_WEIGHT: n_clipped += 1

            total_weighted += engaged * weight
            total_observed += engaged

        n = len(feed_impressions)
        weighted_rate = total_weighted / n
        observed_rate = total_observed / n
        return {
            "method": "clipped_model_score_ratio_heuristic",
            "valid_ips": False,
            "score_ratio_weighted_engagement": round(weighted_rate, 4),
            "observed_engagement_rate": round(observed_rate, 4),
            "relative_score_weighted_difference_pct": round((weighted_rate - observed_rate) / max(observed_rate, 1e-6) * 100, 2),
            "n_observations": n,
            "n_clipped":       n_clipped,
            "clip_rate":       round(n_clipped / max(n, 1), 3),
            "claim_limit": "Model scores are not logging propensities and outcomes are not linked to exact slates; this is not IPS, off-policy evaluation, or causal lift.",
        }
