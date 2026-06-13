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
  Estimate what engagement would have been under a different ranking policy.
  Uses Inverse Propensity Scoring (IPS): weight each observation by 1/P(item was shown).
"""
import os, sys, numpy as np, pandas as pd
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

    def _build_X(self, rows: List[Dict]) -> pd.DataFrame:
        records = []
        for r in rows:
            uid=r["user_id"]; hour=r["hour"]%24; cat=r["category"]
            ct=r.get("chronotype","normal")
            ema =self.clock.affinity(uid, hour, cat)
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

    def train(self, db_session, n_rows: int = 200_000):
        """Train 4 XGBoost models on the interaction log."""
        import xgboost as xgb
        from sklearn.metrics import roc_auc_score, mean_absolute_error
        from sklearn.model_selection import train_test_split
        from db.database import Interaction, Post, User

        print("  Loading training data for multi-task ranker …")
        rows = (db_session.query(Interaction, Post, User)
                .join(Post, Interaction.post_id == Post.id)
                .join(User, Interaction.user_id == User.id)
                .limit(n_rows).all())

        if len(rows) < 50:
            print("  ⚠ Not enough data for multi-task training")
            return

        # Warm clock
        for inter, post, user in rows:
            self.clock.update(user.id, inter.hour, post.category, inter.engaged)

        feat_rows = [{"user_id":user.id,"category":post.category,
                      "quality":post.quality,"virality":post.virality,
                      "hour":inter.hour,"dow":inter.dow,"chronotype":user.chronotype}
                     for inter, post, user in rows]

        labels = {
            "like":    np.array([int(i.liked)    for i,_,_ in rows]),
            "share":   np.array([int(i.shared)   for i,_,_ in rows]),
            "comment": np.array([int(i.commented)for i,_,_ in rows]),
            "watch":   np.array([float(i.watch_time) for i,_,_ in rows]),
        }

        X = self._build_X(feat_rows)
        X_tr, X_te, idx_tr, idx_te = train_test_split(X, np.arange(len(rows)), test_size=0.2, random_state=42)

        xp = dict(n_estimators=300, max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  use_label_encoder=False, early_stopping_rounds=20,
                  verbosity=0, random_state=42, n_jobs=-1)

        self.metrics = {"tasks": {}}
        for task, y in labels.items():
            y_tr, y_te = y[idx_tr], y[idx_te]
            if task == "watch":
                # Regression
                self.scalers["watch_max"] = float(y.max()) or 1.0
                y_tr_n = y_tr / self.scalers["watch_max"]
                y_te_n = y_te / self.scalers["watch_max"]
                m = xgb.XGBRegressor(**{**xp,"eval_metric":"mae"})
                m.fit(X_tr, y_tr_n, eval_set=[(X_te, y_te_n)], verbose=False)
                p = m.predict(X_te)
                mae = mean_absolute_error(y_te_n, p)
                self.metrics["tasks"][task] = {"mae": round(float(mae),4)}
                print(f"    {task:8s}  MAE={mae:.4f}")
            else:
                m = xgb.XGBClassifier(**{**xp,"eval_metric":"logloss"})
                m.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
                p = m.predict_proba(X_te)[:,1]
                auc = roc_auc_score(y_te, p) if y_te.mean()>0 and y_te.mean()<1 else 0.5
                self.metrics["tasks"][task] = {"auc": round(float(auc),4)}
                print(f"    {task:8s}  AUC={auc:.4f}")
            self.models[task] = m

        self.trained = True
        self.metrics["n_train"] = len(X_tr)
        self.metrics["weights"] = TASK_WEIGHTS
        print(f"  ✅ Multi-task ranker trained on {len(X_tr):,} rows")

    def score(self, feat_rows: List[Dict]) -> np.ndarray:
        """
        Score posts with multi-task model.
        Returns combined score array.
        """
        if not self.trained or not feat_rows:
            return np.zeros(len(feat_rows))
        X = self._build_X(feat_rows)
        scores = np.zeros(len(feat_rows))
        for task, w in TASK_WEIGHTS.items():
            m = self.models.get(task)
            if m is None: continue
            if task == "watch":
                p = np.clip(m.predict(X) / max(self.scalers.get("watch_max",30)/30, 1), 0, 1)
            else:
                p = m.predict_proba(X)[:,1]
            scores += w * p
        return scores

    def score_breakdown(self, feat_row: Dict) -> Dict:
        """Per-task score breakdown for explainability."""
        if not self.trained: return {}
        X = self._build_X([feat_row])
        out = {}
        for task, w in TASK_WEIGHTS.items():
            m = self.models.get(task)
            if m is None: continue
            if task == "watch":
                p = float(np.clip(m.predict(X)[0] / max(self.scalers.get("watch_max",30)/30,1), 0, 1))
            else:
                p = float(m.predict_proba(X)[0,1])
            out[task] = {"p": round(p,4), "weight": w, "contribution": round(p*w,4)}
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Upgrade 6: Counterfactual Evaluation (IPS)
# ─────────────────────────────────────────────────────────────────────────────

class CounterfactualEvaluator:
    """
    Inverse Propensity Scoring (IPS) for off-policy evaluation.
    
    Problem: We only observe engagement on posts that were actually shown.
    But we want to know: "What would engagement have been if we had used
    model B instead of model A?"
    
    IPS solution:
      For each observation (user, item, engaged):
        IPS_weight = 1 / P(item was shown under logging policy)
        IPS_reward  = engaged * IPS_weight
      
      Expected engagement under new policy = sum(IPS_reward * new_policy_score)
    
    This is the standard approach used at Netflix, Spotify, and Airbnb
    for off-policy evaluation without running a full A/B test.
    """

    def estimate(self, feed_impressions: List[Dict],
                 new_policy_scores: Dict[int, float],  # post_id → score
                 logging_policy_scores: Dict[int, float]) -> Dict:
        """
        Estimate expected engagement under new policy using IPS.
        
        feed_impressions: list of {post_id, engaged, score (logging policy score)}
        new_policy_scores: dict of post_id → score under new policy
        logging_policy_scores: dict of post_id → score under logging policy
        """
        if not feed_impressions:
            return {"ips_estimate": 0.0, "naive_estimate": 0.0, "n": 0}

        total_ips = 0.0
        total_naive = 0.0
        n_clipped = 0
        MAX_WEIGHT = 10.0  # clip extreme propensities

        for imp in feed_impressions:
            pid     = imp["post_id"]
            engaged = float(imp.get("engaged", 0))
            log_p   = max(logging_policy_scores.get(pid, 0.1), 0.01)
            new_p   = new_policy_scores.get(pid, log_p)

            # IPS weight = new_policy_prob / logging_policy_prob
            weight  = min(new_p / log_p, MAX_WEIGHT)
            if weight == MAX_WEIGHT: n_clipped += 1

            total_ips   += engaged * weight
            total_naive += engaged

        n = len(feed_impressions)
        return {
            "ips_estimate":    round(total_ips / n, 4),
            "naive_estimate":  round(total_naive / n, 4),
            "relative_lift":   round((total_ips - total_naive) / max(total_naive, 1e-6) * 100, 2),
            "n_impressions":   n,
            "n_clipped":       n_clipped,
            "clip_rate":       round(n_clipped / max(n, 1), 3),
        }
