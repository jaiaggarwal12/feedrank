"""
ml/ranking_service.py  —  v2 (all upgrades wired in)
========================================================
Orchestrates the full ranking pipeline:
  Retrieval (FAISS two-tower)
    → XGBoost Ranker (temporal features + EMA)
      → Multi-Objective Reranker (diversity + wellbeing)
        → Feed Health Metrics
          → A/B Test Logging
"""
import os, sys, json, pickle, threading, copy
import numpy as np
import pandas as pd
from datetime import datetime

CATEGORIES = ["romantic","memes","fitness","tech","news","travel","study"]
CAT2IDX    = {c:i for i,c in enumerate(CATEGORIES)}

CIRC = np.array([
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],[0.38,0.22,0.04,0.06,0.05,0.13,0.12],
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],[0.25,0.18,0.08,0.12,0.10,0.15,0.12],
    [0.12,0.14,0.18,0.16,0.16,0.14,0.10],[0.05,0.08,0.34,0.14,0.22,0.10,0.07],
    [0.05,0.08,0.34,0.14,0.22,0.10,0.07],[0.05,0.08,0.34,0.14,0.22,0.10,0.07],
    [0.05,0.08,0.34,0.14,0.22,0.10,0.07],[0.04,0.09,0.09,0.27,0.26,0.10,0.15],
    [0.04,0.09,0.09,0.27,0.26,0.10,0.15],[0.04,0.09,0.09,0.27,0.26,0.10,0.15],
    [0.09,0.35,0.09,0.14,0.09,0.14,0.10],[0.09,0.35,0.09,0.14,0.09,0.14,0.10],
    [0.09,0.35,0.09,0.14,0.09,0.14,0.10],[0.09,0.31,0.05,0.13,0.06,0.26,0.10],
    [0.09,0.31,0.05,0.13,0.06,0.26,0.10],[0.09,0.31,0.05,0.13,0.06,0.26,0.10],
    [0.09,0.14,0.09,0.22,0.10,0.26,0.10],[0.09,0.14,0.09,0.22,0.10,0.26,0.10],
    [0.09,0.14,0.09,0.22,0.10,0.26,0.10],[0.09,0.14,0.09,0.22,0.10,0.26,0.10],
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],[0.38,0.22,0.04,0.06,0.05,0.13,0.12],
])
CIRC = CIRC / CIRC.sum(axis=1, keepdims=True)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "ranking_model.pkl")
MODEL_DIR = os.path.join(os.path.dirname(MODEL_PATH), "models")


class EMACircadianClock:
    def __init__(self, alpha=0.08):
        self.alpha = alpha; self._clocks = {}
    def _get(self, uid):
        if uid not in self._clocks: self._clocks[uid] = CIRC.copy()
        return self._clocks[uid]
    def update(self, uid, hour, category, engaged):
        if not engaged: return
        mat = self._get(uid); ci = CAT2IDX[category]
        sig = np.zeros(len(CATEGORIES)); sig[ci] = 1.0
        mat[hour] = (1-self.alpha)*mat[hour] + self.alpha*sig
        s = mat[hour].sum()
        if s > 0: mat[hour] /= s
    def affinity(self, uid, hour, category):
        return float(self._get(uid)[hour, CAT2IDX[category]])
    def top_categories(self, uid, hour, n=3):
        mat = self._get(uid); row = mat[hour]
        top = np.argsort(row)[::-1][:n]
        return [(CATEGORIES[i], round(float(row[i]),3)) for i in top]
    def get_matrix(self, uid):
        return self._get(uid).tolist()


class RankingService:
    def __init__(self):
        self.model   = None
        self.clock   = EMACircadianClock()
        self.lock    = threading.Lock()
        self.status  = "untrained"
        self.metrics = {}
        self.model_version = "legacy"
        self._try_load()

    def _try_load(self):
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH,"rb") as f: saved = pickle.load(f)
            self.model   = saved["model"]
            self.clock   = saved["clock"]
            self.metrics = saved.get("metrics",{})
            self.metrics.setdefault("data_source", "legacy_unknown")
            self.model_version = saved.get("model_version", self.metrics.get("model_id", "legacy"))
            self.status  = "ready"
            print("✅ Loaded ranking model.")

    def _save(self):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        self.model_version = "feedrank-xgb-" + datetime.utcnow().strftime("%Y%m%d%H%M%S")
        self.metrics["model_id"] = self.model_version
        payload = {"model":self.model,"clock":self.clock,"metrics":self.metrics,
                   "model_version":self.model_version}
        with open(MODEL_PATH,"wb") as f:
            pickle.dump(payload, f)
        os.makedirs(MODEL_DIR, exist_ok=True)
        versioned_path = os.path.join(MODEL_DIR, self.model_version + ".pkl")
        with open(versioned_path,"wb") as f:
            pickle.dump(payload, f)
        try:
            from model_registry import get_model_registry
            get_model_registry().register(
                self.model_version,
                {"model_type":"xgboost_binary_ranker", "metrics":self.metrics},
                versioned_path,
            )
        except (OSError, ValueError, KeyError) as exc:
            print(f"⚠ Model registry update failed: {exc}")

    def load_artifact(self, artifact_path):
        """Activate a previously registered artifact in this process."""
        with open(artifact_path, "rb") as f:
            saved = pickle.load(f)
        with self.lock:
            self.model = saved["model"]
            self.clock = saved["clock"]
            self.metrics = saved.get("metrics", {})
            self.model_version = saved.get("model_version", "unknown")
            self.status = "ready"

    def _feats(self, rows, clock=None):
        clock = clock or self.clock
        records = []
        for r in rows:
            uid=r["user_id"]; hour=r["hour"]%24; cat=r["category"]; ct=r.get("chronotype","normal")
            ema=clock.affinity(uid,hour,cat)
            cpop=float(CIRC[hour,CAT2IDX[cat]])
            bucket=("late" if hour in [22,23,0,1,2] else "morn" if hour in [5,6,7,8]
                    else "noon" if hour in [12,13,14] else "aftn" if hour in [15,16,17]
                    else "even" if hour in [18,19,20,21] else "nigh")
            feat={"quality":r["quality"],"virality":r["virality"],
                  "hour_sin":np.sin(2*np.pi*hour/24),"hour_cos":np.cos(2*np.pi*hour/24),
                  "dow_sin":np.sin(2*np.pi*r.get("dow",0)/7),"dow_cos":np.cos(2*np.pi*r.get("dow",0)/7),
                  "ema_affinity":ema,"circ_pop":cpop,
                  "is_night_owl":int(ct=="night_owl"),"is_early_bird":int(ct=="early_bird"),
                  "is_normal":int(ct=="normal"),
                  "is_peak":int(hour in [22,23,0,1,2] and ct=="night_owl" or
                                hour in [6,7,8,9] and ct=="early_bird" or
                                hour in [12,13,20,21] and ct=="normal")}
            for c in CATEGORIES: feat[f"cat_{c}"]=int(cat==c)
            for bname in ["late","morn","noon","aftn","even","nigh"]:
                for c in CATEGORIES: feat[f"{c[:4]}_{bname}"]=int(cat==c and bucket==bname)
            records.append(feat)
        return pd.DataFrame(records)

    def train(self, db_session, data_source="synthetic"):
        try:
            import xgboost as xgb
        except ImportError:
            self.status="error"; return
        self.status="training"
        print("Training ranking model …")
        from db.database import Interaction, Post, User
        from evaluation import (binary_metrics, chronological_train_validation_test_split,
                                grouped_ranking_metrics, interaction_sources, replay_event_features,
                                source_counts)
        sources = interaction_sources(data_source)
        rows=(db_session.query(Interaction,Post,User)
              .join(Post,Interaction.post_id==Post.id)
              .join(User,Interaction.user_id==User.id)
              .filter(Interaction.source.in_(sources))
              .order_by(Interaction.created_at.asc(), Interaction.id.asc()).all())
        if len(rows)<100: self.status="error: not enough data"; return
        train_rows, validation_rows, test_rows, split_info = chronological_train_validation_test_split(
            rows, timestamp_getter=lambda row: row[0].created_at)
        if not train_rows or not validation_rows or not test_rows:
            self.status="error: need at least three distinct event times"; return

        def feature_rows(source):
            return [{"user_id":user.id,"category":post.category,"quality":post.quality,
                    "virality":post.virality,"hour":inter.hour,"dow":inter.dow,
                    "chronotype":user.chronotype} for inter,post,user in source]

        def build_features(batch, clock):
            return self._feats(feature_rows(batch), clock=clock).to_dict("records")

        def update_clock(row, clock):
            inter, post, user = row
            clock.update(user.id, inter.hour, post.category, inter.engaged)

        self.clock = EMACircadianClock()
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

        y_tr=np.array([int(inter.engaged) for inter,_,_ in train_rows])
        y_val=np.array([int(inter.engaged) for inter,_,_ in validation_rows])
        y_te=np.array([int(inter.engaged) for inter,_,_ in test_rows])
        if len(np.unique(y_tr)) < 2:
            self.status="error: training interval has one class"; return
        X_tr=pd.DataFrame(train_features); X_val=pd.DataFrame(validation_features)
        X_tr_val=pd.concat([X_tr, X_val], ignore_index=True)
        y_tr_val=np.concatenate([y_tr, y_val])
        params=dict(max_depth=7,learning_rate=0.04,subsample=0.8,colsample_bytree=0.8,
                    use_label_encoder=False,eval_metric="logloss",verbosity=0,
                    random_state=42,n_jobs=-1)
        tuner=xgb.XGBClassifier(n_estimators=400,early_stopping_rounds=20,**params)
        tuner.fit(X_tr,y_tr,eval_set=[(pd.DataFrame(validation_features),y_val)],verbose=False)
        best_rounds=int(getattr(tuner,"best_iteration",399))+1
        model=xgb.XGBClassifier(n_estimators=best_rounds,**params)
        model.fit(X_tr_val,y_tr_val,verbose=False)
        X_te=pd.DataFrame(test_features)
        p_te=model.predict_proba(X_te)[:,1]
        metrics = binary_metrics(y_te, p_te)
        rank_metrics = grouped_ranking_metrics(
            y_te, p_te, [user.id for _, _, user in test_rows], k=10)
        with self.lock:
            self.model=model
            self.metrics={"auc":round(metrics["auc"],4),"pr_auc":round(metrics["pr_auc"],4),
                "brier":round(metrics["brier"],4),"auc_base":0.5,
                "n_train":len(X_tr_val),"n_validation":len(X_val),"n_test":len(X_te),
                "data_source":data_source,"source_counts":source_counts(rows),
                "selected_rounds":best_rounds,
                "split":split_info, **{k:round(v,4) for k,v in rank_metrics.items()},
                "trained_at":datetime.utcnow().isoformat(),
                "feature_importance":[{"feature":f,"importance":round(float(i),4)}
                    for f,i in sorted(zip(X_tr.columns,model.feature_importances_),key=lambda x:-x[1])[:12]]}
            self.status="ready"; self._save()
        print(f"✅ temporal AUC={metrics['auc']:.4f} PR-AUC={metrics['pr_auc']:.4f}")

    def rank_feed(self, user_id, hour, chronotype, posts, top_k=20, variant="treatment", dow=None):
        if not posts: return []
        if self.model is None:
            scored=[{**p,"score":self.clock.affinity(user_id,hour,p["category"]),
                     "score_engage":self.clock.affinity(user_id,hour,p["category"]),
                     "score_circ":self.clock.affinity(user_id,hour,p["category"]),
                     "explanation":{"score":0,"reasons":[{"sign":"i","text":"Model not trained yet","weight":None}]}}
                    for p in posts]
            return sorted(scored,key=lambda x:-x["score"])[:top_k]
        feat_rows=[{"user_id":user_id,"category":p["category"],"quality":p["quality"],
                    "virality":p["virality"],"hour":hour,
                    "dow":datetime.utcnow().weekday() if dow is None else dow,
                    "chronotype":chronotype} for p in posts]
        X=self._feats(feat_rows)
        scores=self.model.predict_proba(X)[:,1]
        ema_scores=np.array([self.clock.affinity(user_id,hour,p["category"]) for p in posts])
        # Control variant: no EMA blend; Treatment: 70/30 blend
        if variant=="control":
            blended=scores
        else:
            blended=0.70*scores+0.30*ema_scores
        result=[]
        for p,sc,eng,circ in zip(posts,blended,scores,ema_scores):
            result.append({**p,"score":round(float(sc),4),
                "score_engage":round(float(eng),4),"score_circ":round(float(circ),4),
                "explanation":self._explain(user_id,hour,p,sc)})
        result.sort(key=lambda x:-x["score"])
        return result[:top_k]

    def _explain(self, uid, hour, post, score):
        cat=post["category"]; ema=self.clock.affinity(uid,hour,cat)
        cpop=float(CIRC[hour,CAT2IDX[cat]])
        reasons=[]
        if ema>0.20: reasons.append({"sign":"+","text":f"High personal affinity for {cat} at this hour","weight":round(ema,3)})
        elif ema<0.08: reasons.append({"sign":"−","text":f"Low personal affinity for {cat} now","weight":round(ema,3)})
        if cpop>0.18: reasons.append({"sign":"+","text":f"Population-level {cat} demand is high","weight":round(cpop,3)})
        if post["quality"]>0.75: reasons.append({"sign":"+","text":"High content quality","weight":round(post["quality"],3)})
        elif post["quality"]<0.40: reasons.append({"sign":"−","text":"Below-average content quality","weight":round(post["quality"],3)})
        if post["virality"]>0.40: reasons.append({"sign":"+","text":"Trending post","weight":round(post["virality"],3)})
        bucket=("late night" if hour in [22,23,0,1,2] else "morning" if hour in [5,6,7,8]
                else "midday" if hour in [12,13,14] else "afternoon" if hour in [15,16,17]
                else "evening" if hour in [18,19,20,21] else "night")
        reasons.append({"sign":"i","text":f"Serving at {hour:02d}:00 ({bucket})","weight":None})
        return {"score":round(float(score),4),"reasons":reasons[:4]}

    def get_circadian_insights(self, user_id):
        mat=self.clock._get(user_id)
        hourly=[{"hour":h,"top_cat":CATEGORIES[int(np.argmax(mat[h]))],
                 "scores":{c:round(float(mat[h,i]),3) for i,c in enumerate(CATEGORIES)}}
                for h in range(24)]
        peaks={cat:[int(h) for h in np.argsort(mat[:,ci])[::-1][:3]]
               for ci,cat in enumerate(CATEGORIES)}
        return {"hourly":hourly,"peak_hours":peaks,"matrix":mat.tolist()}

    def retrain_async(self, db_session_factory):
        def _run():
            db=db_session_factory()
            try: self.train(db)
            finally: db.close()
        t=threading.Thread(target=_run,daemon=True); t.start(); return t


_service=None
def get_ranking_service():
    global _service
    if _service is None: _service=RankingService()
    return _service
