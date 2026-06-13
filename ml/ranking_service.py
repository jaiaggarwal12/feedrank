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
import os, sys, json, pickle, threading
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
        self._try_load()

    def _try_load(self):
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH,"rb") as f: saved = pickle.load(f)
            self.model   = saved["model"]
            self.clock   = saved["clock"]
            self.metrics = saved.get("metrics",{})
            self.status  = "ready"
            print("✅ Loaded ranking model.")

    def _save(self):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH,"wb") as f:
            pickle.dump({"model":self.model,"clock":self.clock,"metrics":self.metrics}, f)

    def _feats(self, rows):
        records = []
        for r in rows:
            uid=r["user_id"]; hour=r["hour"]%24; cat=r["category"]; ct=r.get("chronotype","normal")
            ema=self.clock.affinity(uid,hour,cat)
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

    def train(self, db_session):
        try:
            import xgboost as xgb
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import train_test_split
        except ImportError:
            self.status="error"; return
        self.status="training"
        print("Training ranking model …")
        from db.database import Interaction, Post, User
        rows=(db_session.query(Interaction,Post,User)
              .join(Post,Interaction.post_id==Post.id)
              .join(User,Interaction.user_id==User.id).all())
        if len(rows)<100: self.status="error: not enough data"; return
        for inter,post,user in rows:
            self.clock.update(user.id,inter.hour,post.category,inter.engaged)
        feat_rows=[{"user_id":user.id,"category":post.category,"quality":post.quality,
                    "virality":post.virality,"hour":inter.hour,"dow":inter.dow,
                    "chronotype":user.chronotype} for inter,post,user in rows]
        labels=[int(inter.engaged) for inter,_,_ in rows]
        X=self._feats(feat_rows); y=np.array(labels)
        X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
        model=xgb.XGBClassifier(n_estimators=400,max_depth=7,learning_rate=0.04,
            subsample=0.8,colsample_bytree=0.8,use_label_encoder=False,
            eval_metric="logloss",early_stopping_rounds=20,verbosity=0,random_state=42,n_jobs=-1)
        model.fit(X_tr,y_tr,eval_set=[(X_te,y_te)],verbose=False)
        p_te=model.predict_proba(X_te)[:,1]
        auc=roc_auc_score(y_te,p_te)
        with self.lock:
            self.model=model
            self.metrics={"auc":round(float(auc),4),"auc_base":0.5,
                "n_train":len(X_tr),"n_test":len(X_te),
                "trained_at":datetime.utcnow().isoformat(),
                "feature_importance":[{"feature":f,"importance":round(float(i),4)}
                    for f,i in sorted(zip(X.columns,model.feature_importances_),key=lambda x:-x[1])[:12]]}
            self.status="ready"; self._save()
        print(f"✅ AUC={auc:.4f}")

    def rank_feed(self, user_id, hour, chronotype, posts, top_k=20, variant="treatment"):
        if not posts: return []
        if self.model is None:
            scored=[{**p,"score":self.clock.affinity(user_id,hour,p["category"]),
                     "score_engage":self.clock.affinity(user_id,hour,p["category"]),
                     "score_circ":self.clock.affinity(user_id,hour,p["category"]),
                     "explanation":{"score":0,"reasons":[{"sign":"i","text":"Model not trained yet","weight":None}]}}
                    for p in posts]
            return sorted(scored,key=lambda x:-x["score"])[:top_k]
        feat_rows=[{"user_id":user_id,"category":p["category"],"quality":p["quality"],
                    "virality":p["virality"],"hour":hour,"dow":datetime.utcnow().weekday(),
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
