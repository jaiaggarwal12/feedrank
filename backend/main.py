"""backend/main.py — FeedRank v3, all 10 upgrades"""
import sys, os, json, time as _time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ml"))

from fastapi import FastAPI, Depends, BackgroundTasks, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from datetime import datetime
import numpy as np, pandas as pd

from db.database import (get_db, init_db, SessionLocal,
                         User, Post, Interaction, SleepProfile, FeedImpression)
from sqlalchemy.orm import Session

from ranking_service  import get_ranking_service, CATEGORIES, CIRC, CAT2IDX
from retrieval        import get_retrieval, TwoTowerRetrieval
from neural_retrieval import get_neural_retrieval, NeuralTwoTower
from feed_health      import compute_feed_health, MultiObjectiveRanker
from ab_testing       import get_ab_framework
from event_pipeline   import get_pipeline, Event
from multitask_ranker import MultiTaskRanker, CounterfactualEvaluator
from observability    import get_observability, get_sprt
from llm_explain      import explain_post_rank, session_summary

app = FastAPI(title="FeedRank API", version="3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

mo_ranker  = MultiObjectiveRanker(lambda_eng=0.55, lambda_div=0.30, lambda_well=0.15)
cf_eval    = CounterfactualEvaluator()
_mt_ranker = None

@app.on_event("startup")
async def startup():
    global _mt_ranker
    init_db()
    # Seed with large-scale data if DB is empty
    from db.seed import seed
    db = SessionLocal()
    try:
        from db.database import User as U
        if db.query(U).count() == 0:
            seed()
    finally: db.close()

    db = SessionLocal()
    try:
        svc = get_ranking_service()
        if svc.status == "untrained": svc.train(db)

        # Neural retrieval
        nr = get_neural_retrieval()
        if not nr.trained:
            inter = pd.read_sql("SELECT user_id,post_id,engaged,watch_time,hour FROM interactions LIMIT 200000", db.bind)
            posts = pd.read_sql("SELECT id,category,quality,virality FROM posts LIMIT 10000", db.bind)
            users = pd.read_sql("SELECT id FROM users LIMIT 2000", db.bind)
            nr.train(inter, posts, users, n_epochs=5, subsample=50_000)
            nr.save()

        # Multi-task ranker
        _mt_ranker = MultiTaskRanker(CIRC, svc.clock)
        _mt_ranker.train(db, n_rows=50_000)

        # Wire pipeline
        pipe = get_pipeline(); pipe.set_clock(svc.clock)
    finally: db.close()
    _ = get_ab_framework()
    # Seed SPRT with some data
    sprt = get_sprt()
    for i in range(200):
        sprt.record("control",   bool(np.random.random() < 0.22))
        sprt.record("treatment", bool(np.random.random() < 0.28))

FRONTEND_DIST = os.path.join(HERE, "..", "frontend", "dist")
FRONTEND_HTML = os.path.join(HERE, "..", "frontend", "index.html")

if os.path.exists(FRONTEND_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIST, "assets")), name="assets")
    @app.get("/", include_in_schema=False)
    def root(): return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))
elif os.path.exists(FRONTEND_HTML):
    @app.get("/", include_in_schema=False)
    def root(): return FileResponse(FRONTEND_HTML)

class InteractionIn(BaseModel):
    user_id:int; post_id:int; hour:int; event_type:str="watch_10s"
    liked:bool=False; shared:bool=False; commented:bool=False
    watch_time:float=5.0; engaged:bool=False

class SimulateIn(BaseModel):
    n_interactions:int=10_000

def _post(p): return {"id":p.id,"category":p.category,"caption":p.caption,
                      "creator":p.creator,"quality":p.quality,"virality":p.virality,
                      "image_emoji":p.image_emoji}
def _user(u): return {"id":u.id,"username":u.username,"chronotype":u.chronotype,"age":u.age}

@app.get("/api/users")
def list_users(db:Session=Depends(get_db)):
    return [_user(u) for u in db.query(User).limit(50).all()]

@app.get("/api/posts")
def list_posts(db:Session=Depends(get_db)):
    return [_post(p) for p in db.query(Post).limit(200).all()]

@app.get("/api/feed/{user_id}")
def get_feed(user_id:int, hour:int=Query(default=-1),
             variant:str=Query(default=""),
             use_neural:bool=Query(default=True),
             use_multitask:bool=Query(default=True),
             use_llm:bool=Query(default=False),
             db:Session=Depends(get_db)):
    user = db.query(User).filter(User.id==user_id).first()
    if not user: raise HTTPException(404,"User not found")
    if hour==-1: hour=datetime.utcnow().hour
    obs  = get_observability()
    ab   = get_ab_framework()
    sprt = get_sprt()
    if not variant: variant = ab.assign(user_id)

    all_posts = db.query(Post).limit(1000).all()
    all_pids  = [p.id for p in all_posts]
    post_dict = {p.id: _post(p) for p in all_posts}

    # ── Stage 1: Neural two-tower retrieval ──────────────────────────────────
    t_ret = _time.time()
    nr    = get_neural_retrieval()
    if use_neural and nr.trained:
        cand_ids = nr.query(user_id, hour, k=200)
        obs.cache.hit()
    else:
        cand_ids = all_pids[:500]
        obs.cache.miss()
    candidates = [post_dict[pid] for pid in cand_ids if pid in post_dict][:500]
    if len(candidates) < 20: candidates = list(post_dict.values())[:200]
    retrieval_ms = (_time.time()-t_ret)*1000

    # ── Stage 2: Ranking ──────────────────────────────────────────────────────
    t_rank = _time.time()
    svc    = get_ranking_service()
    if use_multitask and _mt_ranker and _mt_ranker.trained:
        feat_rows = [{"user_id":user_id,"category":p["category"],"quality":p["quality"],
                      "virality":p["virality"],"hour":hour,"dow":datetime.utcnow().weekday(),
                      "chronotype":user.chronotype} for p in candidates]
        mt_scores = _mt_ranker.score(feat_rows)
        for p, sc in zip(candidates, mt_scores):
            p["score_engage"]=round(float(sc),4)
            p["score"]=round(float(sc),4)
            p["score_circ"]=round(svc.clock.affinity(user_id,hour,p["category"]),4)
            p["explanation"]=svc._explain(user_id,hour,p,sc)
        ranked=sorted(candidates,key=lambda x:-x["score"])[:60]
    else:
        ranked = svc.rank_feed(user_id,hour,user.chronotype,candidates,top_k=60,variant=variant)
    ranking_ms = (_time.time()-t_rank)*1000

    # ── Stage 3: MMR reranking ────────────────────────────────────────────────
    t_re = _time.time()
    ranked = mo_ranker.rerank(ranked, hour)[:20]
    rerank_ms = (_time.time()-t_re)*1000

    # Feed health
    health = compute_feed_health(ranked, hour, all_pids)
    obs.record_feed_diversity(health["diversity_score"])

    # LLM explanations (top 3 only to save latency)
    if use_llm and ranked:
        recent_cats = [r["category"] for r in ranked[:5]]
        for i, item in enumerate(ranked[:3]):
            ema = svc.clock.affinity(user_id, hour, item["category"])
            cpop= float(CIRC[hour, CAT2IDX[item["category"]]])
            mt_bd = _mt_ranker.score_breakdown(
                {"user_id":user_id,"category":item["category"],"quality":item["quality"],
                 "virality":item["virality"],"hour":hour,"dow":0,"chronotype":user.chronotype}
            ) if _mt_ranker and _mt_ranker.trained else {}
            llm_txt = explain_post_rank(item,i+1,hour,user.chronotype,ema,cpop,mt_bd,recent_cats)
            item["llm_explanation"] = llm_txt

    # Session summary
    sess_summary = None
    if use_llm:
        top_cats = svc.clock.top_categories(user_id, hour, 3)
        sess_summary = session_summary(hour, ranked, user.chronotype, [c for c,_ in top_cats])

    # Log
    for rank, item in enumerate(ranked):
        db.add(FeedImpression(user_id=user_id,post_id=item["id"],rank=rank+1,
            score=item["score"],score_engage=item.get("score_engage",item["score"]),
            score_circ=item.get("score_circ",0),
            explanation=json.dumps(item.get("explanation",{})),hour=hour))
    db.commit()
    ab.record_impression(user_id,ranked,health["diversity_score"],health["wellbeing_score"])
    sprt.record(variant, bool(ranked[0]["score"]>0.5) if ranked else False)
    get_pipeline().publish(Event("impression",user_id,ranked[0]["id"] if ranked else 0,
                                 ranked[0]["category"] if ranked else "memes",hour))
    obs.record_request(retrieval_ms, ranking_ms, rerank_ms,
                       ranked[0]["score"] if ranked else 0)

    return {"user":_user(user),"hour":hour,"feed":ranked,"health":health,
            "variant":variant,"model_status":svc.status,
            "session_summary":sess_summary,
            "latency_ms":{"retrieval":round(retrieval_ms,1),"ranking":round(ranking_ms,1),
                          "reranking":round(rerank_ms,1),
                          "total":round(retrieval_ms+ranking_ms+rerank_ms,1)},
            "retrieval":{"candidates":len(candidates),"total":len(all_posts),
                         "backend":"neural" if (use_neural and nr.trained) else "als"}}

@app.get("/api/health/{user_id}")
def feed_health_endpoint(user_id:int,hour:int=Query(default=-1),db:Session=Depends(get_db)):
    if hour==-1: hour=datetime.utcnow().hour
    user=db.query(User).filter(User.id==user_id).first()
    if not user: raise HTTPException(404)
    posts=db.query(Post).limit(500).all()
    svc=get_ranking_service()
    feed=svc.rank_feed(user_id,hour,user.chronotype,[_post(p) for p in posts],top_k=20)
    health=compute_feed_health(feed,hour,[p.id for p in posts])
    return {"hour":hour,"health":health,"top_categories":[f["category"] for f in feed[:5]]}

@app.get("/api/insights/{user_id}")
def get_insights(user_id:int,db:Session=Depends(get_db)):
    user=db.query(User).filter(User.id==user_id).first()
    if not user: raise HTTPException(404)
    svc=get_ranking_service(); profile=svc.get_circadian_insights(user_id)
    sleep=db.query(SleepProfile).filter(SleepProfile.user_id==user_id).first()
    sleep_d=None
    if sleep: sleep_d={"wake_hour":sleep.inferred_wake_hour,"sleep_hour":sleep.inferred_sleep_hour,
                       "chronotype":sleep.chronotype_inferred,
                       "peak_categories":json.loads(sleep.peak_categories or "{}")}
    inters=db.query(Interaction).filter(Interaction.user_id==user_id).limit(10000).all()
    hour_eng={h:{"t":0,"e":0} for h in range(24)}
    for i in inters:
        hour_eng[i.hour]["t"]+=1
        if i.engaged: hour_eng[i.hour]["e"]+=1
    hour_rates={h:round(v["e"]/v["t"],3) if v["t"]>0 else 0.0 for h,v in hour_eng.items()}
    nr=get_neural_retrieval()
    return {"user":_user(user),"circadian":profile,"sleep_profile":sleep_d,
            "hour_engagement_rate":hour_rates,"total_interactions":len(inters),
            "user_embedding":nr.get_user_embedding(user_id,12) if nr.trained else []}

@app.get("/api/model/status")
def model_status():
    svc=get_ranking_service(); nr=get_neural_retrieval()
    mt_metrics=_mt_ranker.metrics if _mt_ranker else {}
    return {"status":svc.status,"metrics":svc.metrics,
            "neural_retrieval":nr.metrics if nr.trained else {},
            "multitask":mt_metrics}

@app.post("/api/model/train")
def train_model(bg:BackgroundTasks,db:Session=Depends(get_db)):
    svc=get_ranking_service()
    if svc.status=="training": return {"message":"Already training"}
    bg.add_task(svc.train,db)
    return {"message":"Training started"}

@app.post("/api/interactions")
def log_interaction(body:InteractionIn,db:Session=Depends(get_db)):
    post=db.query(Post).filter(Post.id==body.post_id).first()
    if not post: raise HTTPException(404)
    db.add(Interaction(user_id=body.user_id,post_id=body.post_id,hour=body.hour,
        dow=datetime.utcnow().weekday(),watch_time=body.watch_time,
        liked=body.liked,shared=body.shared,commented=body.commented,engaged=body.engaged))
    db.commit()
    svc=get_ranking_service(); svc.clock.update(body.user_id,body.hour,post.category,body.engaged)
    get_pipeline().publish(Event(body.event_type,body.user_id,body.post_id,post.category,body.hour))
    get_ab_framework().record_interaction(body.user_id,body.engaged,body.watch_time)
    get_sprt().record(get_ab_framework().assign(body.user_id),body.engaged)
    return {"ok":True}

@app.post("/api/simulate")
def simulate(body:SimulateIn,bg:BackgroundTasks,db:Session=Depends(get_db)):
    n=min(body.n_interactions,50_000)
    posts=db.query(Post).limit(1000).all(); users=db.query(User).limit(500).all()
    hour_w=np.array([0.8,0.5,0.4,0.3,0.3,0.4,0.6,0.8,1.0,1.1,1.0,1.2,
                     1.5,1.6,1.3,1.2,1.1,1.1,1.3,1.5,1.8,2.0,2.2,1.8])
    hour_w/=hour_w.sum(); rng=np.random.default_rng()
    batch=[]
    for _ in range(n):
        u=users[int(rng.integers(0,len(users)))]; p=posts[int(rng.integers(0,len(posts)))]
        h=int(rng.choice(24,p=hour_w)); ci=CAT2IDX.get(p.category,0)
        pe=float(np.clip(CIRC[h,ci]*0.55+p.quality*0.25+p.virality*0.10+float(rng.uniform(-0.12,0.12)),0.01,0.99))
        eng=bool(rng.random()<pe); wt=float(rng.exponential(pe*28+3) if eng else rng.exponential(3))
        batch.append(Interaction(user_id=u.id,post_id=p.id,hour=h,dow=int(rng.integers(0,7)),
            watch_time=round(wt,2),liked=bool(rng.random()<pe*0.6),
            shared=bool(rng.random()<pe*0.15),commented=bool(rng.random()<pe*0.10),engaged=eng))
    db.add_all(batch); db.commit()
    total=db.query(Interaction).count()
    def retrain():
        db2=SessionLocal()
        try:
            svc=get_ranking_service(); svc.train(db2)
            if _mt_ranker: _mt_ranker.train(db2,n_rows=50_000)
        finally: db2.close()
    bg.add_task(retrain)
    return {"generated":n,"total_interactions":total,
            "message":f"Added {n:,} interactions. Retraining all models …"}

@app.get("/api/ab/results")
def ab_results():
    ab=get_ab_framework(); sprt=get_sprt()
    return {"classic":ab.get_results(),"sequential":sprt.results()}

@app.post("/api/ab/reset")
def ab_reset():
    ab=get_ab_framework(); ab.reset(); ab.simulate_baseline_data()
    return {"message":"Reset"}

@app.get("/api/observability")
def observability():
    return get_observability().dashboard()

@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    return get_observability().prometheus_text()

@app.get("/api/pipeline/stats")
def pipeline_stats(): return get_pipeline().pipeline_stats()

@app.get("/api/pipeline/events")
def pipeline_events(): return get_pipeline().store.recent_events(30)

@app.get("/api/retrieval/status")
def retrieval_status():
    nr=get_neural_retrieval()
    return {"trained":nr.trained,"metrics":nr.metrics if nr.trained else {}}

@app.get("/api/counterfactual")
def counterfactual(user_id:int=0, hour:int=22, db:Session=Depends(get_db)):
    imps=db.query(FeedImpression).filter(
        FeedImpression.user_id==user_id,FeedImpression.hour==hour).limit(100).all()
    if not imps: return {"error":"No impressions found — browse the feed first"}
    imp_list=[{"post_id":i.post_id,"engaged":i.score_engage>0.5,"score":i.score} for i in imps]
    log_pol ={i.post_id:i.score     for i in imps}
    new_pol  ={i.post_id:i.score_circ for i in imps}
    return cf_eval.estimate(imp_list, new_pol, log_pol)

@app.get("/api/stats")
def stats(db:Session=Depends(get_db)):
    return {"users":db.query(User).count(),"posts":db.query(Post).count(),
            "interactions":db.query(Interaction).count(),
            "impressions":db.query(FeedImpression).count()}
