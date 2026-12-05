"""backend/main.py — FeedRank v3, all 10 upgrades"""
import sys, os, json, time as _time, uuid
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ml"))

from fastapi import FastAPI, Depends, BackgroundTasks, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from datetime import datetime
from typing import Literal
import numpy as np, pandas as pd

from db.database import (get_db, init_db, SessionLocal,
                         User, Post, Interaction, SleepProfile, FeedImpression, FeedSlate,
                         PreferenceJudgment)
from db.exposure import (FEATURE_SCHEMA_VERSION, resolve_impression_link,
                         StaleImpressionError, validate_slate_snapshot)
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from ranking_service  import get_ranking_service, CATEGORIES, CIRC, CAT2IDX
from retrieval        import get_retrieval, TwoTowerRetrieval
from neural_retrieval import get_neural_retrieval, NeuralTwoTower
from feed_health      import compute_feed_health, MultiObjectiveRanker
from ab_testing       import get_ab_framework
from event_pipeline   import get_pipeline, Event
from multitask_ranker import MultiTaskRanker, CounterfactualEvaluator
from observability    import get_observability, get_sprt
from llm_explain      import explain_post_rank, session_summary
from model_registry   import get_model_registry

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
        if svc.status == "untrained": svc.train(db, data_source="synthetic")

        # Neural retrieval
        nr = get_neural_retrieval()
        if not nr.trained:
            inter = pd.read_sql(
                "SELECT user_id,post_id,engaged,watch_time,hour,created_at,source "
                "FROM interactions WHERE source IN ('synthetic_seed','synthetic_simulation') "
                "ORDER BY created_at,id LIMIT 200000", db.bind)
            posts = pd.read_sql("SELECT id,category,quality,virality FROM posts LIMIT 10000", db.bind)
            users = pd.read_sql("SELECT id FROM users LIMIT 2000", db.bind)
            nr.train(inter, posts, users, n_epochs=5, subsample=50_000)
            nr.save()

        # Multi-task ranker
        _mt_ranker = MultiTaskRanker(CIRC, svc.clock)
        _mt_ranker.train(db, n_rows=50_000, data_source="synthetic")

        # Wire pipeline
        pipe = get_pipeline(); pipe.set_clock(svc.clock)
    finally: db.close()
    # Experiment state is intentionally empty until observed feed events arrive.
    _ = get_ab_framework()

FRONTEND_DIST = os.path.join(HERE, "..", "frontend", "dist")
FRONTEND_DIST_INDEX = os.path.join(FRONTEND_DIST, "index.html")
FRONTEND_HTML = os.path.join(HERE, "..", "frontend", "index.html")
USE_BUILT_FRONTEND = os.path.isfile(FRONTEND_DIST_INDEX) and (
    not os.path.isfile(FRONTEND_HTML)
    or os.path.getmtime(FRONTEND_DIST_INDEX) >= os.path.getmtime(FRONTEND_HTML)
)

if os.path.exists(FRONTEND_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIST, "assets")), name="assets")

if USE_BUILT_FRONTEND:
    @app.get("/", include_in_schema=False)
    def root(): return FileResponse(FRONTEND_DIST_INDEX)
elif os.path.isfile(FRONTEND_HTML):
    @app.get("/", include_in_schema=False)
    def root(): return FileResponse(FRONTEND_HTML)

class InteractionIn(BaseModel):
    user_id:int; post_id:int; hour:int; event_type:str="watch_10s"
    liked:bool=False; shared:bool=False; commented:bool=False
    watch_time:float=5.0; engaged:bool=False; hidden:bool=False
    impression_id:int|None=None
    event_id:str|None=None

class PreferenceJudgmentIn(BaseModel):
    user_id:int
    post_id:int
    impression_id:int
    label:Literal["positive", "negative"]
    event_id:str

class SimulateIn(BaseModel):
    n_interactions:int=10_000
    hour_bias:int|None=None

def _post(p): return {"id":p.id,"category":p.category,"caption":p.caption,
                      "creator":p.creator,"quality":p.quality,"virality":p.virality,
                      "image_emoji":p.image_emoji,
                      "created_at":p.created_at.isoformat() if p.created_at else None}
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
             record_impression:bool=Query(default=True),
             include_replay:bool=Query(default=False),
             db:Session=Depends(get_db)):
    user = db.query(User).filter(User.id==user_id).first()
    if not user: raise HTTPException(404,"User not found")
    if hour==-1: hour=datetime.utcnow().hour
    scoring_dow = datetime.utcnow().weekday()
    obs  = get_observability()
    ab   = get_ab_framework()
    sprt = get_sprt()
    if not variant: variant = ab.assign(user_id)

    request_started = _time.time()
    trace_id = uuid.uuid4().hex[:12]
    all_posts = db.query(Post).order_by(Post.id.asc()).limit(10_000).all()
    all_pids  = [p.id for p in all_posts]
    post_dict = {p.id: _post(p) for p in all_posts}
    post_created_at = {p.id:p.created_at for p in all_posts}

    # ── Stage 1: Neural two-tower retrieval ──────────────────────────────────
    t_ret = _time.time()
    nr    = get_neural_retrieval()
    source_by_id = {}
    def add_source(post_id, source):
        source_by_id.setdefault(post_id, [])
        if source not in source_by_id[post_id]:
            source_by_id[post_id].append(source)
    if use_neural and nr.trained:
        ann_ids = nr.query(user_id, hour, k=200)
        cand_ids = ann_ids[:]
        for pid in ann_ids: add_source(pid, "ANN_INTEREST")
        obs.cache.hit()
    else:
        cand_ids = all_pids[:500]
        for pid in cand_ids: add_source(pid, "POPULARITY_FALLBACK")
        obs.cache.miss()
    retrieval_core_ms = (_time.time()-t_ret)*1000

    # Add cheap, deterministic secondary sources so retrieval provenance is visible.
    t_hydrate = _time.time()
    for post in sorted(all_posts, key=lambda item: (item.virality or 0.0), reverse=True)[:30]:
        add_source(post.id, "TRENDING")
        cand_ids.append(post.id)
    for post in sorted(all_posts, key=lambda item: item.created_at or datetime.min, reverse=True)[:30]:
        add_source(post.id, "FRESHNESS")
        cand_ids.append(post.id)
    for post in all_posts[:: max(len(all_posts)//20, 1)][:20]:
        add_source(post.id, "EXPLORATION")
        cand_ids.append(post.id)
    deduped_ids = list(dict.fromkeys(cand_ids))
    candidates = [{**post_dict[pid],
                   "candidate_source":"+".join(source_by_id.get(pid, ["UNKNOWN"])),
                   "candidate_sources":source_by_id.get(pid, ["UNKNOWN"])}
                  for pid in deduped_ids if pid in post_dict][:500]
    if len(candidates) < 20: candidates = list(post_dict.values())[:200]
    hydration_ms = (_time.time()-t_hydrate)*1000
    retrieval_ms = retrieval_core_ms + hydration_ms

    # ── Stage 2: Ranking ──────────────────────────────────────────────────────
    t_rank = _time.time()
    svc    = get_ranking_service()
    if use_multitask and _mt_ranker and _mt_ranker.trained:
        feat_rows = [{"user_id":user_id,"category":p["category"],"quality":p["quality"],
                      "virality":p["virality"],"hour":hour,"dow":scoring_dow,
                      "chronotype":user.chronotype} for p in candidates]
        mt_scores, mt_breakdowns = _mt_ranker.score_with_breakdown(feat_rows)
        for p, sc, breakdown in zip(candidates, mt_scores, mt_breakdowns):
            raw_score = float(sc)
            circadian_affinity = float(svc.clock.affinity(user_id, hour, p["category"]))
            # Keep the control on the base multi-task score; treatment adds the
            # same circadian blend used by RankingService's non-multitask path.
            final_score = raw_score if variant == "control" else (
                0.70 * raw_score + 0.30 * circadian_affinity
            )
            p["score_engage"] = round(raw_score, 4)
            p["score"] = round(final_score, 4)
            p["score_circ"] = round(circadian_affinity, 4)
            p["explanation"] = svc._explain(user_id, hour, p, final_score)
            p["task_contributions"]=breakdown
            p["score_breakdown"]=breakdown
        ranked=sorted(candidates,key=lambda x:-x["score"])[:60]
    else:
        ranked = svc.rank_feed(user_id,hour,user.chronotype,candidates,top_k=60,
                               variant=variant,dow=scoring_dow)
    ranking_ms = (_time.time()-t_rank)*1000
    base_ranked = [dict(item) for item in ranked]

    # ── Stage 3: MMR reranking ────────────────────────────────────────────────
    t_re = _time.time()
    ranked = mo_ranker.rerank(ranked, hour)[:20]
    rerank_ms = (_time.time()-t_re)*1000
    for index, item in enumerate(ranked, start=1):
        item["objective_breakdown"] = mo_ranker.score_breakdown(item, hour, index)
        item["ranking_signals"] = {
            "engagement_probability": item.get("score_engage", item.get("score", 0.0)),
            "circadian_affinity": item.get("score_circ", 0.0),
            "content_quality": item.get("quality", 0.0),
            "virality": item.get("virality", 0.0),
            "diversity_adjustment": item.get("div_penalty", 0.0),
            "wellbeing_adjustment": item.get("well_bonus", 0.0),
        }

    # Feed health
    health = compute_feed_health(ranked, hour, all_pids, post_created_at)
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

    slate_id = None
    # Serving can record an impression; replay/preview callers can opt out.
    if record_impression:
        candidate_ids = [int(item["id"]) for item in candidates]
        displayed_ids = [int(item["id"]) for item in ranked]
        scored_by_id = {int(item["id"]): item for item in base_ranked}
        feature_snapshot = []
        for candidate in candidates:
            post_id = int(candidate["id"])
            scored = scored_by_id.get(post_id, {})
            feature_snapshot.append({
                "post_id": post_id,
                "category": candidate.get("category"),
                "quality": candidate.get("quality"),
                "virality": candidate.get("virality"),
                "candidate_sources": candidate.get("candidate_sources", ["UNKNOWN"]),
                "ema_affinity": svc.clock.affinity(user_id, hour, candidate["category"]),
                "circ_popularity": float(CIRC[hour, CAT2IDX[candidate["category"]]]),
                "base_score": scored.get("score"),
                "score_engage": scored.get("score_engage"),
                "score_circ": scored.get("score_circ"),
            })
        candidate_ids, displayed_ids = validate_slate_snapshot(
            candidate_ids, displayed_ids, feature_snapshot)
        slate_id = str(uuid.uuid4())
        served_at = datetime.utcnow()
        active_ranker_version = (
            f"multitask:{(_mt_ranker.metrics or {}).get('trained_at', 'unknown')}"
            if use_multitask and _mt_ranker and _mt_ranker.trained
            else f"binary:{svc.model_version}"
        )
        policy_version = (
            f"serving-v1:{active_ranker_version}:multitask-{int(bool(use_multitask and _mt_ranker and _mt_ranker.trained))}"
            f":neural-{int(bool(use_neural and nr.trained))}:variant-{variant}"
            f":mmr-{mo_ranker.l_eng:g}-{mo_ranker.l_div:g}-{mo_ranker.l_well:g}"
        )
        db.add(FeedSlate(
            id=slate_id, user_id=user_id, served_at=served_at, hour=hour,
            policy_version=policy_version,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            candidate_ids=json.dumps(candidate_ids),
            displayed_ids=json.dumps(displayed_ids),
            feature_snapshot=json.dumps(feature_snapshot, allow_nan=False),
            context_snapshot=json.dumps({
                "dow": scoring_dow, "chronotype": user.chronotype,
                "variant": variant, "retrieval_backend": "neural" if (use_neural and nr.trained) else "fallback",
                "ranker": "multitask" if (use_multitask and _mt_ranker and _mt_ranker.trained) else "binary_or_clock_fallback",
                "ranker_scoring_mode": (
                    "learned_multitask" if use_multitask and _mt_ranker and _mt_ranker.trained
                    else "learned_binary" if getattr(svc, "model", None) is not None
                    else "clock_fallback"
                ),
                "ranker_training_source": (
                    (_mt_ranker.metrics or {}).get("data_source", "legacy_unknown")
                    if use_multitask and _mt_ranker and _mt_ranker.trained
                    else (svc.metrics or {}).get("data_source", "legacy_unknown")
                    if getattr(svc, "model", None) is not None else "not_applicable"
                ),
                "candidate_source_counts": dict(Counter(
                    source for item in candidates
                    for source in item.get("candidate_sources", ["UNKNOWN"]))),
                "randomized_assignment": False,
            }),
            selection_propensity=None,
        ))
        db.flush()
        impression_rows = []
        for rank, item in enumerate(ranked):
            row = FeedImpression(user_id=user_id,post_id=item["id"],rank=rank+1,
                score=item["score"],score_engage=item.get("score_engage",item["score"]),
                score_circ=item.get("score_circ",0),
                explanation=json.dumps(item.get("explanation",{})),hour=hour,
                slate_id=slate_id, served_at=served_at)
            impression_rows.append((item, row))
            db.add(row)
        db.flush()
        for item, row in impression_rows:
            item["impression_id"] = row.id
        db.commit()
        ab.record_impression(user_id,ranked,health["diversity_score"],health["wellbeing_score"],variant=variant)
        get_pipeline().publish(Event("impression",user_id,ranked[0]["id"] if ranked else 0,
                                     ranked[0]["category"] if ranked else "memes",hour))
    total_ms = (_time.time()-request_started)*1000
    obs.record_request(retrieval_ms, ranking_ms, rerank_ms,
                       ranked[0]["score"] if ranked else 0, total_ms=total_ms)

    trace = {
        "trace_id": trace_id,
        "stages": [
            {"name":"candidate_retrieval", "latency_ms":round(retrieval_core_ms,2),
             "input_count":len(all_pids), "output_count":len(candidates),
             "sources":dict(Counter(source for item in candidates
                                     for source in item.get("candidate_sources", ["UNKNOWN"])))},
            {"name":"feature_hydration", "latency_ms":round(hydration_ms,2), "input_count":len(candidates),
             "output_count":len(candidates), "status":"inline_post_lookup"},
            {"name":"base_ranker", "latency_ms":round(ranking_ms,2),
             "input_count":len(candidates), "output_count":len(base_ranked),
             "model":svc.model_version},
            {"name":"diversity_reranking", "latency_ms":round(rerank_ms,2),
             "input_count":len(base_ranked), "output_count":len(ranked),
             "weights":{"engagement":mo_ranker.l_eng,"diversity":mo_ranker.l_div,
                         "wellbeing":mo_ranker.l_well}},
        ],
        "total_latency_ms":round(total_ms,2),
        "recorded_impression":record_impression,
    }
    response = {"user":_user(user),"hour":hour,"feed":ranked,"health":health,
            "variant":variant,"model_status":svc.status,"model_version":svc.model_version,
            "slate_id":slate_id,
            "session_summary":sess_summary,"trace":trace,
            "latency_ms":{"retrieval":round(retrieval_ms,1),"ranking":round(ranking_ms,1),
                          "reranking":round(rerank_ms,1),"total":round(total_ms,1)},
            "retrieval":{"candidates":len(candidates),"total":db.query(Post).count(),
                         "backend":"neural" if (use_neural and nr.trained) else "fallback",
                         "sources":dict(Counter(source for item in candidates
                                                 for source in item.get("candidate_sources", ["UNKNOWN"])))}}
    if include_replay:
        response["replay"] = {"candidate_retrieval":candidates[:30],
                              "base_ranking":base_ranked[:30],"final_feed":ranked}
    return response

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
            "model_version":svc.model_version,
            "registry_active":get_model_registry().active(),
            "neural_retrieval":nr.metrics if nr.trained else {},
            "multitask":mt_metrics}

@app.get("/api/models")
def list_models():
    return {"active":get_model_registry().active(),"models":get_model_registry().list()}

@app.post("/api/models/{model_id}/activate")
def activate_model(model_id:str):
    registry = get_model_registry()
    try:
        model = registry.activate(model_id)
    except KeyError:
        raise HTTPException(404, "Model artifact not found")
    artifact = os.path.abspath(model["artifact_path"])
    model_root = os.path.abspath(os.path.join(HERE, "..", "data", "models"))
    if os.path.commonpath([artifact, model_root]) != model_root or not os.path.exists(artifact):
        raise HTTPException(400, "Invalid model artifact path")
    get_ranking_service().load_artifact(artifact)
    return {"activated":model_id,"model_version":get_ranking_service().model_version}

@app.post("/api/model/train")
def train_model(bg:BackgroundTasks,data_source:str=Query(default="synthetic"),db:Session=Depends(get_db)):
    if data_source not in {"synthetic", "observed"}:
        raise HTTPException(422, "data_source must be 'synthetic' or 'observed'")
    svc=get_ranking_service()
    if svc.status=="training": return {"message":"Already training"}
    bg.add_task(svc.train,db,data_source)
    return {"message":"Training started", "data_source":data_source}

@app.post("/api/interactions")
def log_interaction(body:InteractionIn,db:Session=Depends(get_db)):
    post=db.query(Post).filter(Post.id==body.post_id).first()
    if not post: raise HTTPException(404)
    event_id = None
    if body.event_id is not None:
        try:
            event_id = str(uuid.UUID(body.event_id))
        except (ValueError, AttributeError) as exc:
            raise HTTPException(422, "event_id must be a UUID") from exc

        prior = db.query(Interaction).filter(Interaction.event_id == event_id).first()
        if prior is not None:
            same_request = (
                prior.user_id == body.user_id and prior.post_id == body.post_id
                and prior.impression_id == body.impression_id
                and prior.event_type == body.event_type and prior.hour == body.hour
                and prior.liked == body.liked and prior.shared == body.shared
                and prior.commented == body.commented and prior.engaged == body.engaged
                and prior.hidden == body.hidden and prior.watch_time == body.watch_time
            )
            if same_request:
                return {"ok":True,"duplicate":True}
            raise HTTPException(409, "event_id was already used for a different interaction")

    event_at = datetime.utcnow()
    if body.impression_id is not None:
        try:
            linked_impression = resolve_impression_link(
                db, body.user_id, body.post_id, body.impression_id, event_at)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except StaleImpressionError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        linked_impression = None
    db.add(Interaction(user_id=body.user_id,post_id=body.post_id,hour=body.hour,
        dow=event_at.weekday(),watch_time=body.watch_time,created_at=event_at,
        liked=body.liked,shared=body.shared,commented=body.commented,engaged=body.engaged,
        hidden=body.hidden, event_type=body.event_type,
        event_id=event_id,
        impression_id=linked_impression.id if linked_impression else None,
        source="observed"))
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        if event_id:
            prior = db.query(Interaction).filter(Interaction.event_id == event_id).first()
            if prior is not None:
                same_request = (
                    prior.user_id == body.user_id and prior.post_id == body.post_id
                    and prior.impression_id == body.impression_id
                    and prior.event_type == body.event_type and prior.hour == body.hour
                    and prior.liked == body.liked and prior.shared == body.shared
                    and prior.commented == body.commented and prior.engaged == body.engaged
                    and prior.hidden == body.hidden and prior.watch_time == body.watch_time
                )
                if same_request:
                    return {"ok":True,"duplicate":True}
        raise HTTPException(409, "interaction conflicts with an existing event") from exc
    svc=get_ranking_service(); svc.clock.update(body.user_id,body.hour,post.category,body.engaged)
    get_pipeline().publish(Event(body.event_type,body.user_id,body.post_id,post.category,body.hour))
    variant = get_ab_framework().assign(body.user_id)
    get_ab_framework().record_interaction(body.user_id,body.engaged,body.watch_time,variant=variant)
    get_sprt().record(variant,body.engaged)
    return {"ok":True}

@app.post("/api/preference-judgments")
def record_preference_judgment(body:PreferenceJudgmentIn,db:Session=Depends(get_db)):
    """Store a stated preference separately from clicks and engagement events."""
    try:
        event_id = str(uuid.UUID(body.event_id))
    except (ValueError, AttributeError) as exc:
        raise HTTPException(422, "event_id must be a UUID") from exc

    def same_payload(row):
        return (row.user_id == body.user_id and row.post_id == body.post_id
                and row.impression_id == body.impression_id and row.label == body.label)

    prior = db.query(PreferenceJudgment).filter(
        PreferenceJudgment.event_id == event_id).first()
    if prior is not None:
        if same_payload(prior):
            return {"ok":True,"duplicate":True,"source":prior.source}
        raise HTTPException(409, "event_id was already used for a different preference judgment")

    existing = db.query(PreferenceJudgment).filter(
        PreferenceJudgment.impression_id == body.impression_id).first()
    if existing is not None:
        if same_payload(existing):
            return {"ok":True,"duplicate":True,"source":existing.source}
        raise HTTPException(409, "this impression already has a preference judgment")

    event_at = datetime.utcnow()
    try:
        impression = resolve_impression_link(
            db, body.user_id, body.post_id, body.impression_id, event_at)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except StaleImpressionError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not impression.slate_id:
        raise HTTPException(409, "preference judgments require an impression linked to a recorded slate")
    slate = db.query(FeedSlate).filter(FeedSlate.id == impression.slate_id).first()
    if slate is None or slate.user_id != body.user_id:
        raise HTTPException(409, "impression is not linked to a valid slate for this user")

    judgment = PreferenceJudgment(
        user_id=body.user_id, post_id=body.post_id,
        impression_id=impression.id, slate_id=slate.id,
        label=body.label, source="explicit_user_preference",
        event_id=event_id, created_at=event_at,
    )
    db.add(judgment)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        duplicate = db.query(PreferenceJudgment).filter(
            PreferenceJudgment.impression_id == body.impression_id).first()
        if duplicate is not None and same_payload(duplicate):
            return {"ok":True,"duplicate":True,"source":duplicate.source}
        raise HTTPException(409, "preference judgment conflicts with an existing event") from exc
    return {"ok":True,"source":judgment.source,"label":judgment.label}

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
        h=int(body.hour_bias) if body.hour_bias is not None and 0 <= body.hour_bias <= 23 else int(rng.choice(24,p=hour_w)); ci=CAT2IDX.get(p.category,0)
        pe=float(np.clip(CIRC[h,ci]*0.55+p.quality*0.25+p.virality*0.10+float(rng.uniform(-0.12,0.12)),0.01,0.99))
        eng=bool(rng.random()<pe); wt=float(rng.exponential(pe*28+3) if eng else rng.exponential(3))
        batch.append(Interaction(user_id=u.id,post_id=p.id,hour=h,dow=int(rng.integers(0,7)),
            watch_time=round(wt,2),liked=bool(rng.random()<pe*0.6),
            shared=bool(rng.random()<pe*0.15),commented=bool(rng.random()<pe*0.10),engaged=eng,
            source="synthetic_simulation"))
    db.add_all(batch); db.commit()
    total=db.query(Interaction).count()
    def retrain():
        db2=SessionLocal()
        try:
            svc=get_ranking_service(); svc.train(db2,data_source="synthetic")
            if _mt_ranker: _mt_ranker.train(db2,n_rows=50_000,data_source="synthetic")
        finally: db2.close()
    bg.add_task(retrain)
    return {"generated":n,"total_interactions":total,
            "message":f"Added {n:,} interactions. Retraining all models …"}

@app.get("/api/ab/results")
def ab_results():
    ab=get_ab_framework(); sprt=get_sprt()
    return {
        "classic": ab.get_results(),
        "sequential": sprt.results(),
        "data_notice": (
            "Local demo telemetry only. The /api/simulate endpoint can add generated "
            "interactions; this is not external product traffic or a causal experiment."
        ),
    }

@app.post("/api/ab/reset")
def ab_reset():
    ab=get_ab_framework(); ab.reset(); get_sprt().reset()
    return {"message":"Reset observed experiment state; no synthetic observations were added"}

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
    post_ids=[i.post_id for i in imps]
    observed={i.post_id:bool(i.engaged) for i in db.query(Interaction).filter(
        Interaction.user_id==user_id, Interaction.post_id.in_(post_ids),
        Interaction.hour==hour).all()}
    imp_list=[{"post_id":i.post_id,"engaged":observed.get(i.post_id,False),"score":i.score} for i in imps]
    log_pol ={i.post_id:i.score     for i in imps}
    new_pol  ={i.post_id:i.score_circ for i in imps}
    result=cf_eval.estimate(imp_list, new_pol, log_pol)
    result["outcome_source"]="observed_interaction_log"
    result["outcome_linkage"]="user_id + post_id + hour join; not an exact impression match"
    return result

@app.get("/api/stats")
def stats(db:Session=Depends(get_db)):
    return {"users":db.query(User).count(),"posts":db.query(Post).count(),
            "interactions":db.query(Interaction).count(),
            "impressions":db.query(FeedImpression).count()}
