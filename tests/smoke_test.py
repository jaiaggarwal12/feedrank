"""tests/smoke_test.py — FeedRank v3 full smoke test"""
import sys, os, warnings
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
sys.path.insert(0, os.path.join(HERE, "..", "ml"))

from datetime import datetime
import numpy as np
import pandas as pd

CATS = ["romantic","memes","fitness","tech","news","travel","study"]

def ok(name): print(f"  [PASS] {name}")
def fail(name, e): print(f"  [FAIL] {name}: {e}"); raise SystemExit(1)

# ── 1. EMA clock ─────────────────────────────────────────────────────────────
def test_ema():
    from ranking_service import EMACircadianClock
    c = EMACircadianClock(alpha=0.1)
    c.update(0, 22, "romantic", True)
    assert c.affinity(0, 22, "romantic") > c.affinity(0, 22, "tech")
    ok("EMA clock")

# ── 2. Neural two-tower ───────────────────────────────────────────────────────
def test_neural_retrieval():
    from neural_retrieval import NeuralTwoTower
    n_users, n_posts = 50, 100
    interactions = pd.DataFrame({
        "user_id":   np.random.randint(0, n_users, 500),
        "post_id":   np.random.randint(0, n_posts, 500),
        "engaged":   np.random.randint(0, 2, 500).astype(bool),
        "watch_time":np.random.exponential(10, 500),
        "hour":      np.random.randint(0, 24, 500),
    })
    posts = pd.DataFrame({
        "id":       np.arange(n_posts),
        "category": [CATS[i % len(CATS)] for i in range(n_posts)],
        "quality":  np.random.uniform(0.3, 1.0, n_posts),
        "virality": np.random.beta(2, 5, n_posts),
    })
    users = pd.DataFrame({"id": np.arange(n_users)})
    nr = NeuralTwoTower()
    nr.train(interactions, posts, users, n_epochs=3, subsample=200)
    assert nr.trained
    cands = nr.query(0, hour=22, k=20)
    assert len(cands) > 0
    emb = nr.get_user_embedding(0, 12, dims=8)
    assert len(emb) == 8
    ok("Neural two-tower retrieval")

# ── 3. Multi-task ranker ──────────────────────────────────────────────────────
def test_multitask():
    from multitask_ranker import MultiTaskRanker, CounterfactualEvaluator
    from ranking_service import EMACircadianClock, CIRC
    clock = EMACircadianClock()

    # Minimal DB mock via SQLite
    import sqlite3, tempfile
    tf = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    conn = sqlite3.connect(tf.name)
    conn.executescript("""
        CREATE TABLE interactions (id INTEGER PRIMARY KEY AUTOINCREMENT,
          user_id INT, post_id INT, hour INT, dow INT, watch_time REAL,
          liked INT, shared INT, commented INT, engaged INT, source TEXT, created_at TEXT);
        CREATE TABLE posts (id INTEGER PRIMARY KEY, category TEXT,
          quality REAL, virality REAL, image_emoji TEXT, caption TEXT, creator TEXT, created_at TEXT);
        CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT,
          chronotype TEXT, age INT, created_at TEXT);
    """)
    # Seed minimal data
    for i in range(20):
        conn.execute("INSERT INTO posts VALUES (?,?,?,?,?,?,?,?)",
            (i, CATS[i%len(CATS)], np.random.uniform(0.3,1), np.random.beta(2,5), "💕","cap","@x",datetime.utcnow().isoformat()))
        conn.execute("INSERT INTO users VALUES (?,?,?,?,?)", (i,f"u{i}","normal",22,datetime.utcnow().isoformat()))
    for _ in range(500):
        uid=np.random.randint(0,20); pid=np.random.randint(0,20); h=np.random.randint(0,24)
        pe=float(CIRC[h, pid%7]*0.6)
        eng=int(np.random.random()<pe)
        conn.execute("INSERT INTO interactions (user_id,post_id,hour,dow,watch_time,liked,shared,commented,engaged,source,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (uid,pid,h,0,float(np.random.exponential(10)),int(np.random.random()<0.3),
             int(np.random.random()<0.1),int(np.random.random()<0.05),eng,"synthetic_seed",datetime.utcnow().isoformat()))
    conn.commit()

    # Use SQLAlchemy session from temp DB
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from db.database import migrate_exposure_logging
    engine = create_engine(f"sqlite:///{tf.name}")
    # Keep this legacy-style raw SQLite fixture aligned with production's additive migration.
    migrate_exposure_logging(engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    mt = MultiTaskRanker(CIRC, clock)
    mt.train(db, n_rows=500)

    assert mt.trained
    assert len(mt.models) >= 2   # at least like + watch trained

    feat = [{"user_id":0,"category":"romantic","quality":0.8,"virality":0.3,
             "hour":22,"dow":0,"chronotype":"normal"}]
    scores = mt.score(feat)
    assert len(scores) == 1
    assert 0 <= scores[0] <= 1

    # Counterfactual
    cf = CounterfactualEvaluator()
    imps = [{"post_id":i,"engaged":bool(np.random.random()<0.25),"score":0.5} for i in range(20)]
    log_p = {i: 0.5 for i in range(20)}
    new_p = {i: 0.6 for i in range(20)}
    res = cf.estimate(imps, new_p, log_p)
    assert res["valid_ips"] is False
    assert "score_ratio_weighted_engagement" in res
    db.close()
    ok("Multi-task ranker + non-IPS score-ratio diagnostic")

# ── 4. Sequential A/B + Power analysis ───────────────────────────────────────
def test_sequential_ab():
    from observability import SequentialABTest
    sprt = SequentialABTest(alpha=0.05, beta=0.20, mde=0.05, baseline_ctr=0.20)
    pa = sprt.power_analysis()
    assert pa["required_n_per_variant"] > 0
    # Feed data where treatment is clearly better
    rng = np.random.default_rng(42)
    for _ in range(800):
        sprt.record("control",   bool(rng.random() < 0.20))
        sprt.record("treatment", bool(rng.random() < 0.30))
    r = sprt.results()
    assert r["decision"] in ["treatment_wins","no_effect","undecided"]
    assert "power_analysis" in r
    ok("Sequential A/B + power analysis")

# ── 5. Observability / latency tracker ───────────────────────────────────────
def test_observability():
    from observability import ObservabilityHub
    obs = ObservabilityHub()
    rng = np.random.default_rng(1)
    for _ in range(200):
        obs.record_request(
            float(rng.exponential(3)),
            float(rng.exponential(12)),
            float(rng.exponential(2)),
            float(rng.uniform(0.3, 0.8)),
        )
    d = obs.dashboard()
    assert "latency" in d
    assert "total" in d["latency"]
    t = d["latency"]["total"]
    assert t["p50"] <= t["p95"] <= t["p99"]
    assert obs.rps.rps >= 0
    prom = obs.prometheus_text()
    assert "feedrank_latency" in prom
    ok("Observability + Prometheus metrics")

# ── 6. Feed health + MMR ─────────────────────────────────────────────────────
def test_feed_health():
    from feed_health import (diversity_score, echo_chamber_risk,
                              wellbeing_score, compute_feed_health,
                              MultiObjectiveRanker)
    feed = [{"id":i,"category":c} for i,c in enumerate(CATS)]
    assert diversity_score(feed) > 0.9
    mono = [{"id":i,"category":"romantic"} for i in range(5)]
    assert echo_chamber_risk(mono) > 0.7
    h = compute_feed_health(feed, 14, list(range(200)))
    assert "diversity_score" in h and "alerts" in h

    ranker = MultiObjectiveRanker()
    rich_feed = [{"id":i,"category":CATS[i%len(CATS)],"score":0.8-i*0.02,
                  "score_engage":0.8-i*0.02,"score_circ":0.4} for i in range(10)]
    reranked = ranker.rerank(rich_feed, hour=14)
    cats = [r["category"] for r in reranked]
    assert len(set(cats)) >= 2, f"Expected diversity, got {cats}"
    ok("Feed health + MMR reranker")

# ── 7. LLM explainer (fallback mode) ─────────────────────────────────────────
def test_llm_explain():
    from llm_explain import explain_post_rank, session_summary
    post = {"id":1,"category":"romantic","caption":"missing you 💕",
            "quality":0.85,"virality":0.42,"image_emoji":"💕"}
    txt = explain_post_rank(post, rank=1, hour=23, user_chronotype="night_owl",
                            ema_affinity=0.28, circ_pop=0.38,
                            score_breakdown={"like":{"p":0.7},"share":{"p":0.2}},
                            recent_categories=["memes","romantic","travel"])
    assert len(txt) > 10
    summary = session_summary(23, [post], "night_owl", ["romantic","memes"])
    assert len(summary) > 5
    ok("LLM explainer (fallback)")

# ── 8. Large-scale data generator ────────────────────────────────────────────
def test_large_scale_gen():
    from large_scale_data import generate_large_scale
    import tempfile, os
    # Patch DB_PATH to temp location
    import large_scale_data as lsd
    orig = lsd.DB_PATH
    with tempfile.TemporaryDirectory() as td:
        lsd.DB_PATH = os.path.join(td, "test.db")
        stats = generate_large_scale(n_users=100, n_posts=500, n_interactions=2000, chunk_size=500)
        assert stats["n_users"] == 100
        assert stats["n_posts"] == 500
        assert stats["n_interactions"] == 2000
        assert stats["db_mb"] > 0
    lsd.DB_PATH = orig
    ok("Large-scale data generator (100 users, 500 posts, 2k interactions)")

if __name__ == "__main__":
    print("\nFeedRank v3 — Smoke Tests\n" + "="*40)
    tests = [
        test_ema,
        test_neural_retrieval,
        test_multitask,
        test_sequential_ab,
        test_observability,
        test_feed_health,
        test_llm_explain,
        test_large_scale_gen,
    ]
    for t in tests:
        try: t()
        except SystemExit: raise
        except Exception as e: fail(t.__name__, e)
    print(f"\n[PASS] All {len(tests)} tests passed.\n")
