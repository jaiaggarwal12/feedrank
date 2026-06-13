"""
ml/large_scale_data.py  —  Upgrade 1
=======================================
Generates scale-realistic data:
  10,000 users  (was 50)
  100,000 posts (was 200)
  5,000,000 interactions (was 30k)

This is the scale at which FAISS retrieval actually matters:
  - Without FAISS: rank 100k posts per request → ~800ms
  - With FAISS:    recall 500 candidates → ~3ms retrieval, ~15ms ranking
  - Total latency: <20ms  (comparable to Instagram's <50ms p95 target)

Uses chunked SQLite writes and memory-efficient generation.
"""
import os, sys, time, sqlite3
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
], dtype=np.float32)
CIRC /= CIRC.sum(axis=1, keepdims=True)

CHRONOTYPES = ["night_owl","normal","early_bird"]
CT_PROB     = [0.40, 0.40, 0.20]

CAPTIONS = {
    "romantic": ["missing you 💕","date night ❤️","us against the world 🌙","forever yours 🥺",
                 "late night thoughts 💭","my person ❤️‍🔥","feeling this 🌙","you & me 💫"],
    "memes":    ["me on mondays 💀","this is so accurate 😭","no thoughts head empty",
                 "living in my era 👑","the audacity 😤","it's giving chaos 🤡","main character 💅","lmao"],
    "fitness":  ["5am grind 💪","new PR unlocked 🏋️","consistency > motivation",
                 "earned this meal 🥗","rest day? never","progress 📈","form check","beast mode 🔥"],
    "tech":     ["just shipped this 🚀","neural nets are wild 🤖","side project szn 💻",
                 "the bug was a semicolon 😭","LLMs changed everything","open source ftw","hot take 🔥","v2 dropped"],
    "news":     ["breaking 🔴","thread: everything you need to know","this is huge",
                 "fact check ✅","developing…","context matters 📰","here's what happened","update:"],
    "travel":   ["golden hour ✨","not all who wander are lost 🗺️","new city unlocked 🏙️",
                 "local picks only 🍜","stamp #47 ✈️","living slowly 🌿","chasing sunsets","far from home"],
    "study":    ["deep work mode 📚","24h until deadline 😅","Pomodoro gang 🍅",
                 "notes > textbooks","library aesthetic 📖","grind szn","study with me","finals week"],
}
CREATORS = [f"@creator_{i:04d}" for i in range(500)]
EMOJIS    = {"romantic":"💕","memes":"😂","fitness":"💪","tech":"💻",
             "news":"📰","travel":"✈️","study":"📚"}

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH  = os.path.join(DATA_DIR, "feedrank.db")


def generate_large_scale(n_users=10_000, n_posts=100_000, n_interactions=5_000_000,
                          seed=42, chunk_size=50_000):
    """
    Generates large-scale data and writes directly to SQLite.
    Uses chunked writes to stay memory-efficient.
    """
    rng = np.random.default_rng(seed)
    t0  = time.time()

    # Remove old DB
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()

    # Schema
    c.executescript("""
    CREATE TABLE users (
        id INTEGER PRIMARY KEY, username TEXT, chronotype TEXT,
        age INTEGER, created_at TEXT
    );
    CREATE TABLE posts (
        id INTEGER PRIMARY KEY, category TEXT, caption TEXT,
        creator TEXT, quality REAL, virality REAL, image_emoji TEXT, created_at TEXT
    );
    CREATE TABLE interactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER, post_id INTEGER, hour INTEGER, dow INTEGER,
        watch_time REAL, liked INTEGER, shared INTEGER,
        commented INTEGER, engaged INTEGER, created_at TEXT
    );
    CREATE TABLE sleep_profiles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER UNIQUE, inferred_wake_hour INTEGER,
        inferred_sleep_hour INTEGER, chronotype_inferred TEXT,
        peak_categories TEXT, updated_at TEXT
    );
    CREATE TABLE feed_impressions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER, post_id INTEGER, rank INTEGER,
        score REAL, score_engage REAL, score_circ REAL,
        explanation TEXT, hour INTEGER, served_at TEXT
    );
    CREATE INDEX idx_inter_user ON interactions(user_id);
    CREATE INDEX idx_inter_post ON interactions(post_id);
    CREATE INDEX idx_inter_hour ON interactions(hour);
    """)
    conn.commit()
    print(f"Schema created. Generating {n_users:,} users …")

    # Users
    ct_choices = rng.choice(CHRONOTYPES, n_users, p=CT_PROB)
    now = datetime.utcnow().isoformat()
    user_rows = [(i, f"user_{i:05d}", ct_choices[i], int(rng.integers(18,35)), now)
                 for i in range(n_users)]
    c.executemany("INSERT INTO users VALUES (?,?,?,?,?)", user_rows)
    conn.commit()
    print(f"  {n_users:,} users written")

    # Posts
    print(f"Generating {n_posts:,} posts …")
    post_rows = []
    for i in range(n_posts):
        cat  = CATEGORIES[i % len(CATEGORIES)]
        post_rows.append((
            i, cat,
            rng.choice(CAPTIONS[cat]),
            rng.choice(CREATORS),
            float(rng.uniform(0.2, 1.0)),
            float(rng.beta(2, 5)),
            EMOJIS[cat], now
        ))
        if len(post_rows) >= chunk_size:
            c.executemany("INSERT INTO posts VALUES (?,?,?,?,?,?,?,?)", post_rows)
            conn.commit(); post_rows = []
    if post_rows:
        c.executemany("INSERT INTO posts VALUES (?,?,?,?,?,?,?,?)", post_rows)
        conn.commit()
    print(f"  {n_posts:,} posts written")

    # Pre-load post data into numpy for fast generation
    posts_arr = np.array([
        [i % len(CATEGORIES), float(rng.uniform(0.2,1.0)), float(rng.beta(2,5))]
        for i in range(n_posts)
    ], dtype=np.float32)  # [cat_idx, quality, virality]

    hour_w = np.array([0.8,0.5,0.4,0.3,0.3,0.4,0.6,0.8,1.0,1.1,1.0,1.2,
                       1.5,1.6,1.3,1.2,1.1,1.1,1.3,1.5,1.8,2.0,2.2,1.8])
    hour_w /= hour_w.sum()

    print(f"Generating {n_interactions:,} interactions in chunks of {chunk_size:,} …")
    total = 0
    while total < n_interactions:
        n_chunk = min(chunk_size, n_interactions - total)
        uid  = rng.integers(0, n_users,  n_chunk).astype(np.int32)
        pid  = rng.integers(0, n_posts,  n_chunk).astype(np.int32)
        hour = rng.choice(24, n_chunk, p=hour_w).astype(np.int8)
        dow  = rng.integers(0, 7, n_chunk).astype(np.int8)

        cat_i   = posts_arr[pid, 0].astype(np.int32)
        quality = posts_arr[pid, 1]
        viral   = posts_arr[pid, 2]
        noise   = rng.uniform(-0.12, 0.12, n_chunk).astype(np.float32)
        pe      = np.clip(CIRC[hour, cat_i]*0.55 + quality*0.25 + viral*0.10 + noise, 0.01, 0.99)
        engaged = (rng.random(n_chunk) < pe).astype(np.int8)
        wt      = np.where(engaged, rng.exponential(1, n_chunk)*pe*28+3, rng.exponential(3, n_chunk))
        liked   = (rng.random(n_chunk) < pe*0.60).astype(np.int8)
        shared  = (rng.random(n_chunk) < pe*0.15).astype(np.int8)
        commented=(rng.random(n_chunk) < pe*0.10).astype(np.int8)

        rows = list(zip(
            uid.tolist(), pid.tolist(), hour.tolist(), dow.tolist(),
            np.round(wt,2).tolist(), liked.tolist(), shared.tolist(),
            commented.tolist(), engaged.tolist(), [now]*n_chunk
        ))
        c.executemany(
            "INSERT INTO interactions "
            "(user_id,post_id,hour,dow,watch_time,liked,shared,commented,engaged,created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        total += n_chunk
        elapsed = time.time() - t0
        rate    = total / elapsed
        print(f"  {total:>10,} / {n_interactions:,}  ({rate:,.0f} rows/s)")

    # Sleep profiles (fast generation)
    print("Building sleep profiles …")
    import json
    CT_INFO = {"night_owl":{"wake":9,"sleep":2},"normal":{"wake":7,"sleep":23},"early_bird":{"wake":5,"sleep":22}}
    peaks   = {"late_night":"romantic","morning":"fitness","noon":"memes","afternoon":"travel","evening":"tech"}
    sp_rows = []
    for uid in range(n_users):
        ct = ct_choices[uid]
        info = CT_INFO[ct]
        sp_rows.append((uid, info["wake"], info["sleep"], ct, json.dumps(peaks), now))
        if len(sp_rows) >= 10_000:
            c.executemany("INSERT INTO sleep_profiles "
                "(user_id,inferred_wake_hour,inferred_sleep_hour,chronotype_inferred,peak_categories,updated_at)"
                " VALUES (?,?,?,?,?,?)", sp_rows)
            conn.commit(); sp_rows=[]
    if sp_rows:
        c.executemany("INSERT INTO sleep_profiles "
            "(user_id,inferred_wake_hour,inferred_sleep_hour,chronotype_inferred,peak_categories,updated_at)"
            " VALUES (?,?,?,?,?,?)", sp_rows)
        conn.commit()

    conn.close()
    elapsed = time.time() - t0
    size_mb = os.path.getsize(DB_PATH) / 1e6
    print(f"\n✅ Done in {elapsed:.1f}s")
    print(f"   DB size: {size_mb:.1f} MB")
    print(f"   Rate:    {n_interactions/elapsed:,.0f} interactions/sec")
    return {"n_users":n_users,"n_posts":n_posts,"n_interactions":n_interactions,
            "elapsed_s":round(elapsed,1),"db_mb":round(size_mb,1)}


if __name__ == "__main__":
    stats = generate_large_scale(
        n_users=10_000, n_posts=100_000, n_interactions=5_000_000
    )
    print(stats)
