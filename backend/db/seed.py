"""
db/seed.py — populates the database with realistic synthetic data
Run once: python backend/db/seed.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml"))

import numpy as np
import json
from datetime import datetime
from db.database import init_db, SessionLocal, User, Post, Interaction, SleepProfile

np.random.seed(42)

CATEGORIES = ["romantic", "memes", "fitness", "tech", "news", "travel", "study"]
CHRONOTYPES = {
    "night_owl":  {"wake": 9,  "sleep": 2,  "peak": [22,23,0,1,2]},
    "normal":     {"wake": 7,  "sleep": 23, "peak": [12,13,20,21,22]},
    "early_bird": {"wake": 5,  "sleep": 22, "peak": [6,7,8,9,10]},
}

CIRC = np.array([
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],  # 0
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],  # 1
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],  # 2
    [0.25,0.18,0.08,0.12,0.10,0.15,0.12],  # 3
    [0.12,0.14,0.18,0.16,0.16,0.14,0.10],  # 4
    [0.05,0.08,0.34,0.14,0.22,0.10,0.07],  # 5
    [0.05,0.08,0.34,0.14,0.22,0.10,0.07],  # 6
    [0.05,0.08,0.34,0.14,0.22,0.10,0.07],  # 7
    [0.05,0.08,0.34,0.14,0.22,0.10,0.07],  # 8
    [0.04,0.09,0.09,0.27,0.26,0.10,0.15],  # 9
    [0.04,0.09,0.09,0.27,0.26,0.10,0.15],  # 10
    [0.04,0.09,0.09,0.27,0.26,0.10,0.15],  # 11
    [0.09,0.35,0.09,0.14,0.09,0.14,0.10],  # 12
    [0.09,0.35,0.09,0.14,0.09,0.14,0.10],  # 13
    [0.09,0.35,0.09,0.14,0.09,0.14,0.10],  # 14
    [0.09,0.31,0.05,0.13,0.06,0.26,0.10],  # 15
    [0.09,0.31,0.05,0.13,0.06,0.26,0.10],  # 16
    [0.09,0.31,0.05,0.13,0.06,0.26,0.10],  # 17
    [0.09,0.14,0.09,0.22,0.10,0.26,0.10],  # 18
    [0.09,0.14,0.09,0.22,0.10,0.26,0.10],  # 19
    [0.09,0.14,0.09,0.22,0.10,0.26,0.10],  # 20
    [0.09,0.14,0.09,0.22,0.10,0.26,0.10],  # 21
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],  # 22
    [0.38,0.22,0.04,0.06,0.05,0.13,0.12],  # 23
])
CIRC = CIRC / CIRC.sum(axis=1, keepdims=True)

CAPTIONS = {
    "romantic": ["missing you 💕", "date night ❤️", "us against the world 🌙",
                 "late night thoughts 💭", "forever and always 🥺", "my person ❤️‍🔥"],
    "memes":    ["me on mondays 💀", "this is so accurate 😭", "no thoughts head empty",
                 "living in my era 👑", "it's giving chaos 🤡", "the audacity 😤"],
    "fitness":  ["5am grind 💪", "new PR unlocked 🏋️", "consistency > motivation",
                 "earned this meal 🥗", "rest day? never heard of it", "progress 📈"],
    "tech":     ["just shipped this 🚀", "neural nets are wild 🤖", "side project szn 💻",
                 "the bug was a missing semicolon 😭", "LLMs changed everything", "open source ftw"],
    "news":     ["breaking 🔴", "thread: everything you need to know", "this is huge",
                 "context matters 📰", "fact check ✅", "developing story…"],
    "travel":   ["golden hour ✨", "not all who wander are lost 🗺️", "new city unlocked 🏙️",
                 "local recommendations only 🍜", "passport stamp #47 ✈️", "living slowly 🌿"],
    "study":    ["deep work mode 📚", "24h until deadline 😅", "Pomodoro gang 🍅",
                 "notes > textbooks", "library aesthetic 📖", "grind szn"],
}
CREATORS = ["@alex.v", "@priya_creates", "@jamal.m", "@luna_w", "@dev.seb",
            "@fit.riya", "@nomad.kai", "@study.with.mia", "@techbro.fin", "@cozy.reads"]
EMOJIS = {"romantic":"💕","memes":"😂","fitness":"💪","tech":"💻",
          "news":"📰","travel":"✈️","study":"📚"}

def seed():
    init_db()
    db = SessionLocal()

    if db.query(User).count() > 0:
        print("DB already seeded. Delete data/feedrank.db to reseed.")
        db.close()
        return

    print("Seeding users …")
    usernames = [f"user_{i:03d}" for i in range(50)]
    ct_choices = np.random.choice(list(CHRONOTYPES), 50, p=[0.40,0.40,0.20])
    db_users = []
    for i, (uname, ct) in enumerate(zip(usernames, ct_choices)):
        u = User(id=i, username=uname, chronotype=ct,
                 age=int(np.random.randint(18,35)))
        db.add(u); db_users.append(u)
    db.commit()

    print("Seeding posts …")
    db_posts = []
    for i in range(200):
        cat = CATEGORIES[i % len(CATEGORIES)]
        p = Post(
            id=i, category=cat,
            caption=np.random.choice(CAPTIONS[cat]),
            creator=np.random.choice(CREATORS),
            quality=float(np.random.uniform(0.3,1.0)),
            virality=float(np.random.beta(2,5)),
            image_emoji=EMOJIS[cat],
        )
        db.add(p); db_posts.append(p)
    db.commit()

    print("Seeding 30k interactions …")
    hour_w = np.array([0.8,0.5,0.4,0.3,0.3,0.4,0.6,0.8,1.0,1.1,1.0,1.2,
                       1.5,1.6,1.3,1.2,1.1,1.1,1.3,1.5,1.8,2.0,2.2,1.8])
    hour_w /= hour_w.sum()

    for idx in range(30_000):
        uid  = int(np.random.choice(50))
        pid  = int(np.random.choice(200))
        hour = int(np.random.choice(24, p=hour_w))
        dow  = int(np.random.randint(0,7))
        cat  = db_posts[pid].category
        cat_i = CATEGORIES.index(cat)
        ct   = ct_choices[uid]
        noise = float(np.random.uniform(-0.15,0.15))
        pe   = float(np.clip(
            CIRC[hour, cat_i]*0.55 + db_posts[pid].quality*0.25 +
            db_posts[pid].virality*0.10 + noise, 0.01, 0.99
        ))
        engaged = bool(np.random.random() < pe)
        wt      = float(np.random.exponential(pe*30+5) if engaged else np.random.exponential(3))
        db.add(Interaction(
            user_id=uid, post_id=pid, hour=hour, dow=dow,
            watch_time=round(wt,2),
            liked=bool(np.random.random()<pe*0.6),
            shared=bool(np.random.random()<pe*0.15),
            commented=bool(np.random.random()<pe*0.10),
            engaged=engaged, source="synthetic_seed",
        ))
        if (idx+1) % 5000 == 0:
            db.commit()
            print(f"  {idx+1:,}/30,000")
    db.commit()

    print("Building sleep profiles …")
    for uid in range(50):
        ct = ct_choices[uid]
        info = CHRONOTYPES[ct]
        # Infer peak categories per time bucket from CIRC
        peak_cats = {}
        for bname, bhours in [("late_night",[22,23,0,1,2]),("morning",[6,7,8]),
                               ("noon",[12,13,14]),("afternoon",[15,16,17]),
                               ("evening",[18,19,20])]:
            avg = CIRC[bhours].mean(axis=0)
            peak_cats[bname] = CATEGORIES[int(avg.argmax())]
        db.add(SleepProfile(
            user_id=uid,
            inferred_wake_hour=info["wake"],
            inferred_sleep_hour=info["sleep"],
            chronotype_inferred=ct,
            peak_categories=json.dumps(peak_cats),
        ))
    db.commit()
    db.close()
    print("✅ Seed complete.")

if __name__ == "__main__":
    seed()
