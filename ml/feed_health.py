"""
ml/feed_health.py  —  Upgrades 3 + 4
========================================
Feed Health Dashboard + Multi-Objective Ranking

Upgrade 3 — Feed Health Metrics
  Meta/TikTok don't just track CTR. They track:
  - Diversity Score:    how varied is the content mix?
  - Freshness Score:   are we serving new posts or recycling?
  - Echo Chamber Risk: is the user only seeing one category?
  - Wellbeing Score:   are we serving late-night doom-scroll traps?

Upgrade 4 — Multi-Objective Ranking
  Final Score = λ₁·engagement + λ₂·diversity + λ₃·wellbeing
  Default: 0.55 · engagement + 0.30 · diversity + 0.15 · wellbeing

  This is exactly the problem discussed in:
    Meta FAccT '24 — System-2 Recommenders
    YouTube's Multitask Ranking (Zhao et al., 2019)
"""
import numpy as np
from collections import Counter
from typing import List, Dict
from datetime import datetime, timezone

CATEGORIES = ["romantic","memes","fitness","tech","news","travel","study"]

# Circadian appropriateness: which categories are "healthy" to serve at each hour
# (not engaging bait — things users won't regret watching)
HEALTHY_HOURS = {
    "romantic": [18,19,20,21,22],       # evening romantic ok; 1AM regret trap
    "memes":    list(range(10,22)),      # daytime memes fine
    "fitness":  list(range(5,11)),       # morning fitness appropriate
    "tech":     list(range(8,21)),       # work hours tech fine
    "news":     list(range(6,20)),       # daytime news ok
    "travel":   list(range(8,23)),       # almost anytime
    "study":    list(range(8,22)),       # daytime study ok
}


def diversity_score(feed: List[Dict]) -> float:
    """
    Shannon entropy of category distribution in feed.
    Score 0.0 = all same category (echo chamber)
    Score 1.0 = perfectly balanced across all categories
    """
    cats = [p["category"] for p in feed]
    if not cats: return 0.0
    counts = Counter(cats)
    n      = len(cats)
    k      = len(CATEGORIES)
    probs  = np.array([counts.get(c,0)/n for c in CATEGORIES])
    # Normalised entropy
    eps    = 1e-10
    H      = -np.sum(probs * np.log(probs + eps))
    H_max  = np.log(k)
    return round(float(H / H_max), 3)


def freshness_score(feed: List[Dict], all_post_ids: List[int],
                    all_post_created_at: Dict[int, object] | None = None) -> float:
    """
    What fraction of top-10 posts has the user NOT seen before?
    Higher = fresher feed (less repetition).
    Prefer post creation timestamps. The ID proxy remains for legacy fixtures
    that do not carry timestamps.
    """
    if not feed: return 0.0
    top10 = feed[:10]
    if all_post_created_at and all_post_created_at.values():
        def parse(value):
            if isinstance(value, datetime):
                dt = value
            else:
                try: dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                except (TypeError, ValueError): return None
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
        pool = [parse(value) for value in all_post_created_at.values()]
        pool = [value for value in pool if value is not None]
        ages = []
        for post in top10:
            created = parse(post.get("created_at"))
            if created is not None: ages.append((datetime.now(timezone.utc)-created).total_seconds())
        if pool and ages:
            median_age = float(np.median([(datetime.now(timezone.utc)-value).total_seconds() for value in pool]))
            return round(float(np.mean([age <= median_age for age in ages])), 3)
    top10_ids = [p["id"] for p in top10]
    median_id = np.median(all_post_ids) if all_post_ids else 0
    fresh = sum(1 for pid in top10_ids if pid > median_id)
    return round(fresh / len(top10), 3)


def echo_chamber_risk(feed: List[Dict]) -> float:
    """
    Risk that the feed is creating a filter bubble.
    High risk = top-5 posts are all the same category.
    0.0 = no risk, 1.0 = maximum echo chamber.
    """
    if not feed: return 0.0
    cats = [p["category"] for p in feed[:5]]
    most_common_frac = max(Counter(cats).values()) / len(cats)
    # Subtract baseline (1/7 categories = random)
    risk = (most_common_frac - 1/len(CATEGORIES)) / (1 - 1/len(CATEGORIES))
    return round(float(max(0, risk)), 3)


def wellbeing_score(feed: List[Dict], hour: int) -> float:
    """
    Are we serving content that's appropriate for this hour?
    Penalises serving emotional/regret-prone content late at night.
    """
    if not feed: return 0.0
    scores = []
    for p in feed[:10]:
        appropriate_hours = HEALTHY_HOURS.get(p["category"], list(range(24)))
        scores.append(1.0 if hour in appropriate_hours else 0.0)
    return round(float(np.mean(scores)), 3)


def compute_feed_health(feed: List[Dict], hour: int,
                         all_post_ids: List[int],
                         all_post_created_at: Dict[int, object] | None = None) -> Dict:
    """Compute all health metrics for a feed."""
    div   = diversity_score(feed)
    fresh = freshness_score(feed, all_post_ids, all_post_created_at)
    echo  = echo_chamber_risk(feed)
    well  = wellbeing_score(feed, hour)
    overall = round((div*0.35 + fresh*0.25 + (1-echo)*0.20 + well*0.20), 3)
    return {
        "diversity_score":    div,
        "freshness_score":    fresh,
        "echo_chamber_risk":  echo,
        "wellbeing_score":    well,
        "overall_health":     overall,
        "alerts": _health_alerts(div, echo, well, hour),
    }


def _health_alerts(div, echo, well, hour):
    alerts = []
    if div < 0.40:
        alerts.append({"level":"warn","msg":"Low diversity — feed may feel repetitive"})
    if echo > 0.60:
        alerts.append({"level":"warn","msg":"Echo chamber risk — user may be in a filter bubble"})
    if well < 0.50 and hour in [22,23,0,1,2]:
        alerts.append({"level":"info","msg":"Late-night session — emotional content above threshold"})
    if not alerts:
        alerts.append({"level":"ok","msg":"Feed health looks good"})
    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Objective Ranker
# ─────────────────────────────────────────────────────────────────────────────

class MultiObjectiveRanker:
    """
    Re-ranks the output of the XGBoost ranker using multiple objectives.

    Objectives:
      engagement  — P(click), from XGBoost model score
      diversity   — penalise showing same category twice in top-5
      wellbeing   — penalise circadian-inappropriate content late at night

    Final score = λ₁·engagement + λ₂·diversity_bonus + λ₃·wellbeing_bonus
    
    This is a greedy diversity-aware reranker (Carbonell & Goldstein MMR, 1998)
    adapted with circadian wellbeing signals.
    """

    def __init__(self, lambda_eng=0.55, lambda_div=0.30, lambda_well=0.15):
        self.l_eng  = lambda_eng
        self.l_div  = lambda_div
        self.l_well = lambda_well

    def rerank(self, feed: List[Dict], hour: int) -> List[Dict]:
        """
        Greedy MMR-style reranking.
        At each step, pick the post that maximises:
          score = λ_eng·engagement - λ_div·max_sim(selected) + λ_well·wellbeing
        """
        if not feed: return feed

        selected  = []
        remaining = list(feed)
        cat_counts = Counter()

        while remaining and len(selected) < 20:
            best_score = -1e9
            best_idx   = 0

            for i, p in enumerate(remaining):
                eng_sc   = p.get("score_engage", p.get("score", 0.5))
                # Diversity penalty: how many times this category already in selected
                div_pen  = cat_counts.get(p["category"], 0) / max(1, len(selected))
                # Wellbeing bonus: is this content appropriate for this hour?
                well_bon = 1.0 if hour in HEALTHY_HOURS.get(p["category"],[]) else 0.0

                final = (self.l_eng  * eng_sc
                       - self.l_div  * div_pen
                       + self.l_well * well_bon)

                if final > best_score:
                    best_score = final
                    best_idx   = i

            chosen = remaining.pop(best_idx)
            cat_counts[chosen["category"]] += 1
            # Attach multi-objective score breakdown
            chosen["mo_score"]      = round(best_score, 4)
            chosen["div_penalty"]   = round(cat_counts[chosen["category"]]/max(1,len(selected)+1), 3)
            chosen["well_bonus"]    = 1.0 if hour in HEALTHY_HOURS.get(chosen["category"],[]) else 0.0
            selected.append(chosen)

        return selected

    def score_breakdown(self, post: Dict, hour: int, rank_in_selected: int) -> Dict:
        eng   = post.get("score_engage", 0.5)
        div_p = post.get("div_penalty", 0.0)
        well  = post.get("well_bonus",  0.0)
        return {
            "engagement": round(self.l_eng * eng, 4),
            "diversity":  round(-self.l_div * div_p, 4),
            "wellbeing":  round(self.l_well * well, 4),
            "final":      round(post.get("mo_score", eng), 4),
        }
