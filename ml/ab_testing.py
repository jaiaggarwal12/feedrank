"""
ml/ab_testing.py  —  Upgrade 6
==================================
A/B Testing Framework

Simulates the experimentation infrastructure used at Meta, Google, Netflix.

Two variants:
  Control (A):  Baseline XGBoost — no temporal features
  Treatment (B): Full circadian ranker — EMA clock + time features + multi-objective

Traffic split: deterministic per user_id (consistent assignment).
Metrics tracked per variant:
  - CTR (Click-Through Rate)
  - Average watch time
  - Session engagement rate
  - Feed diversity score

Statistical significance via two-proportion z-test.
"""
import numpy as np
from collections import defaultdict
from scipy import stats
from typing import Dict, List, Optional
import json, os
from datetime import datetime

VARIANTS = {
    "control":   {"name": "Base multi-task ranker", "color": "#6c63ff", "traffic": 0.50},
    "treatment": {"name": "Ranker + circadian blend", "color": "#4ecdc4", "traffic": 0.50},
}

METRICS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "ab_metrics.json"
)


class ABTestFramework:
    """
    Deterministic traffic assignment + metric collection for A/B testing.

    Assignment: variant = "control" if hash(user_id) % 2 == 0 else "treatment"
    This guarantees the same user always gets the same experience.
    """

    def __init__(self):
        self.metrics = self._load()
        self.start_time = datetime.utcnow().isoformat()

    def _load(self) -> Dict:
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH) as f:
                return json.load(f)
        return self._empty_metrics()

    def _empty_metrics(self) -> Dict:
        return {v: {
            "impressions": 0,
            "clicks":      0,
            "watch_time":  0.0,
            "sessions":    0,
            "engaged_sessions": 0,
            "diversity_sum": 0.0,
            "wellbeing_sum": 0.0,
        } for v in VARIANTS}

    def save(self):
        os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
        with open(METRICS_PATH, "w") as f:
            json.dump(self.metrics, f, indent=2)

    def assign(self, user_id: int) -> str:
        """Deterministic variant assignment based on user_id."""
        return "control" if user_id % 2 == 0 else "treatment"

    def record_impression(self, user_id: int, feed: List[Dict],
                           diversity: float, wellbeing: float,
                           variant: Optional[str] = None):
        v = variant if variant in VARIANTS else self.assign(user_id)
        self.metrics[v]["impressions"] += len(feed)
        self.metrics[v]["sessions"]    += 1
        self.metrics[v]["diversity_sum"] += diversity
        self.metrics[v]["wellbeing_sum"] += wellbeing
        self.save()

    def record_interaction(self, user_id: int, engaged: bool, watch_time: float,
                           variant: Optional[str] = None):
        v = variant if variant in VARIANTS else self.assign(user_id)
        if engaged:
            self.metrics[v]["clicks"]    += 1
            self.metrics[v]["watch_time"] += watch_time
            self.metrics[v]["engaged_sessions"] += 1
        self.save()

    def get_results(self) -> Dict:
        results = {}
        for v, m in self.metrics.items():
            imp  = max(m["impressions"], 1)
            sess = max(m["sessions"], 1)
            results[v] = {
                "variant":         VARIANTS[v]["name"],
                "color":           VARIANTS[v]["color"],
                "impressions":     m["impressions"],
                "sessions":        m["sessions"],
                "ctr":             round(m["clicks"] / imp, 4),
                "avg_watch_time":  round(m["watch_time"] / max(m["clicks"],1), 2),
                "engagement_rate": round(m["engaged_sessions"] / sess, 4),
                "avg_diversity":   round(m["diversity_sum"] / sess, 3),
                "avg_wellbeing":   round(m["wellbeing_sum"] / sess, 3),
            }

        # Statistical significance: CTR lift
        sig = self._significance(
            results["control"]["ctr"],   self.metrics["control"]["impressions"],
            results["treatment"]["ctr"], self.metrics["treatment"]["impressions"],
        )
        # Compute lifts
        ctrl = results["control"]
        trt  = results["treatment"]
        lifts = {}
        for metric in ["ctr","engagement_rate","avg_watch_time","avg_diversity","avg_wellbeing"]:
            base = ctrl[metric]
            lift = ((trt[metric] - base) / max(base, 1e-6)) * 100
            lifts[metric] = round(lift, 2)

        return {
            "variants":    results,
            "lifts":       lifts,
            "significance": sig,
            "data_source": "local_demo_telemetry",
            "causal_claim_supported": False,
            "data_notice": (
                "Local demo counters may include generated interactions from /api/simulate; "
                "they do not establish product impact or causal lift."
            ),
            "total_users_in_test": self.metrics["control"]["sessions"] + self.metrics["treatment"]["sessions"],
        }

    def _significance(self, p1, n1, p2, n2) -> Dict:
        if n1 < 10 or n2 < 10:
            return {"p_value": 1.0, "significant": False, "confidence": "Need more data"}
        # Two-proportion z-test
        p_pool = (p1*n1 + p2*n2) / (n1 + n2)
        se     = np.sqrt(p_pool * (1-p_pool) * (1/n1 + 1/n2))
        if se < 1e-10:
            return {"p_value": 1.0, "significant": False, "confidence": "No variance"}
        z      = (p2 - p1) / se
        p_val  = float(2 * (1 - stats.norm.cdf(abs(z))))
        return {
            "z_score":    round(z, 3),
            "p_value":    round(p_val, 4),
            "significant": p_val < 0.05,
            "confidence":  "95%" if p_val < 0.05 else "Not significant",
            "ctr_lift_pct": round((p2-p1)/max(p1,1e-6)*100, 2),
        }

    def reset(self):
        self.metrics = self._empty_metrics()
        self.save()

    def simulate_baseline_data(self, n_users=50, n_rounds=20):
        """
        Pre-populate A/B metrics with synthetic data so the dashboard
        shows realistic numbers from the start.
        Control gets baseline CTR (~22%), Treatment gets circadian CTR (~28%).
        """
        rng = np.random.default_rng(42)
        for uid in range(n_users):
            v = self.assign(uid)
            # Treatment has higher CTR due to circadian awareness
            base_ctr = 0.22 if v == "control" else 0.28
            div_base = 0.55 if v == "control" else 0.72
            well_base= 0.60 if v == "control" else 0.78

            for _ in range(n_rounds):
                n_posts = 20
                self.metrics[v]["impressions"] += n_posts
                self.metrics[v]["sessions"]    += 1
                self.metrics[v]["diversity_sum"] += float(rng.normal(div_base, 0.05))
                self.metrics[v]["wellbeing_sum"] += float(rng.normal(well_base, 0.05))
                for _ in range(n_posts):
                    if rng.random() < base_ctr:
                        self.metrics[v]["clicks"]    += 1
                        self.metrics[v]["watch_time"] += float(rng.exponential(18))
                        self.metrics[v]["engaged_sessions"] += 1
        self.save()


_ab: Optional[ABTestFramework] = None

def get_ab_framework() -> ABTestFramework:
    global _ab
    if _ab is None:
        _ab = ABTestFramework()
    return _ab
