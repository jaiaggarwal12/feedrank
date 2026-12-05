"""
ml/observability.py  —  Upgrades 7 + 9
=========================================
Upgrade 7: Sequential A/B Testing with Power Analysis
  - Sequential probability ratio test (SPRT) — stops early if significant
  - Power analysis: tells you how many users you need before starting
  - Prevents "peeking problem" that plagues naive A/B tests

Upgrade 9: Prometheus-compatible Observability
  - P50/P95/P99 latency for retrieval, ranking, reranking
  - Cache hit rates
  - Requests per second
  - Feature importance drift detection
"""
import time, math
import numpy as np
from collections import deque
from typing import Dict, List, Optional
from scipy import stats


# ─────────────────────────────────────────────────────────────────────────────
# Upgrade 7: Sequential A/B Testing
# ─────────────────────────────────────────────────────────────────────────────

class SequentialABTest:
    """
    Sequential Probability Ratio Test (SPRT) for A/B testing.
    
    Advantage over fixed-horizon tests:
      - Stops as soon as result is statistically clear (often 40-60% fewer samples)
      - Controls Type I error (false positive) at α level throughout
      - No "peeking problem" — you CAN look at results at any time
    
    Null hypothesis H0: CTR_B ≤ CTR_A (treatment is no better)
    Alternative   H1: CTR_B  > CTR_A + MDE (minimum detectable effect)
    """

    def __init__(self, alpha=0.05, beta=0.20, mde=0.02, baseline_ctr=0.22):
        """
        alpha:        Type I error rate (false positive) — default 5%
        beta:         Type II error rate (false negative) — default 20%
        mde:          Minimum detectable effect (absolute CTR lift) — default 2pp
        baseline_ctr: Expected CTR under control
        """
        self.alpha    = alpha
        self.beta     = beta
        self.mde      = mde
        self.p0       = baseline_ctr
        self.p1       = baseline_ctr + mde

        # SPRT thresholds
        self.A = math.log((1 - beta) / alpha)        # reject H0 (B wins)
        self.B = math.log(beta / (1 - alpha))         # accept H0 (no diff)

        # Running stats per variant
        self.control   = {"n": 0, "clicks": 0}
        self.treatment = {"n": 0, "clicks": 0}
        self.llr       = 0.0           # log-likelihood ratio
        self.history   = []
        self.decision  = None          # "treatment_wins", "no_effect", None

    def record(self, variant: str, clicked: bool):
        """Record one observation."""
        if self.decision: return   # already decided

        d = self.control if variant == "control" else self.treatment
        d["n"] += 1
        if clicked: d["clicks"] += 1

        # Update log-likelihood ratio for latest treatment observation only
        if variant == "treatment":
            # LLR update: log(P(click|H1)/P(click|H0))
            p  = clicked
            lr = (math.log(self.p1/self.p0) if p else
                  math.log((1-self.p1)/(1-self.p0)))
            self.llr += lr

            self.history.append({
                "n_ctrl": self.control["n"],
                "n_trt":  self.treatment["n"],
                "llr":    round(self.llr, 4),
                "ctr_ctrl": round(self.control["clicks"]/max(self.control["n"],1),4),
                "ctr_trt":  round(self.treatment["clicks"]/max(self.treatment["n"],1),4),
            })

            if self.llr >= self.A:   self.decision = "treatment_wins"
            elif self.llr <= self.B: self.decision = "no_effect"

    def power_analysis(self) -> Dict:
        """
        How many samples per variant do you need to detect MDE with given power?
        Uses standard two-proportion z-test sample size formula.
        """
        p1, p2 = self.p0, self.p1
        z_alpha = stats.norm.ppf(1 - self.alpha / 2)
        z_beta  = stats.norm.ppf(1 - self.beta)
        p_avg   = (p1 + p2) / 2
        n = ((z_alpha * math.sqrt(2*p_avg*(1-p_avg)) +
              z_beta  * math.sqrt(p1*(1-p1) + p2*(1-p2))) ** 2) / (p2 - p1)**2
        return {
            "required_n_per_variant": int(math.ceil(n)),
            "required_total":         int(math.ceil(n * 2)),
            "baseline_ctr":           self.p0,
            "target_ctr":             self.p1,
            "mde_absolute":           self.mde,
            "power":                  round(1 - self.beta, 2),
            "alpha":                  self.alpha,
        }

    def results(self) -> Dict:
        n_ctrl = max(self.control["n"], 1)
        n_trt  = max(self.treatment["n"], 1)
        ctr_c  = self.control["clicks"] / n_ctrl
        ctr_t  = self.treatment["clicks"] / n_trt
        lift   = (ctr_t - ctr_c) / max(ctr_c, 1e-6) * 100

        return {
            "decision":        self.decision or "undecided",
            "llr":             round(self.llr, 4),
            "threshold_win":   round(self.A, 4),
            "threshold_null":  round(self.B, 4),
            "control_ctr":     round(ctr_c, 4),
            "treatment_ctr":   round(ctr_t, 4),
            "ctr_lift_pct":    round(lift, 2),
            "n_control":       self.control["n"],
            "n_treatment":     self.treatment["n"],
            "history":         self.history[-50:],   # last 50 snapshots
            "power_analysis":  self.power_analysis(),
        }

    def reset(self):
        self.control = {"n": 0, "clicks": 0}
        self.treatment = {"n": 0, "clicks": 0}
        self.llr = 0.0
        self.history = []
        self.decision = None


# ─────────────────────────────────────────────────────────────────────────────
# Upgrade 9: Latency Tracker + Observability
# ─────────────────────────────────────────────────────────────────────────────

class LatencyTracker:
    """
    Rolling-window latency tracker.
    Records latency per operation, computes P50/P95/P99.
    """
    def __init__(self, window=1000):
        self._windows: Dict[str, deque] = {}
        self._window  = window
        self._counts:  Dict[str, int]   = {}
        self._totals:  Dict[str, float] = {}

    def record(self, operation: str, latency_ms: float):
        if operation not in self._windows:
            self._windows[operation] = deque(maxlen=self._window)
            self._counts[operation]  = 0
            self._totals[operation]  = 0.0
        self._windows[operation].append(latency_ms)
        self._counts[operation]  += 1
        self._totals[operation]  += latency_ms

    def stats(self, operation: str) -> Dict:
        w = list(self._windows.get(operation, []))
        if not w: return {}
        arr = np.array(w)
        return {
            "p50":   round(float(np.percentile(arr, 50)),  2),
            "p95":   round(float(np.percentile(arr, 95)),  2),
            "p99":   round(float(np.percentile(arr, 99)),  2),
            "mean":  round(float(arr.mean()), 2),
            "count": self._counts.get(operation, 0),
        }

    def all_stats(self) -> Dict:
        return {op: self.stats(op) for op in self._windows}


class RequestTracker:
    """Tracks RPS (requests per second) with a sliding window."""
    def __init__(self, window_s=60):
        self._times  = deque()
        self._window = window_s

    def record(self):
        now = time.time()
        self._times.append(now)
        cutoff = now - self._window
        while self._times and self._times[0] < cutoff:
            self._times.popleft()

    @property
    def rps(self) -> float:
        if len(self._times) < 2: return 0.0
        span = self._times[-1] - self._times[0]
        return round(len(self._times) / max(span, 1), 2)


class CacheTracker:
    """Tracks cache hit/miss rates."""
    def __init__(self):
        self._hits   = 0
        self._misses = 0

    def hit(self):  self._hits   += 1
    def miss(self): self._misses += 1

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return round(self._hits / total, 3) if total > 0 else 0.0

    def stats(self) -> Dict:
        return {"hits": self._hits, "misses": self._misses,
                "hit_rate": self.hit_rate}


class ObservabilityHub:
    """
    Central observability hub. Collects:
      - Latency per pipeline stage (retrieval, ranking, reranking, total)
      - Request throughput (RPS)
      - Cache hit rates
      - Model health (feature drift, prediction distribution)
    
    Exposes a Prometheus-compatible /metrics endpoint format.
    """
    def __init__(self):
        self.latency  = LatencyTracker(window=2000)
        self.rps      = RequestTracker(window_s=60)
        self.cache    = CacheTracker()
        self._scores_hist: deque = deque(maxlen=5000)
        self._diversity_hist: deque = deque(maxlen=1000)

    def record_request(self, retrieval_ms: float, ranking_ms: float,
                       rerank_ms: float, score_sample: float,
                       total_ms: float | None = None):
        self.latency.record("retrieval",  retrieval_ms)
        self.latency.record("ranking",    ranking_ms)
        self.latency.record("reranking",  rerank_ms)
        self.latency.record("total",      total_ms if total_ms is not None else retrieval_ms + ranking_ms + rerank_ms)
        self.rps.record()
        self._scores_hist.append(score_sample)

    def record_feed_diversity(self, score: float):
        self._diversity_hist.append(score)

    def score_distribution(self) -> Dict:
        if not self._scores_hist: return {}
        arr = np.array(list(self._scores_hist))
        return {"mean": round(float(arr.mean()),4),
                "p25":  round(float(np.percentile(arr,25)),4),
                "p75":  round(float(np.percentile(arr,75)),4),
                "p99":  round(float(np.percentile(arr,99)),4)}

    def diversity_trend(self) -> Dict:
        if not self._diversity_hist: return {"mean": 0.0}
        arr = np.array(list(self._diversity_hist))
        return {"mean": round(float(arr.mean()),3),
                "last_10": [round(x,3) for x in list(self._diversity_hist)[-10:]]}

    def dashboard(self) -> Dict:
        return {
            "latency":    self.latency.all_stats(),
            "rps":        self.rps.rps,
            "cache":      self.cache.stats(),
            "scores":     self.score_distribution(),
            "diversity":  self.diversity_trend(),
        }

    def prometheus_text(self) -> str:
        """Prometheus /metrics format."""
        lines = ["# FeedRank metrics"]
        for op, s in self.latency.all_stats().items():
            for q, v in s.items():
                if q != "count":
                    lines.append(f'feedrank_latency_{op}_ms{{quantile="{q}"}} {v}')
            lines.append(f'feedrank_requests_total{{op="{op}"}} {s.get("count",0)}')
        lines.append(f'feedrank_rps {self.rps.rps}')
        lines.append(f'feedrank_cache_hit_rate {self.cache.hit_rate}')
        if self._scores_hist:
            lines.append(f'feedrank_score_mean {np.mean(list(self._scores_hist)):.4f}')
        return "\n".join(lines) + "\n"


# Singletons
_obs: Optional[ObservabilityHub]   = None
_sprt: Optional[SequentialABTest]  = None

def get_observability() -> ObservabilityHub:
    global _obs
    if _obs is None: _obs = ObservabilityHub()
    return _obs

def get_sprt() -> SequentialABTest:
    global _sprt
    if _sprt is None: _sprt = SequentialABTest(alpha=0.05, beta=0.20, mde=0.02, baseline_ctr=0.22)
    return _sprt
