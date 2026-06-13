"""
ml/event_pipeline.py  —  Upgrade 8
======================================
Kafka-Style Event Pipeline (in-memory / Redis Streams compatible)

Simulates the real-time event processing pipeline used at Meta/ByteDance:
  User Event  →  Event Queue  →  Feature Store  →  EMA Update  →  Ranking

In production: Apache Kafka + Flink + Redis
Here:          Python Queue + threading + in-memory dict (same interface)

The architecture is designed so that replacing the in-memory queue
with Redis Streams or Kafka requires only changing the backend of
EventQueue.publish() and EventQueue.consume().

Events:
  "like"      → high signal, weight=3
  "share"     → highest signal, weight=5
  "comment"   → high signal, weight=4
  "watch_3s"  → weak signal, weight=0.5
  "watch_10s" → medium signal, weight=1
  "watch_30s" → strong signal, weight=2
  "skip"      → negative signal, weight=-0.5
"""
import queue, threading, time, json
from collections import deque
from datetime import datetime
from typing import Callable, Dict, List, Optional
import numpy as np

EVENT_WEIGHTS = {
    "like":      3.0,
    "share":     5.0,
    "comment":   4.0,
    "watch_30s": 2.0,
    "watch_10s": 1.0,
    "watch_3s":  0.5,
    "skip":     -0.5,
    "impression":0.1,
}


class Event:
    def __init__(self, event_type: str, user_id: int, post_id: int,
                 category: str, hour: int, meta: dict = None):
        self.event_type = event_type
        self.user_id    = user_id
        self.post_id    = post_id
        self.category   = category
        self.hour       = hour
        self.meta       = meta or {}
        self.timestamp  = datetime.utcnow().isoformat()
        self.weight     = EVENT_WEIGHTS.get(event_type, 1.0)


class FeatureStore:
    """
    In-memory feature store (Redis-compatible interface).
    Stores latest user and post features for low-latency serving.
    
    In production: Redis Hash per user_id / post_id
    """
    def __init__(self):
        self._user_features: Dict[int, Dict]  = {}
        self._post_features: Dict[int, Dict]  = {}
        self._event_log: deque                = deque(maxlen=10_000)

    def set_user(self, user_id: int, features: Dict):
        self._user_features[user_id] = {**features, "updated_at": datetime.utcnow().isoformat()}

    def get_user(self, user_id: int) -> Optional[Dict]:
        return self._user_features.get(user_id)

    def set_post(self, post_id: int, features: Dict):
        self._post_features[post_id] = features

    def get_post(self, post_id: int) -> Optional[Dict]:
        return self._post_features.get(post_id)

    def log_event(self, event: Event):
        self._event_log.append({
            "type": event.event_type, "user_id": event.user_id,
            "post_id": event.post_id, "category": event.category,
            "hour": event.hour, "weight": event.weight,
            "ts": event.timestamp,
        })

    def recent_events(self, n: int = 20) -> List[Dict]:
        return list(self._event_log)[-n:][::-1]

    def user_stats(self, user_id: int) -> Dict:
        events = [e for e in self._event_log if e["user_id"] == user_id]
        if not events:
            return {"total_events": 0}
        by_type = {}
        for e in events:
            by_type[e["type"]] = by_type.get(e["type"], 0) + 1
        return {"total_events": len(events), "by_type": by_type,
                "last_event": events[-1]["ts"]}

    def stats(self) -> Dict:
        return {
            "total_events": len(self._event_log),
            "users_tracked": len(self._user_features),
            "posts_tracked": len(self._post_features),
        }


class EventPipeline:
    """
    Event processing pipeline.

    publish(event)  →  queue
    worker thread  →  consume  →  process  →  update EMA clock + feature store

    Processing steps per event:
      1. Update EMA circadian clock (online learning)
      2. Update feature store (for next ranking request)
      3. Trigger re-rank if engagement signal is strong enough
    """

    def __init__(self, ema_clock=None):
        self._queue      = queue.Queue(maxsize=50_000)
        self._store      = FeatureStore()
        self._clock      = ema_clock          # injected EMACircadianClock
        self._running    = False
        self._thread     = None
        self._processed  = 0
        self._callbacks: List[Callable] = []

    def set_clock(self, clock):
        self._clock = clock

    def publish(self, event: Event):
        """Push event to queue. Non-blocking — drops if queue full."""
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            pass  # in production: send to dead-letter queue

    def publish_dict(self, event_type: str, user_id: int, post_id: int,
                     category: str, hour: int, **meta):
        self.publish(Event(event_type, user_id, post_id, category, hour, meta))

    def _process(self, event: Event):
        """Core processing logic — called by worker thread."""
        # 1. Online EMA update
        if self._clock and event.weight > 0:
            engaged = event.weight >= 1.0
            self._clock.update(event.user_id, event.hour,
                               event.category, engaged)

        # 2. Feature store update
        self._store.log_event(event)
        u_feat = self._store.get_user(event.user_id) or {}
        u_feat["last_event"]    = event.event_type
        u_feat["last_hour"]     = event.hour
        u_feat["last_category"] = event.category
        u_feat["total_events"]  = u_feat.get("total_events", 0) + 1
        self._store.set_user(event.user_id, u_feat)

        # 3. Callbacks (e.g. dashboard refresh)
        for cb in self._callbacks:
            try: cb(event)
            except Exception: pass

        self._processed += 1

    def _worker(self):
        while self._running:
            try:
                event = self._queue.get(timeout=0.1)
                self._process(event)
                self._queue.task_done()
            except queue.Empty:
                continue

    def start(self):
        if self._running: return
        self._running = True
        self._thread  = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def on_event(self, callback: Callable):
        self._callbacks.append(callback)

    @property
    def store(self) -> FeatureStore:
        return self._store

    def pipeline_stats(self) -> Dict:
        return {
            "queue_size":   self._queue.qsize(),
            "processed":    self._processed,
            "running":      self._running,
            "feature_store": self._store.stats(),
        }


# Singleton
_pipeline: Optional[EventPipeline] = None

def get_pipeline() -> EventPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = EventPipeline()
        _pipeline.start()
    return _pipeline
