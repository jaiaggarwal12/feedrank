"""
ml/llm_explain.py  —  Upgrade 10
===================================
LLM-Generated Natural Language Explanations
--------------------------------------------
Calls the Groq API (llama-3.3-70b-versatile) to generate human-readable
explanations for why a post ranked where it did.

Current (rule-based):
  "High personal affinity for romantic content at this hour  +0.245"

Upgraded (LLM):
  "This post ranks #1 because you consistently engage with romantic
   content between 10 PM and 1 AM — your EMA clock shows a 24.5%
   affinity for this category at this hour, which is 3.2× your
   daytime baseline. The post's quality score (0.83) and its viral
   momentum further boosted it above competing romantic posts."

Also generates:
  - Session summary: "Your current session looks like a late-night
    wind-down. We're serving 60% emotional content, 25% travel, 15% memes."
  - Proactive notice: "In about 2 hours your preferences typically
    shift toward news and tech — we'll start blending those in."
"""
import os
import json
import hashlib
from typing import Dict, List, Optional

# Simple in-memory cache to avoid repeated API calls for same inputs
_CACHE: Dict[str, str] = {}
CACHE_MAX = 500

def _cache_key(data: dict) -> str:
    s = json.dumps(data, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:16]


def _call_groq(prompt: str, max_tokens: int = 200) -> Optional[str]:
    """Call the Groq API — reads GROQ_API_KEY from env, falls back gracefully."""
    try:
        from groq import Groq
        client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
        completion = client.chat.completions.create(
            model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            max_tokens=max_tokens,
            temperature=0.3,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content.strip()
    except Exception:
        return None  # graceful fallback to rule-based


def explain_post_rank(
    post: Dict,
    rank: int,
    hour: int,
    user_chronotype: str,
    ema_affinity: float,
    circ_pop: float,
    score_breakdown: Dict,
    recent_categories: List[str],
) -> str:
    """
    Generate a natural language explanation for why this post ranked here.
    Falls back to rule-based explanation if API unavailable.
    """
    cache_k = _cache_key({
        "cat": post.get("category"), "rank": rank, "hour": hour,
        "ema": round(ema_affinity, 2), "ct": user_chronotype,
    })
    if cache_k in _CACHE:
        return _CACHE[cache_k]

    bucket = ("late night" if hour in [22,23,0,1,2] else
              "morning"    if hour in [5,6,7,8] else
              "midday"     if hour in [12,13,14] else
              "afternoon"  if hour in [15,16,17] else
              "evening"    if hour in [18,19,20,21] else "night")

    # Build structured context
    context = {
        "post_category":  post.get("category","unknown"),
        "post_caption":   post.get("caption",""),
        "rank":           rank,
        "hour":           f"{hour:02d}:00 ({bucket})",
        "user_type":      user_chronotype.replace("_"," "),
        "ema_affinity":   f"{ema_affinity:.3f} ({ema_affinity/0.143:.1f}× baseline)",
        "population_demand": f"{circ_pop:.3f}",
        "content_quality":  f"{post.get('quality',0.5):.2f}",
        "virality":          f"{post.get('virality',0.1):.2f}",
        "recent_session":   ", ".join(recent_categories[-5:]) if recent_categories else "none",
        "multitask_scores": score_breakdown if score_breakdown else {},
    }

    prompt = f"""You are an AI explaining why a social media post ranked #{rank} in a user's feed.
Be concise (2-3 sentences max), specific, and conversational. Use the data provided.

Post: "{context['post_caption']}" (category: {context['post_category']})
Time: {context['hour']}
User type: {context['user_type']}
Circadian affinity for {context['post_category']} at this hour: {context['ema_affinity']} (personalised)
Population demand: {context['population_demand']}
Content quality: {context['content_quality']}, Virality: {context['virality']}
Recent session categories: {context['recent_session']}
Multi-task scores: {json.dumps(context['multitask_scores'], indent=None)}

Write a 2-3 sentence natural language explanation of why this post ranked #{rank}. 
Be specific about the time-of-day and user behaviour patterns. No bullet points."""

    result = _call_groq(prompt, max_tokens=150)
    if result:
        if len(_CACHE) >= CACHE_MAX:
            oldest = next(iter(_CACHE))
            del _CACHE[oldest]
        _CACHE[cache_k] = result
        return result

    # ── Fallback: rule-based explanation ─────────────────────────────────────
    reasons = []
    if ema_affinity > 0.20:
        reasons.append(f"you consistently engage with {post.get('category')} content at {bucket}")
    if circ_pop > 0.18:
        reasons.append(f"this category is in high demand across all users right now")
    if post.get("quality", 0) > 0.75:
        reasons.append("the creator's content quality score is in the top quartile")
    if post.get("virality", 0) > 0.40:
        reasons.append("this post is currently trending")
    if not reasons:
        reasons.append(f"a combination of content quality and your {bucket} preferences")
    return f"Ranked #{rank} because {'; '.join(reasons[:2])}."


def session_summary(
    hour: int,
    feed: List[Dict],
    user_chronotype: str,
    top_ema_categories: List[str],
) -> str:
    """Generate a brief session context summary."""
    cache_k = _cache_key({"h": hour, "cats": top_ema_categories[:3], "ct": user_chronotype})
    if cache_k in _CACHE:
        return _CACHE[cache_k]

    from collections import Counter
    cat_dist = Counter(p.get("category","?") for p in feed[:10])
    top_cats = [f"{k} ({v*10}%)" for k,v in cat_dist.most_common(3)]
    bucket   = ("late night" if hour in [22,23,0,1,2] else
                "morning" if hour in [5,6,7,8] else "daytime")

    prompt = f"""In 1 sentence, summarise this user's current feed session.
Time: {hour:02d}:00 ({bucket}), User: {user_chronotype.replace('_',' ')}
Top content in feed: {', '.join(top_cats)}
Personal peak categories: {', '.join(top_ema_categories[:3])}
Write 1 friendly sentence about what kind of session this is. No preamble."""

    result = _call_groq(prompt, max_tokens=60)
    if result:
        _CACHE[cache_k] = result
        return result

    return f"A {bucket} session — your feed is weighted toward {top_cats[0] if top_cats else 'mixed'} content."


def proactive_notice(
    user_id: int,
    hour: int,
    hours_until_transition: float,
    upcoming_category: str,
) -> Optional[str]:
    """Generate a proactive notice about upcoming preference shift."""
    if hours_until_transition > 3:
        return None
    cache_k = _cache_key({"uid": user_id, "h": hour, "next": upcoming_category})
    if cache_k in _CACHE:
        return _CACHE[cache_k]

    h_str = f"{hours_until_transition:.0f} hour{'s' if hours_until_transition != 1 else ''}"
    prompt = f"""Write a single, friendly 1-sentence notification for a social media app.
The user's content preferences are about to shift.
Current time: {hour:02d}:00. In about {h_str}, they'll want more {upcoming_category} content.
Be natural and brief. No preamble."""

    result = _call_groq(prompt, max_tokens=50)
    if result:
        _CACHE[cache_k] = result
        return result
    return f"In ~{h_str} your feed will shift toward {upcoming_category} — we'll blend it in gradually."
