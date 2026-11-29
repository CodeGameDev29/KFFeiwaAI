"""


WHAT AN EPISODE IS. At a chat's idle boundary - the same moment the facts are extracted - the
writer asks the extraction model for ONE short record of the WHOLE chat (its last
`episode_max_turns` turns, read from the queue): a title, a summary of what was discussed and
concluded, the decisions the user reached, the questions left open, and a few topics. It is
stored in its own collection `feiwa_episodes`:

* PRIVATE PER USER - every read is filtered on `user_id`, like memory; there is no shared
  episode and `anonymous` reads nothing;
* REDACTED - credential shapes masked (`redact.py`) in every field, and a label the user has
  withdrawn is never written back through a summary;
* GATED - written only by the worker, which runs only while the write path is open
  (`backup_restore_verified`), and only while `episodes_enabled`;
* ONE CURRENT EPISODE PER CHAT - the next boundary of the same chat writes a new one and CLOSES
  the old (`valid_to`, `superseded_by`); nothing is deleted.


RECALL NEVER CALLS A MODEL (the same rule as `recall.py`): a user's current episodes, other than
the chat being answered, are scrolled (up to `episode_recall_scan`, newest first) or, past that,
searched by vector; then reranked against the turn with the encoders' reranker. The FILTER
decides whether to inject: always on a turn that asks about the past, otherwise only above a
high score.
"""
from __future__ import annotations

import json
import re
import time
import uuid

try:  # started as `uvicorn memory.main:app --app-dir box2` (run_memory.ps1)
    from memory import redact as redact_mod
    from memory import retract as retract_mod
    from memory import store as store_mod
    from memory.graph import now_iso
    from memory.localtime import DEFAULT_TIMEZONE, local_date
except ImportError:  # started from inside box2/memory
    import redact as redact_mod
    import retract as retract_mod
    import store as store_mod
    from graph import now_iso
    from localtime import DEFAULT_TIMEZONE, local_date

#: What `/health` reports as `write_path.episodes.prompt` - the post-restart check.
EPISODE_PROMPT_RULES = "episode 1-8: title, summary, decisions, open questions, topics (2026-09-24)"

MAX_TITLE = 80
MAX_SUMMARY = 700
MAX_ITEM = 200
MAX_DECISIONS = 5
MAX_OPEN = 3
MAX_TOPICS = 6

EPISODE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "topics": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "summary", "decisions", "open_questions", "topics"],
    "additionalProperties": False,
}

EPISODE_SYSTEM_PROMPT = """\
You write a short record of one finished conversation between a user and an assistant, so that \
a LATER conversation can recall what happened in this one when the user asks about it ("what \
did we decide about the database?", "the chat where we planned the trip").

RULES.
1. `title`: three to eight words naming what the conversation was ABOUT - "Choosing a database \
for the tool-lending app", not "Conversation with the user" and not a question.
2. `summary`: one to three sentences in the third person - "The user ..." - saying what they \
asked for, what was discussed and what was concluded. Keep every specific the USER gave or \
agreed to: names, numbers, places, the options weighed.
3. `decisions`: each thing the USER decided or agreed to, as one short sentence in their terms - \
"Use SQLite for the first release and move to Postgres once there are real users." A \
suggestion the assistant made that the user did not take up is NOT a decision. Empty when \
nothing was decided.
4. `open_questions`: at most three things the user asked that were left unresolved. Empty when \
none.
5. `topics`: two to five short keywords.
6. Say only what the conversation says. Never invent a detail, a date or an outcome.
7. Never copy a password, key, token or other credential into any field.
8. Output JSON only, exactly this shape, compact, no commentary:
{"title":"...","summary":"...","decisions":["..."],"open_questions":["..."],"topics":["..."]}\
"""


def _clip(text, limit: int) -> str:
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    cut = s[:limit]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit // 2 else cut).rstrip(" ,;:-") + "…"


def render_chat(turns: list[dict], max_chars: int = 12000,
                assistant_chars: int = 900) -> str:
    """The chat as the episode call sees it: numbered user and assistant turns,
    each answer cut to `assistant_chars`, the OLDEST turns dropped first until
    the whole fits `max_chars`."""
    lines = []
    for i, t in enumerate(turns, 1):
        user = " ".join(str(t.get("user") or "").split())
        answer = _clip(t.get("assistant") or "", assistant_chars)
        block = f"[{i}] user: {user}" + (f"\n[{i}] assistant: {answer}" if answer else "")
        lines.append(block)
    while len(lines) > 1 and sum(len(x) + 1 for x in lines) > max_chars:
        lines.pop(0)
    text = "\n".join(lines)
    return text[-max_chars:] if len(text) > max_chars else text


def build_episode_messages(turns: list[dict], max_chars: int = 12000,
                           assistant_chars: int = 900) -> list[dict]:
    return [
        {"role": "system", "content": EPISODE_SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"CONVERSATION ({len(turns)} turn{'' if len(turns) == 1 else 's'}):\n"
            f"{render_chat(turns, max_chars, assistant_chars)}\n\n"
            "Write the record of this conversation.")},
    ]


def parse_episode(content: str) -> dict | None:
    """The model's answer as a clean episode, or None when it is not one."""
    try:
        data = json.loads(content or "")
    except (TypeError, ValueError):
        start, end = (content or "").find("{"), (content or "").rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(content[start:end + 1])
        except ValueError:
            return None
    if not isinstance(data, dict):
        return None
    title = _clip(data.get("title"), MAX_TITLE)
    summary = _clip(data.get("summary"), MAX_SUMMARY)
    if not title or not summary:
        return None

    def items(key, n, limit):
        raw = data.get(key) if isinstance(data.get(key), list) else []
        out = []
        for x in raw:
            x = _clip(x, limit)
            if x and x not in out:
                out.append(x)
        return out[:n]

    return {"title": title, "summary": summary,
            "decisions": items("decisions", MAX_DECISIONS, MAX_ITEM),
            "open_questions": items("open_questions", MAX_OPEN, MAX_ITEM),
            "topics": items("topics", MAX_TOPICS, 40)}


def clean_episode(episode: dict, labels: list | None = None) -> tuple[dict, dict]:
    """Credential shapes masked in every field, and anything carrying a label
    the user has WITHDRAWN left out: a list item is dropped; a title or summary
    that carries one has that label masked. Returns (episode, report)."""
    report = {"secrets": 0, "withdrawn": 0}
    out = {}
    for key in ("title", "summary"):
        text, found = redact_mod.redact(episode.get(key) or "")
        report["secrets"] += redact_mod.count(found)
        if labels and retract_mod.text_carries_label(text, labels):
            report["withdrawn"] += 1
            for label in labels:
                token = str(label or "").strip()
                if token:
                    text = _mask_word(text, token)
        out[key] = text
    for key in ("decisions", "open_questions", "topics"):
        kept = []
        for item in episode.get(key) or []:
            text, found = redact_mod.redact(item)
            report["secrets"] += redact_mod.count(found)
            if labels and retract_mod.text_carries_label(text, labels):
                report["withdrawn"] += 1
                continue
            kept.append(text)
        out[key] = kept
    return out, report


def _mask_word(text: str, token: str) -> str:
    import re
    return re.sub(r"(?i)(?<![0-9A-Za-z])" + re.escape(token) + r"(?![0-9A-Za-z])",
                  "[withdrawn]", text)


#   * "forget everything about me, confirmed" (`close_user_episodes`): every
#     current episode of the user, with every fact - the products' clear-all;
#   * the chat it summarises was DELETED in Open WebUI (`close_chat_episodes`):
#     the filter checks each recalled episode's chat and asks for this - the
#     products' way of making a past conversation stop shaping answers.
#
# Closed, never deleted: `valid_to`, `closed_because`; recall reads current
# episodes only. A deleted chat's FACTS are never touched here - "Deleting a chat
# doesn't erase its memories; you must delete the memory itself" (OpenAI) - and
# a withdrawn label is still kept out of what a recall returns (`admitted` below)
# and out of an episode written LATER (`clean_episode`).
EPISODE_ALL = "*"


def _epoch(stamp) -> float:
    """An RFC3339 stamp as epoch seconds; +inf when it cannot be read (so a point
    with no readable start is never inside a late clear's cutoff)."""
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return float("inf")


async def _close(cfg, store, points: list, user_id: str, now: str, why: str) -> list:
    closing = {"valid_to": now, "closed_at": now, "closed_because": why}
    if why == "forget_everything":
        closing.update({"retracted": True, "retracted_at": now, "retracted_by": user_id})
    done = []
    for p in points:
        payload = p.get("payload") or {}
        if payload.get("user_id") != user_id or payload.get("valid_to"):
            continue
        await store.set_payload(cfg.collection_episodes, [p.get("id")], closing)
        done.append(str(p.get("id")))
    return done


async def close_user_episodes(cfg, store, counters: dict | None = None, *,
                              user_id: str, now: str | None = None,
                              before: float | None = None) -> dict:
    """"forget everything about me, confirmed": every CURRENT episode of this
    user closed. Returns `{"closed": [ids], "count": N}`.

    `before` (a clear that arrived late): an epoch - only episodes whose `valid_from` is at or before it
    are closed, so a conversation had after the click survives it. The chat's own
    "forget everything ... confirmed" never passes it and closes everything open."""
    now = now or now_iso()
    if not user_id or user_id == "anonymous":
        return {"closed": [], "count": 0}
    flt = store_mod.episodes_filter(user_id)
    scroll_all = getattr(store, "scroll_all", None)
    points = (await scroll_all(cfg.collection_episodes, flt, limit=256)
              if scroll_all is not None
              else await store.scroll(cfg.collection_episodes, flt, limit=4096))
    if before is not None:
        points = [p for p in points
                  if _epoch((p.get("payload") or {}).get("valid_from")) <= float(before)]
    closed = await _close(cfg, store, points, user_id, now, "forget_everything")
    if counters is not None and closed:
        counters["episodes_closed_everything"] = (
            counters.get("episodes_closed_everything", 0) + len(closed))
    return {"closed": closed, "count": len(closed)}


async def close_chat_episodes(cfg, store, counters: dict | None = None, *,
                              user_id: str, chat_ids: list, now: str | None = None,
                              why: str = "chat_deleted") -> dict:
    """The CURRENT episodes of these chats of this user, closed - a chat deleted
    in Open WebUI (the filter asks, `POST /v1/memory/episodes/close`).
    Idempotent: a closed episode is not current and is not closed twice; another
    user's chat with the same id is never touched. Returns `{"closed": [ids],
    "chats": {chat_id: N}, "count": N}`. ."""
    now = now or now_iso()
    out: dict = {"closed": [], "chats": {}, "count": 0}
    if not user_id or user_id == "anonymous":
        return out
    for chat_id in sorted({str(c) for c in (chat_ids or []) if str(c or "").strip()}):
        points = await store.scroll(cfg.collection_episodes,
                                    store_mod.episodes_filter(user_id, chat_id=chat_id),
                                    limit=64)
        closed = await _close(cfg, store, points, user_id, now, why)
        out["chats"][chat_id] = len(closed)
        out["closed"].extend(closed)
    out["count"] = len(out["closed"])
    if counters is not None and out["count"]:
        counters["episodes_closed_chat_deleted"] = (
            counters.get("episodes_closed_chat_deleted", 0) + out["count"])
    return out


def episode_text(ep: dict) -> str:
    """What is embedded and reranked: everything a later question could match."""
    parts = [ep.get("title") or "", ep.get("summary") or ""]
    if ep.get("decisions"):
        parts.append("Decided: " + "; ".join(ep["decisions"]))
    if ep.get("open_questions"):
        parts.append("Left open: " + "; ".join(ep["open_questions"]))
    if ep.get("topics"):
        parts.append("Topics: " + ", ".join(ep["topics"]))
    return " ".join(p for p in parts if p).strip()


async def write_episode(cfg, store, encoders, counters: dict, *, user_id: str, chat_id: str,
                        episode: dict, turns: int, started: str | None, ended: str | None,
                        model: str | None = None, labels: list | None = None,
                        source: str = "boundary") -> dict:
    """Write one episode and close the chat's previous current one. Returns
    `{id, superseded, secrets, withdrawn}`."""
    ep, report = clean_episode(episode, labels)
    now = now_iso()
    text = episode_text(ep)
    (vector,) = await encoders.embed([text], input_type="document")
    new_id = str(uuid.uuid4())
    previous = await store.scroll(cfg.collection_episodes,
                                  store_mod.episodes_filter(user_id, chat_id=chat_id),
                                  limit=16)
    payload = {
        "kind": store_mod.EPISODE_KIND, "user_id": user_id, "chat_id": chat_id,
        "title": ep["title"], "summary": ep["summary"], "decisions": ep["decisions"],
        "open_questions": ep["open_questions"], "topics": ep["topics"],
        "text": text, "statement": text, "turns": int(turns),
        "started": started, "ended": ended or now, "valid_from": ended or now,
        "valid_to": None, "recorded_at": now, "superseded_by": None,
        "supersedes": [str(p.get("id")) for p in previous],
        "source": source, "model": model, "scope": "private",
        "secrets_redacted": report["secrets"], "withdrawn_masked": report["withdrawn"],
    }
    await store.upsert(cfg.collection_episodes,
                       [{"id": new_id, "vector": vector, "payload": payload}])
    closed = 0
    for p in previous:
        await store.set_payload(cfg.collection_episodes, [p.get("id")],
                                {"valid_to": now, "superseded_by": new_id})
        closed += 1
    counters["episodes_written"] = counters.get("episodes_written", 0) + 1
    counters["episodes_superseded"] = counters.get("episodes_superseded", 0) + closed
    counters["episode_secrets_redacted"] = (counters.get("episode_secrets_redacted", 0)
                                            + report["secrets"])
    return {"id": new_id, "superseded": closed, "title": ep["title"], **report}


def _episode_out(point: dict, score, timezone=DEFAULT_TIMEZONE) -> dict:
    p = point.get("payload") or {}
    ended = p.get("ended") or p.get("valid_from") or ""
    return {"id": str(point.get("id")), "chat_id": p.get("chat_id"), "title": p.get("title"),
            "summary": p.get("summary"), "decisions": p.get("decisions") or [],
            "open_questions": p.get("open_questions") or [], "topics": p.get("topics") or [],
            "turns": p.get("turns"), "started": p.get("started"), "ended": ended,
            "date": local_date(ended, timezone) if ended else None,
            "recorded_at": p.get("recorded_at"), "score": score}


async def recall_episodes_core(cfg, store, encoders, counters: dict | None = None, *,
                               user_id: str, query: str = "",
                               exclude_chat_id: str | None = None, k: int = 3,
                               threshold: float = 0.0, labels: list | None = None) -> dict:
    """The user's earlier conversations that match this turn. Never raises on a
    miss; never generates."""
    t0 = time.time()
    user_id = (user_id or "").strip()
    k = max(1, min(int(k or 3), 10))
    tz = getattr(cfg, "timezone", DEFAULT_TIMEZONE)

    def done(mode, episodes, current=None, why=None, top=None):
        out = {"mode": mode, "user_id": user_id or "anonymous", "episodes": episodes,
               "ids": [e["id"] for e in episodes], "current_episodes": current,
               "top_score": top, "exclude_chat_id": exclude_chat_id,
               "latency_ms": round((time.time() - t0) * 1000, 1), "why": why}
        if counters is not None:
            counters["episode_recalls"] = counters.get("episode_recalls", 0) + 1
            if not episodes:
                counters["episode_recall_misses"] = counters.get("episode_recall_misses", 0) + 1
            counters["last_episode_recall_ms"] = out["latency_ms"]
        return out

    if not user_id or user_id == "anonymous":
        return done("anonymous", [], why="no signed-in user - episodes are per-user")
    flt = store_mod.episodes_filter(user_id, exclude_chat_id=exclude_chat_id)
    scan = int(getattr(cfg, "episode_recall_scan", 64))
    scroll_all = getattr(store, "scroll_all", None)
    if scroll_all is not None:
        points = await scroll_all(cfg.collection_episodes, flt, limit=256,
                                  max_points=scan + 1)
    else:
        points = await store.scroll(cfg.collection_episodes, flt, limit=scan + 1)
    # defence in depth: the store filtered these, and the rest of this function
    # must not depend on a store that did - and the SAME test on both branches
    # (after `store.search` only user_id and chat_id were re-checked, so a user
    # with more than `episode_recall_scan` current episodes got a withdrawn
    # label back from the search+rerank branch). The clear-all keeps this: it
    # changes what a RECALL returns, never the stored episode.
    def admitted(p) -> bool:
        pl = p.get("payload") or {}
        if pl.get("user_id") != user_id or pl.get("chat_id") == exclude_chat_id:
            return False
        if pl.get("valid_to"):
            return False
        return not (labels and retract_mod.text_carries_label(pl.get("text") or "", labels))

    points = [p for p in points if admitted(p)]
    if not points:
        return done("empty", [], 0, "no earlier conversation is on record for this user")
    mode = "rerank"
    if len(points) > scan and (query or "").strip():
        (vector,) = await encoders.embed([query], input_type="query")
        points = await store.search(cfg.collection_episodes, vector, scan, flt)
        points = [p for p in points if admitted(p)]
        mode = "search+rerank"
    points.sort(key=lambda p: (p.get("payload") or {}).get("ended") or "", reverse=True)
    q = (query or "").strip()
    rerank = getattr(encoders, "rerank", None)
    if q and rerank is not None and points:
        scored = await rerank(q, [(p.get("payload") or {}).get("text") or ""
                                  for p in points], top_n=min(len(points), k * 4))
        ranked = [(round(float(r["relevance_score"]), 6), points[r["index"]]) for r in scored]
        ranked.sort(key=lambda x: -x[0])
    else:
        mode = "newest"
        ranked = [(None, p) for p in points]
    top = ranked[0][0] if ranked else None
    out = [_episode_out(p, s, tz) for s, p in ranked
           if s is None or s >= float(threshold or 0.0)][:k]
    return done(mode, out, len(points), f"{len(points)} current episode(s), top {top}", top)
