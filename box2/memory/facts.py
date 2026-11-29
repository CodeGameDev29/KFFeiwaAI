"""Committing one fact, with supersession — the single writer into `feiwa_memory`.

This is the body that used to live inline in `main.py::write_fact`, lifted out
unchanged so that the extraction worker and the HTTP endpoint commit through
**exactly** the same code. Two writers with the same intentions drift; the one that
drifts is the one that runs unattended at 3 a.m., and the drift would be silent —
a second open interval where there should be one.

The rules it encodes (the design review):

* A new assertion about the same `(user_id, subject, predicate)` **closes** the
  previous one at the new fact's `valid_from` and points the two at each other. The
  old point is never deleted and never re-embedded.
* A **back-dated** correction — a new fact whose `valid_from` is earlier than one
  already on file — closes the NEW fact instead, at the existing one's `valid_from`.
  Otherwise two intervals overlap and the temporal filter returns both.
* `valid_to` is written **explicitly**, as `null` when the fact is current. Qdrant's
  `is_null` does not match an absent key, and a writer that omits it removes every
  current fact from every temporal query.

"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

try:
    from memory import extract as ex
    from memory import store as store_mod
    from memory.graph import now_iso
except ImportError:  # started from inside box2/memory
    import extract as ex
    import store as store_mod
    from graph import now_iso


def stamp_key(stamp: str | None) -> float:
    """An RFC3339 stamp as a comparable number.

    """
    if not stamp:
        return float("-inf")
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("-inf")


async def write_fact_core(
    cfg,
    store,
    encoders,
    counters: dict | None = None,
    *,
    subject: str,
    predicate: str,
    object: str,
    user_id: str,
    statement: str | None = None,
    valid_from: str | None = None,
    source_turn_id: str | None = None,
    source_span: str | None = None,
    confidence: float | None = None,
    scope: str = "private",
    proposed_by: str = "user",
    adjudicated_by: str | None = None,
    chat_id: str | None = None,
    source: str | None = None,
) -> dict:
    valid_from = valid_from or now_iso()
    statement = statement or f"{subject} {predicate} {object}".strip()
    new_id = str(uuid.uuid4())

    open_now = await store.scroll(
        cfg.collection_memory,
        store_mod.open_facts_filter(user_id, subject, predicate),
        limit=64,
    )
    superseded, new_valid_to, closed_by = [], None, None
    mine = stamp_key(valid_from)
    for point in open_now:
        payload = point.get("payload") or {}
        their_from = payload.get("valid_from")
        if their_from is None or stamp_key(their_from) <= mine:
            await store.set_payload(
                cfg.collection_memory,
                [point["id"]],
                {"valid_to": valid_from, "superseded_by": new_id},
            )
            superseded.append(point["id"])
        else:
            # The fact on file starts later: this one is history, so IT gets the
            # closed interval.
            if new_valid_to is None or stamp_key(their_from) < stamp_key(new_valid_to):
                new_valid_to, closed_by = their_from, point["id"]

    (vector,) = await encoders.embed([statement], input_type="document")
    payload = {
        "user_id": user_id,
        "scope": scope,
        "subject": subject,
        "predicate": predicate,
        "object": object,
        "statement": statement,
        "text": statement,          # what retrieval reranks and cites
        "valid_from": valid_from,
        "valid_to": new_valid_to,   # explicit null when current — see store.py
        "recorded_at": now_iso(),
        "source_turn_id": source_turn_id,
        "source_span": source_span,
        # WHERE THE SPAN CAME FROM, in one readable string: `turn` when the user
        # typed it, `document:<name>` when it was copied out of a document they
        # attached to a memory directive (extract.source_of). Written EXPLICITLY
        # and always, because "the user told me" and "a file they handed over says
        # so" are different claims and a store that cannot tell them apart cannot
        # explain itself to the person it is about.
        "source": source or "turn",
        "chat_id": chat_id,
        "confidence": confidence,
        "proposed_by": proposed_by,
        "adjudicated_by": adjudicated_by,
        "supersedes": superseded[0] if superseded else None,
        "supersedes_ids": superseded,
        "superseded_by": closed_by,
        "retracted": False,
    }
    await store.upsert(
        cfg.collection_memory, [{"id": new_id, "vector": vector, "payload": payload}]
    )
    closed_utterances = await close_superseded_utterances(
        cfg, store, user_id, superseded, valid_from, new_id)
    if counters is not None:
        counters["facts_written"] = counters.get("facts_written", 0) + 1
        counters["facts_superseded"] = counters.get("facts_superseded", 0) + len(superseded)
        counters["utterances_closed_by_supersession"] = counters.get(
            "utterances_closed_by_supersession", 0) + len(closed_utterances)
    return {
        "id": new_id,
        "collection": cfg.collection_memory,
        "superseded": superseded,
        "closed_at": valid_from,
        "back_dated_behind": closed_by,
        # The verbatim sentences this supersession closed, so a caller that UNDOES
        # the supersession (`writer._commit`'s coexist branch) re-opens them too.
        "utterances_closed": closed_utterances,
        **payload,
    }


def _is_closed(payload: dict | None) -> bool:
    """A point that is no longer current: its interval is closed or it was
    withdrawn. A point that does not exist is NOT closed - `None` - because the
    cascade may only close a sentence on evidence, never on absence."""
    if not payload:
        return False
    return payload.get("valid_to") is not None or bool(payload.get("retracted"))


async def _fact_payloads(cfg, store, ids: list) -> dict:
    """{id: payload} for these fact ids, one `get` each (a sentence links one to
    three facts). A point that cannot be read is simply absent from the answer."""
    out = {}
    for fact_id in dict.fromkeys(str(i) for i in ids if i):
        try:
            point = await store.get(cfg.collection_memory, fact_id)
        except Exception:  # noqa: BLE001 - unreadable is "not known closed"
            point = None
        if point:
            out[fact_id] = point.get("payload") or {}
    return out


async def close_superseded_utterances(cfg, store, user_id: str, superseded: list,
                                      closed_at: str, superseded_by: str) -> list:
    """


    THE RULE, and it is the retraction cascade's rule turned round: a sentence is
    kept because of the facts it produced, so it stays open while ANY of them is
    current and closes when the last of them closes - `valid_to` at the
    superseding fact's `valid_from`, `superseded_by` the superseding fact, the
    point kept (the platform design). A sentence that produced NO fact (the
    pattern path) has nothing to be superseded through and is never touched; a
    linked fact that cannot be read counts as open, so a missing point can never
    close a sentence.

    `superseded_by_cascade` marks WHY it closed: `writer._commit`'s coexist
    branch re-opens exactly these points when `primary` rules the two facts
    coexist, and a withdrawal (which sets `retracted`) is never re-opened by it."""
    if not superseded:
        return []
    try:
        candidates: dict = {}
        scroll_all = getattr(store, "scroll_all", None)
        for fact_id in superseded:
            flt = store_mod.utterances_of_fact_filter(user_id, str(fact_id))
            if scroll_all is not None:
                points = await scroll_all(cfg.collection_memory, flt, limit=256)
            else:  # a test double with the single-page signature
                points = await store.scroll(cfg.collection_memory, flt, limit=256)
            for point in points:
                payload = point.get("payload") or {}
                if payload.get("valid_to") is not None or payload.get("retracted"):
                    continue
                candidates[str(point["id"])] = payload
        if not candidates:
            return []
        linked = [f for p in candidates.values() for f in (p.get("fact_ids") or [])]
        facts = await _fact_payloads(cfg, store, linked)
        closed = []
        for point_id, payload in candidates.items():
            ids = [str(f) for f in (payload.get("fact_ids") or []) if f]
            if not ids or not all(_is_closed(facts.get(i)) for i in ids):
                continue
            await store.set_payload(
                cfg.collection_memory, [point_id],
                {"valid_to": closed_at, "superseded_by": superseded_by,
                 "superseded_by_cascade": True},
            )
            closed.append(point_id)
        return closed
    except Exception:  # noqa: BLE001 - the fact IS committed; the sentence waits
        # for the startup migration (`main.py::_close_orphan_utterances`), which
        # finds exactly this shape and closes it.
        return []


async def reopen_utterances(cfg, store, ids: list) -> list:
    """Undo `close_superseded_utterances` for these ids - the coexist branch of
    `writer._commit`. Only a point this cascade closed and nobody has withdrawn
    since is re-opened. Returns the ids re-opened. Never raises."""
    reopened = []
    for point_id in dict.fromkeys(str(i) for i in (ids or []) if i):
        try:
            point = await store.get(cfg.collection_memory, point_id)
            payload = (point or {}).get("payload") or {}
            if not payload.get("superseded_by_cascade") or payload.get("retracted"):
                continue
            await store.set_payload(
                cfg.collection_memory, [point_id],
                {"valid_to": None, "superseded_by": None,
                 "superseded_by_cascade": None},
            )
            reopened.append(point_id)
        except Exception:  # noqa: BLE001 - the migration catches what is left
            continue
    return reopened


async def write_utterance_core(
    cfg,
    store,
    encoders,
    counters: dict | None = None,
    *,
    user_id: str,
    chat_id: str,
    source_turn_id,
    statement: str,
    fact_ids: list | None = None,
    valid_from: str | None = None,
) -> dict:
    """Store ONE verbatim user sentence as a memory point. Idempotent per
    (chat_id, turn, sentence).


    WHAT IT IS NOT. It is not a claim. It carries no subject and no predicate,
    which is what keeps it out of `open_facts_filter` and therefore out of
    supersession, dedup and adjudication entirely — those key on
    (user, subject, predicate) and `match` never matches an absent key. Nothing
    retracts it except the user deleting every fact it produced
    (main.py::retract_fact).


    A CLOSED QUOTE IS NEVER REOPENED. The dedup pool deliberately includes
    retracted points, and finding one is the answer: `fact_ids` are still
    unioned (they explain history) but `valid_to`, `retracted` and the rest are
    left exactly as the withdrawal wrote them. Rewriting them would be the
    platform undoing a deletion the user asked for."""
    statement = ex.trim_utterance(statement)
    fact_ids = [str(f) for f in (fact_ids or []) if f]
    if len(ex.norm_text(statement)) < 8:
        return {"id": None, "skipped": "too short", "statement": statement}
    valid_from = valid_from or now_iso()
    source_turn_id = str(source_turn_id)

    scroll_all = getattr(store, "scroll_all", None)
    flt = store_mod.utterance_filter(user_id, chat_id)
    if scroll_all is not None:
        existing = await scroll_all(cfg.collection_memory, flt, limit=256)
    else:  # a test double with the single-page signature
        existing = await store.scroll(cfg.collection_memory, flt, limit=256)
    target = ex.norm_text(statement)
    for point in existing:
        payload = point.get("payload") or {}
        if ex.norm_text(payload.get("statement") or "") != target:
            continue
        known = [str(f) for f in (payload.get("fact_ids") or [])]
        merged = known + [f for f in fact_ids if f not in known]
        change: dict = {}
        if merged != known:
            change["fact_ids"] = merged
        new_links = [f for f in fact_ids if f not in known]
        if (new_links and payload.get("superseded_by_cascade")
                and not payload.get("retracted")):
            change.update({"valid_to": None, "superseded_by": None,
                           "superseded_by_cascade": None})
        if change:
            await store.set_payload(
                cfg.collection_memory, [point["id"]], change
            )
        if counters is not None:
            counters["utterance_duplicates"] = counters.get("utterance_duplicates", 0) + 1
            if payload.get("retracted"):
                counters["utterance_retracted_not_rewritten"] = counters.get(
                    "utterance_retracted_not_rewritten", 0) + 1
        return {"id": point["id"], "deduped": True, "fact_ids": merged,
                "statement": statement,
                "retracted": bool(payload.get("retracted"))}

    new_id = str(uuid.uuid4())
    (vector,) = await encoders.embed([statement], input_type="document")
    payload = {
        "user_id": user_id,
        "chat_id": chat_id,
        "source_turn_id": source_turn_id,
        "statement": statement,
        "text": statement,              # what retrieval reranks and cites
        "kind": store_mod.UTTERANCE_KIND,
        "valid_from": valid_from,
        "valid_to": None,               # explicit null when current — see store.py
        "fact_ids": fact_ids,
        # 1.0 and not the proposer's number: there is no uncertainty about what
        # the user typed. The uncertainty lives in the FACTS this sentence
        # produced, and each of those carries its own confidence.
        "confidence": 1.0,
        "proposed_by": "verbatim",
        "recorded_at": now_iso(),
        "retracted": False,
    }
    await store.upsert(
        cfg.collection_memory, [{"id": new_id, "vector": vector, "payload": payload}]
    )
    if counters is not None:
        counters["utterances"] = counters.get("utterances", 0) + 1
    return {"id": new_id, "deduped": False, **payload}


ORPHAN_MIGRATION = "orphan_utterances_2026-09-23"


async def close_orphan_utterances(cfg, store, log=None,
                                  max_points: int = 65536) -> dict:
    """


    THE RULE, exactly the cascade's: an OPEN utterance (no `valid_to`, not
    `retracted`) with a NON-EMPTY `fact_ids`, every one of which is a point of the
    same user's that is closed (`valid_to` set, or `retracted`). A linked id that
    is not in the store counts as OPEN - a sentence is never closed on absence.
    It is closed at the NEWEST linked fact's `valid_to`, with that fact's
    `superseded_by`, and marked `superseded_by_cascade` (so a later `commit_both`
    or a re-statement re-opens it like any cascade close) and
    `closed_by_migration` (so the backfill alone can be undone). Every id is
    logged."""
    t0 = datetime.now(timezone.utc)
    out = {"name": ORPHAN_MIGRATION, "ran_at": now_iso(), "scanned_utterances": 0,
           "orphan_utterances_closed": 0, "ids": [], "by_user": {}, "error": None}

    def say(msg, *args):
        if log is not None:
            log.warning(msg, *args)

    try:
        scroll_all = getattr(store, "scroll_all", None)

        async def read(flt):
            if scroll_all is not None:
                return await scroll_all(cfg.collection_memory, flt, limit=256,
                                        max_points=max_points)
            return await store.scroll(cfg.collection_memory, flt, limit=max_points)

        open_utterances = await read({"must": [
            {"key": "kind", "match": {"value": store_mod.UTTERANCE_KIND}},
            {"should": [{"is_null": {"key": "valid_to"}},
                        {"is_empty": {"key": "valid_to"}}]},
        ]})
        out["scanned_utterances"] = len(open_utterances)
        users = sorted({str((p.get("payload") or {}).get("user_id") or "")
                        for p in open_utterances
                        if (p.get("payload") or {}).get("fact_ids")})
        for user_id in users:
            if not user_id:
                continue
            facts = {str(p["id"]): (p.get("payload") or {}) for p in await read({
                "must": [{"key": "user_id", "match": {"value": user_id}}],
                "must_not": [{"key": "kind",
                              "match": {"value": store_mod.UTTERANCE_KIND}}],
            })}
            for point in open_utterances:
                payload = point.get("payload") or {}
                if str(payload.get("user_id") or "") != user_id:
                    continue
                if payload.get("retracted") or payload.get("valid_to") is not None:
                    continue
                ids = [str(f) for f in (payload.get("fact_ids") or []) if f]
                if not ids or not all(_is_closed(facts.get(i)) for i in ids):
                    continue
                newest = max((facts[i] for i in ids),
                             key=lambda f: stamp_key(f.get("valid_to")))
                valid_to = newest.get("valid_to") or now_iso()
                await store.set_payload(
                    cfg.collection_memory, [point["id"]],
                    {"valid_to": valid_to,
                     "superseded_by": newest.get("superseded_by"),
                     "superseded_by_cascade": True,
                     "closed_by_migration": ORPHAN_MIGRATION},
                )
                out["ids"].append(str(point["id"]))
                out["by_user"][user_id] = out["by_user"].get(user_id, 0) + 1
                say("migration %s: closed orphan utterance %s user=%s valid_to=%s "
                    "superseded_by=%s facts=%s statement=%r", ORPHAN_MIGRATION,
                    point["id"], user_id, valid_to, newest.get("superseded_by"),
                    ",".join(ids), str(payload.get("statement") or "")[:80])
        out["orphan_utterances_closed"] = len(out["ids"])
        say("migration %s: %d open utterance(s) scanned, %d orphan(s) closed %s",
            ORPHAN_MIGRATION, out["scanned_utterances"],
            out["orphan_utterances_closed"], out["by_user"])
    except Exception as exc:  # noqa: BLE001 - a startup step never stops the engine
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["orphan_utterances_closed"] = len(out["ids"])
        say("migration %s FAILED after %d close(s): %s", ORPHAN_MIGRATION,
            len(out["ids"]), out["error"])
    out["seconds"] = round((datetime.now(timezone.utc) - t0).total_seconds(), 3)
    return out
