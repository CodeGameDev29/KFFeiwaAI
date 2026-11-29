"""

WHAT THIS IS. Open WebUI's Settings > Personalization > Memory list is the panel
the products have, in the panel, "You can delete individual memories,
clear all of them ..."; "Select any topic to read it, then use the edit icon to
change it or select Delete to remove it". The ONE store is this engine; the
panel is its MIRROR, and it is never read back as memory - the filter's recall
is the one path into a prompt. The Event function `feiwa_memory_panel`
(box2/webui/feiwa_memory_panel.py) reads the actor's rows, posts them here with
every pending event HINT of that user, and applies the operations this answers.

THE ENGINE WINS, deletions run before additions, and the steps run in this
order under a per-user lock:

  0. HINTS, oldest first, each applied once (a second time is a no-op) and ACKED
     - `cleared` is Clear memory: every fact, sentence and episode of the user
       whose `valid_from` is at or before the click closes (a late delivery keeps
       what was said after it); `deleted` closes that fact exactly as a chat
       forget closes it; `edited` / `added` name a row steps 3 and 4 find.
  1. every row id that is a current fact of this user is recorded in
     `panel_seen` (on the confirm sync this is where an insert is confirmed);
  2. a confirmed id with no row and no hint is an INFERRED deletion - the belt
     for a lost hint - refused whole by the MASS-DELETE VALVE when it holds more
     than `INFER_MAX` ids, or 2 or more that are more than `INFER_FRAC` of the
     confirmed set (a failed read, a restored webui.db, a test-run purge of the
     table must never be a bulk forget); one inferred deletion is always admitted
     (that is the lost Remove);
  3. a MANUAL row whose id is a current fact is the user's EDIT;
  4. a MANUAL row with no fact id (and not a notice) is the user's ADD;
  5. any other row that is not a current fact of this user is deleted (a forget
     or supersession in chat, a purge, a foreign id - never read, never closed);
  6. a row is added for each current fact with no row.

A REMOVE closes the fact (`valid_to`, `retracted`) and EVERY open sentence that
carries its id, including a sentence that also explained another fact (that fact
stays open, as a fact), after settling the user's queue; the label is recorded so
a queued turn cannot store it again; no episode is touched (a deleted memory
"does not remove mentions of that information from past conversations"). An EDIT
is a supersession: the old fact is closed before the edited text is extracted
through the directive path, then `superseded_by` the new fact(s), its sentences
closed the same way and not announced as a withdrawal. An ADD is a directive fact
extracted under `panel:<user_id>:<row_id>` (no episode); nothing stored leaves
one NOTICE row (`Not saved: ...`), and a never-list refusal never echoes the value.

Nothing here logs a row's content, a statement or a value: ids and counts only.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime

try:  # started as `uvicorn memory.main:app --app-dir box2` (run_memory.ps1)
    from memory import episodes as ep_mod
    from memory import extract as ex
    from memory import redact as redact_mod
    from memory import retract as retract_mod
    from memory import store as store_mod
    from memory.graph import now_iso
    from memory.writer import PANEL_CHAT_PREFIX
except ImportError:  # started from inside box2/memory
    import episodes as ep_mod  # type: ignore[no-redef]
    import extract as ex  # type: ignore[no-redef]
    import redact as redact_mod  # type: ignore[no-redef]
    import retract as retract_mod  # type: ignore[no-redef]
    import store as store_mod  # type: ignore[no-redef]
    from graph import now_iso  # type: ignore[no-redef]
    from writer import PANEL_CHAT_PREFIX  # type: ignore[no-redef]

log = logging.getLogger("feiwa.memory.panel")

ENDPOINT = "POST /v1/memory/panel/sync"
PANEL_MARK = (
    "the panel mirror - the engine wins; hints first (deleted, edited, "
    "added, cleared; acked once); a confirmed row removed with no hint is inferred under "
    "the mass-delete valve (more than 3, or 2 or more that are more than 20 percent); a "
    "Remove closes the fact and every open sentence carrying it and records its label; "
    "an Edit supersedes; an Add is a directive fact (no episode); Clear memory closes "
    "every fact, sentence and episode up to the click; no episode is touched by a "
    "Remove, Edit or Add")
COUNTERS = ("panel_synced", "panel_deleted_by_user", "panel_edited_by_user",
            "panel_added_by_user", "panel_cleared_by_user", "panel_add_refused",
            "panel_drift_repaired", "panel_mass_delete_refused")
#: the mass-delete valve
INFER_MAX = 3
INFER_FRAC = 0.20
NOTICE_PREFIX = "Not saved:"
#: queue states that mean a panel add or edit has not finished
UNFINISHED = ("pending", "processing", "awaiting_adjudication")

_LOCKS: dict = {}


def health_block(counters: dict) -> dict:
    """`/health` -> `write_path.panel`: the mark, the endpoint and the
    counters. Pure."""
    return {
        "mark": PANEL_MARK,
        "endpoint": ENDPOINT,
        "infer_max": INFER_MAX,
        "infer_frac": INFER_FRAC,
        "counters": {k: int((counters or {}).get(k, 0) or 0) for k in COUNTERS},
        "why": "Open WebUI's memory list is the engine's MIRROR - never read back as "
               "memory; the filter's recall is the one path into a prompt",
    }


def _lock_for(user_id: str) -> asyncio.Lock:
    lock = _LOCKS.get(user_id)
    if lock is None:
        lock = _LOCKS[user_id] = asyncio.Lock()
    return lock


def _bump(counters: dict, key: str, n: int = 1) -> None:
    if counters is not None:
        counters[key] = int(counters.get(key, 0) or 0) + int(n)


def _epoch(stamp) -> float:
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return float("inf")


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _out(point_id, payload: dict) -> dict:
    return {"id": str(point_id), "kind": payload.get("kind") or "fact",
            "statement": payload.get("statement") or payload.get("text") or "",
            "subject": payload.get("subject"), "predicate": payload.get("predicate"),
            "object": payload.get("object"), "valid_from": payload.get("valid_from")}


def _never_words(categories) -> str:
    names = [ex.F6_HUMAN.get(c, str(c).replace("_", " ")) for c in categories]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _never_verb(categories) -> str:
    cats = list(categories)
    if len(cats) == 1 and cats[0] not in ex.F6_NEVER_NUMBERS:
        return "is"
    return "are"


async def _scroll(store, collection, flt) -> list:
    scroll_all = getattr(store, "scroll_all", None)
    if scroll_all is not None:
        return await scroll_all(collection, flt, limit=256)
    return await store.scroll(collection, flt, limit=4096)


class _Sync:
    """One sync of one user's panel. Holds the ops being built and whether the
    user's queue has been settled on this call yet (at most once)."""

    def __init__(self, cfg, store, write, counters, user_id, cascade):
        self.cfg, self.store, self.write, self.counters = cfg, store, write, counters
        self.user_id = user_id
        self.cascade = cascade
        self.queue = getattr(write, "queue", None) if write is not None else None
        self.ops = {"delete": [], "add": [], "notice": []}
        self.acked: list = []
        self.outcomes: list = []
        self.counts = {"deleted_by_user": 0, "edited": 0, "added": 0, "cleared": 0,
                       "inferred": 0, "inference_refused": 0, "drift_deleted": 0,
                       "drift_added": 0, "retry": 0}
        self.settled = None
        self.made_by_sync: set = set()

    # ---------------------------------------------------------------- helpers
    @property
    def mem(self) -> str:
        return self.cfg.collection_memory

    def writable(self) -> bool:
        w = self.write
        return bool(w is not None and w.enabled and w.queue is not None)

    async def settle_once(self) -> None:
        if self.settled is not None:
            return
        self.settled = {}
        w = self.write
        if w is None or not w.enabled:
            return
        try:
            self.settled = await w.settle_user(
                self.user_id,
                deadline_s=float(getattr(self.cfg, "retract_settle_s", 8.0)))
        except Exception as exc:  # noqa: BLE001 - a deletion is never refused over it
            log.warning("panel sync user=%s: could not settle the queue first: %s",
                        self.user_id, type(exc).__name__)
            self.settled = {"error": type(exc).__name__}

    async def current_facts(self) -> dict:
        flt = store_mod.current_facts_filter(self.user_id, now_iso(), utterances=False)
        points = await _scroll(self.store, self.mem, flt)
        out = {}
        for p in points:
            payload = dict(p.get("payload") or {})
            if payload.get("user_id") != self.user_id:
                continue
            if (payload.get("kind") or "fact") != "fact":
                continue
            out[str(p.get("id"))] = payload
        return out

    def seen(self) -> set:
        if self.queue is None:
            return set()
        try:
            return self.queue.panel_seen_ids(self.user_id)
        except Exception:  # noqa: BLE001
            return set()

    def seen_add(self, ids) -> None:
        if self.queue is not None and ids:
            self.queue.panel_seen_add(self.user_id, ids)

    def seen_drop(self, ids) -> None:
        if self.queue is not None and ids:
            self.queue.panel_seen_drop(self.user_id, ids)

    def delete_row(self, row_id) -> None:
        rid = str(row_id)
        if rid not in self.ops["delete"]:
            self.ops["delete"].append(rid)

    def notice(self, row_id: str, content: str) -> None:
        self.ops["notice"].append({
            "id": str(uuid.uuid4()), "type": "user", "content": content,
            "meta": {"feiwa_notice": True, "created_by": "feiwa", "for_row": str(row_id)}})

    @staticmethod
    def mirror_row(fact_id: str, payload: dict) -> dict:
        return {"id": fact_id, "type": "user",
                "content": payload.get("statement") or payload.get("text") or "",
                "meta": {"feiwa_fact_id": fact_id, "valid_from": payload.get("valid_from"),
                         "source": payload.get("source") or "turn",
                         "created_by": "feiwa"}}

    async def _close_points(self, ids: list, t: str, marks: dict) -> None:
        for pid in ids:
            await self.store.set_payload(self.mem, [pid], dict(marks, valid_to=t))

    # ------------------------------------------------------- a Remove
    async def remove(self, fact_id: str, how: str) -> str:
        """Close one fact the user removed from the panel - exactly as a chat
        forget closes it. `not_found` for a point that is not this user's fact
        (the identical-404 rule: never read, never closed)."""
        point = await self.store.get(self.mem, fact_id)
        payload = (point or {}).get("payload") or {}
        if (not point or payload.get("user_id") != self.user_id
                or (payload.get("kind") or "fact") != "fact"):
            return "not_found"
        if payload.get("valid_to"):
            self.seen_drop([fact_id])
            return "already"
        await self.settle_once()
        # the settle may have changed nothing about this point, but read it again
        point = await self.store.get(self.mem, fact_id)
        payload = (point or {}).get("payload") or payload
        t = now_iso()
        withdrawn = {"retracted": True, "retracted_at": t, "retracted_by": self.user_id}
        await self._close_points([fact_id], t, withdrawn)
        _bump(self.counters, "facts_retracted")
        closed = [_out(fact_id, payload)]
        # EVERY open sentence that carries the id - not only the ones
        # the id alone explained; the other facts such a sentence explained stay
        # open as facts ("one fact plus its own quotes", live's chat forget)
        utts = await _scroll(self.store, self.mem,
                             store_mod.utterances_of_fact_filter(self.user_id, fact_id))
        for u in utts:
            up = u.get("payload") or {}
            if up.get("user_id") != self.user_id or up.get("valid_to"):
                continue
            await self._close_points([u.get("id")], t, withdrawn)
            closed.append(_out(u.get("id"), up))
        # ...and a sentence that restates the value and explains NO fact - the
        # settle above can leave one behind (a queued turn that said the value
        # again is extracted as a duplicate of the fact, its sentence stored with
        # no fact id); a chat forget closes it lexically, and so does this
        value = ex.norm_text(payload.get("object") or "")
        labels = retract_mod.label_fingerprints([payload.get("statement") or ""], [])
        current = await _scroll(self.store, self.mem,
                                store_mod.current_facts_filter(self.user_id, t))
        for u in current:
            up = u.get("payload") or {}
            if (up.get("kind") != store_mod.UTTERANCE_KIND or up.get("fact_ids")
                    or up.get("user_id") != self.user_id or up.get("valid_to")):
                continue
            text = up.get("statement") or up.get("text") or ""
            n = f" {ex.norm_text(text)} "
            if ((len(value) >= 3 and f" {value} " in n)
                    or retract_mod.text_carries_label(text, labels)):
                await self._close_points([u.get("id")], t, withdrawn)
                closed.append(_out(u.get("id"), up))
        # the label, so a turn queued before the deletion cannot store it again
        retract_mod.record_retraction(self.queue, self.user_id,
                                      {"how": "panel", "retracted": closed,
                                       "tokens": []})
        self.seen_drop([fact_id])
        _bump(self.counters, "panel_deleted_by_user")
        self.counts["deleted_by_user"] += 1
        self.outcomes.append({"row": fact_id, "kind": "deleted", "how": how,
                              "outcome": "closed", "sentences": len(closed) - 1})
        return "closed"

    # --------------------------------------------------- Clear memory
    async def clear(self, created_at) -> None:
        """Every fact, sentence and episode of this user whose `valid_from` is at
        or before the click. Nobody else's; memory stays on."""
        await self.settle_once()
        cutoff = float(created_at) if created_at not in (None, "") else time.time()
        t = now_iso()
        withdrawn = {"retracted": True, "retracted_at": t, "retracted_by": self.user_id}
        points = await _scroll(self.store, self.mem,
                               store_mod.current_facts_filter(self.user_id, t))
        closed, fact_ids = [], []
        for p in points:
            payload = p.get("payload") or {}
            if payload.get("user_id") != self.user_id or payload.get("valid_to"):
                continue
            if _epoch(payload.get("valid_from")) > cutoff:
                continue            # said after the click: it survives a late clear
            await self._close_points([p.get("id")], t, withdrawn)
            closed.append(_out(p.get("id"), payload))
            if (payload.get("kind") or "fact") == "fact":
                fact_ids.append(str(p.get("id")))
                _bump(self.counters, "facts_retracted")
        try:
            episodes = await ep_mod.close_user_episodes(
                self.cfg, self.store, self.counters, user_id=self.user_id, now=t,
                before=cutoff)
        except Exception as exc:  # noqa: BLE001 - the facts ARE closed
            log.warning("panel sync user=%s: the episodes were not closed on Clear "
                        "memory: %s", self.user_id, type(exc).__name__)
            episodes = {"count": 0, "error": type(exc).__name__}
        retract_mod.record_retraction(self.queue, self.user_id,
                                      {"how": "everything", "retracted": closed,
                                       "tokens": []})
        self.seen_drop(fact_ids)
        _bump(self.counters, "panel_cleared_by_user")
        self.counts["cleared"] += 1
        self.outcomes.append({"kind": "cleared", "outcome": "closed",
                              "facts": len(fact_ids),
                              "sentences": len(closed) - len(fact_ids),
                              "episodes": int(episodes.get("count") or 0)})

    # ------------------------------------------- an Add or an Edit
    async def _extract(self, chat_id: str, text: str) -> tuple[str, dict]:
        """Queue the panel text as a DIRECTIVE turn (once per row) and extract it
        now. `(state, result)`: `done`, or `retry` while it has not finished."""
        w = self.write
        states = self.queue.panel_chat_states(chat_id, self.user_id)
        if not states:
            # `observe` runs `_clean_turn` first: a never-list number is masked
            # before the queue database, exactly as in a chat turn
            w.observe(self.user_id, chat_id, "chat",
                      {"user": text, "assistant": "", "ts": now_iso(),
                       "directive": True, "directive_reason": "panel"})
        result = await w.process_chat(chat_id, self.user_id)
        states = self.queue.panel_chat_states(chat_id, self.user_id)
        if any(s in UNFINISHED for s in states):
            return "retry", result or {}
        return "done", result or {}

    async def facts_of_chat(self, chat_id: str) -> list:
        facts = await self.current_facts()
        return sorted((fid for fid, p in facts.items() if p.get("chat_id") == chat_id),
                      key=lambda fid: facts[fid].get("recorded_at") or "")

    def _not_saved(self, chat_id: str, result: dict) -> list:
        record = (getattr(self.write, "last_directive", {}) or {}).get(chat_id) or {}
        return sorted(set(result.get("not_saved") or []) | set(record.get("not_saved") or []))

    def _notice_text(self, not_saved: list, text: str) -> str:
        if not_saved:
            # a never-list refusal NEVER echoes the value
            return (f"{NOTICE_PREFIX} {_never_words(not_saved)} "
                    f"{_never_verb(not_saved)} never stored")
        clean, _ = redact_mod.redact(str(text or "").strip())
        return f'{NOTICE_PREFIX} nothing in it could be kept as a memory - "{clean}"'

    async def add(self, row: dict) -> str:
        rid = str(row.get("id"))
        text = str(row.get("content") or "").strip()
        if not self.writable():
            self.counts["retry"] += 1
            self.outcomes.append({"row": rid, "kind": "added", "outcome": "retry"})
            return "retry"
        if not text:
            self.delete_row(rid)
            self.outcomes.append({"row": rid, "kind": "added", "outcome": "empty"})
            return "empty"
        chat_id = f"{PANEL_CHAT_PREFIX}{self.user_id}:{rid}"
        state, result = await self._extract(chat_id, text)
        if state == "retry":
            self.counts["retry"] += 1
            self.outcomes.append({"row": rid, "kind": "added", "outcome": "retry"})
            return "retry"
        new = await self.facts_of_chat(chat_id)
        self.made_by_sync.update(new)
        self.delete_row(rid)         # the typed row goes; the fact rows replace it
        not_saved = self._not_saved(chat_id, result)
        if new:
            _bump(self.counters, "panel_added_by_user")
            self.counts["added"] += 1
            self.outcomes.append({"row": rid, "kind": "added", "outcome": "stored",
                                  "facts": len(new), "not_saved": not_saved})
            if not_saved:
                self.notice(rid, self._notice_text(not_saved, ""))
            return "stored"
        if int((result or {}).get("duplicates") or 0) and not not_saved:
            # the fact is on file already; its own row carries it
            self.outcomes.append({"row": rid, "kind": "added", "outcome": "already"})
            return "already"
        _bump(self.counters, "panel_add_refused")
        self.notice(rid, self._notice_text(not_saved, text))
        self.outcomes.append({"row": rid, "kind": "added", "outcome": "not_saved",
                              "not_saved": not_saved})
        return "not_saved"

    async def edit(self, row: dict, fact_id: str, old: dict, resume: bool) -> str:
        rid = str(row.get("id"))
        text = str(row.get("content") or "").strip()
        if not self.writable():
            self.counts["retry"] += 1
            self.outcomes.append({"row": rid, "kind": "edited", "outcome": "retry"})
            return "retry"
        if not resume and ex.norm_text(text) == ex.norm_text(
                old.get("statement") or old.get("text") or ""):
            # saved without a change: the row is re-mirrored as the engine's own
            # (delete + add of the same id), so it is not an edit at every sync
            self.delete_row(rid)
            self.ops["add"].append(self.mirror_row(fact_id, old))
            self.made_by_sync.add(fact_id)
            self.outcomes.append({"row": rid, "kind": "edited", "outcome": "unchanged"})
            return "unchanged"
        chat_id = f"{PANEL_CHAT_PREFIX}{self.user_id}:{rid}"
        t = old.get("valid_to") if resume else None
        if not resume:
            # THE OLD FACT CLOSES FIRST: the edited text is the user's correction,
            # and it is never adjudicated against the value it replaces
            t = now_iso()
            await self.store.set_payload(self.mem, [fact_id], {
                "valid_to": t, "closed_by": "panel_edit", "closed_at": t})
        if not text:
            new, state, result = [], "done", {}
        else:
            state, result = await self._extract(chat_id, text)
            if state == "retry":
                self.counts["retry"] += 1
                self.outcomes.append({"row": rid, "kind": "edited", "outcome": "retry"})
                return "retry"
            new = await self.facts_of_chat(chat_id)
        first = new[0] if new else None
        # a SUPERSESSION, not a withdrawal: `superseded_by`, no `retracted`, no
        # label
        await self.store.set_payload(self.mem, [fact_id], {
            "superseded_by": first, "superseded_by_panel": list(new)})
        if first:
            fresh = await self.store.get(self.mem, first)
            if fresh and not (fresh.get("payload") or {}).get("supersedes"):
                await self.store.set_payload(self.mem, [first], {"supersedes": fact_id})
        # every open sentence that carries the old id closes with it
        utts = await _scroll(self.store, self.mem,
                             store_mod.utterances_of_fact_filter(self.user_id, fact_id))
        closed = 0
        for u in utts:
            up = u.get("payload") or {}
            if up.get("user_id") != self.user_id or up.get("valid_to"):
                continue
            await self.store.set_payload(self.mem, [u.get("id")], {
                "valid_to": t or now_iso(), "superseded_by": first,
                "closed_by": "panel_edit"})
            closed += 1
        self.made_by_sync.update(new)
        self.delete_row(rid)
        self.seen_drop([fact_id])
        _bump(self.counters, "panel_edited_by_user")
        self.counts["edited"] += 1
        not_saved = self._not_saved(chat_id, result)
        if not new:
            # the user replaced it, so it stays closed - and a notice says why
            self.notice(rid, self._notice_text(not_saved, text))
        elif not_saved:
            self.notice(rid, self._notice_text(not_saved, ""))
        self.outcomes.append({"row": rid, "kind": "edited",
                              "outcome": "stored" if new else "not_saved",
                              "facts": len(new), "sentences": closed,
                              "not_saved": not_saved})
        return "stored" if new else "not_saved"


async def sync_core(cfg, store, write, counters: dict, *, user_id: str, rows: list,
                    hints: list, confirm: bool = False, hints_only: bool = False,
                    cascade=None) -> dict:
    """One sync of one user's panel (module docstring). Idempotent: a second call
    with the applied rows and the same hints returns no op."""
    async with _lock_for(user_id):
        return await _sync(cfg, store, write, counters, user_id=user_id, rows=rows,
                           hints=hints, confirm=confirm, hints_only=hints_only,
                           cascade=cascade)


async def _sync(cfg, store, write, counters, *, user_id, rows, hints, confirm,
                hints_only, cascade) -> dict:
    t0 = time.time()
    s = _Sync(cfg, store, write, counters, user_id, cascade)
    _bump(counters, "panel_synced")
    rows = [dict(r) for r in (rows or [])]
    present = {str(r.get("id")) for r in rows if r.get("id")}
    row_hints: dict = {}

    # ---- 0. the hints, oldest first -----------------------------------------
    ordered = sorted((dict(h) for h in (hints or [])),
                     key=lambda h: float(h.get("created_at") or 0))
    for h in ordered:
        kind = str(h.get("kind") or "")
        event_id = str(h.get("event_id") or "")
        if kind == "cleared":
            await s.clear(h.get("created_at"))
            s.acked.append(event_id)
        elif kind == "deleted":
            if h.get("row_id"):
                await s.remove(str(h["row_id"]), how="hint")
            s.acked.append(event_id)
        elif kind in ("added", "edited") and not hints_only and str(
                h.get("row_id") or "") in present:
            # acked once its row's outcome is final (steps 3 and 4)
            row_hints.setdefault(str(h["row_id"]), []).append(event_id)
        else:
            s.acked.append(event_id)          # moot: the row is gone, or paused
    if hints_only:
        return _answer(s, user_id, rows, confirm, t0, hints_only=True)

    facts = await s.current_facts()

    # ---- 1. record what is present -----------------------------------------
    s.seen_add([rid for rid in present if rid in facts])

    # ---- 2. deleted by the user and never hinted: inferred, under the valve --
    seen = s.seen()
    s.seen_drop([fid for fid in seen if fid not in facts])        # closed elsewhere
    confirmed = [fid for fid in seen if fid in facts]
    inferred = sorted(fid for fid in confirmed if fid not in present)
    if inferred:
        n, total = len(inferred), max(len(confirmed), 1)
        if n > INFER_MAX or (n >= 2 and n / total > INFER_FRAC):
            _bump(counters, "panel_mass_delete_refused")
            s.counts["inference_refused"] += n
            log.warning("panel sync user=%s: REFUSED an inferred mass deletion of %d "
                        "row(s) of %d confirmed (the mass-delete valve: more than %d, or "
                        "2 or more that are more than %d%%) - nothing closed, the rows "
                        "are added back", user_id, n, total, INFER_MAX,
                        int(INFER_FRAC * 100))
        else:
            for fid in inferred:
                await s.remove(fid, how="inferred")
                s.counts["inferred"] += 1
            facts = await s.current_facts()

    # ---- 3, 4, 5. the rows ----------------------------------------------------
    retry_rows: set = set()
    for row in rows:
        rid = str(row.get("id") or "")
        if not rid or row.get("feiwa_notice"):
            continue                          # a notice is the user's to remove
        fid = str(row.get("feiwa_fact_id") or "") or None
        manual = str(row.get("created_by") or "") == "manual"
        outcome = None
        if manual:
            target = rid if rid in facts else (fid if fid and fid in facts else None)
            if target:
                outcome = await s.edit(row, target, facts[target], resume=False)
            elif not fid:
                outcome = await s.add(row)
            else:
                point = await store.get(cfg.collection_memory, fid)
                payload = (point or {}).get("payload") or {}
                if not point or payload.get("user_id") != user_id:
                    s.delete_row(rid)         # another user's, or no such fact
                    s.counts["drift_deleted"] += 1
                elif payload.get("closed_by") == "panel_edit":
                    outcome = await s.edit(row, fid, payload, resume=True)
                # else: an edit of a fact closed in chat meanwhile (a known
                # imperfection) - left as it is
        elif rid not in facts or (fid and fid != rid):
            s.delete_row(rid)
            s.seen_drop([rid])
            s.counts["drift_deleted"] += 1
        if outcome == "retry":
            retry_rows.add(rid)
    # a hint is acked once its row's outcome is final; one whose add or edit must
    # be retried stays in the Event function's outbox and comes back
    for rid, event_ids in row_hints.items():
        if rid not in retry_rows:
            s.acked.extend(event_ids)

    # ---- 6. a row for each current fact with none ----------------------------
    facts = await s.current_facts()
    kept_rows = {str(r.get("id")) for r in rows if str(r.get("id")) not in s.ops["delete"]}
    kept_rows |= {str(r.get("feiwa_fact_id")) for r in rows
                  if r.get("feiwa_fact_id") and str(r.get("id")) not in s.ops["delete"]}
    added_now = {a["id"] for a in s.ops["add"]}
    for fid in sorted(facts, key=lambda f: facts[f].get("valid_from") or ""):
        if fid in kept_rows or fid in added_now:
            continue
        s.ops["add"].append(_Sync.mirror_row(fid, facts[fid]))
        if fid not in s.made_by_sync:
            s.counts["drift_added"] += 1
    drift = s.counts["drift_deleted"] + s.counts["drift_added"]
    if drift and rows:
        _bump(counters, "panel_drift_repaired", drift)
    return _answer(s, user_id, rows, confirm, t0)


def _answer(s: _Sync, user_id, rows, confirm, t0, hints_only: bool = False) -> dict:
    log.info("panel sync user=%s rows=%d confirm=%s%s acked=%d ops delete=%d add=%d "
             "notice=%d removed=%d edited=%d added=%d cleared=%d inferred=%d "
             "refused=%d ms=%.1f", user_id, len(rows), bool(confirm),
             " hints_only" if hints_only else "", len(s.acked), len(s.ops["delete"]),
             len(s.ops["add"]), len(s.ops["notice"]), s.counts["deleted_by_user"],
             s.counts["edited"], s.counts["added"], s.counts["cleared"],
             s.counts["inferred"], s.counts["inference_refused"],
             (time.time() - t0) * 1000)
    return {"user_id": user_id, "ops": s.ops, "acked": s.acked, "counts": s.counts,
            "outcomes": s.outcomes, "confirm": bool(confirm), "hints_only": hints_only,
            "mark": PANEL_MARK}
