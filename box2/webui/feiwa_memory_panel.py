"""
title: Feiwa Memory Panel
author: OpenSourceFeiwaAI
version: 1.0.0
license: Apache-2.0
required_open_webui_version: 0.11.0
description: Keeps Open WebUI's memory list (Settings > Personalization > Memory) as a MIRROR of the platform's memory engine - the one store - and carries what the user does in that list back to it. Remove closes the fact (and every sentence that carried it) exactly as a chat forget does; Edit supersedes it with what the user typed; Add Memory is stored as a fact the user asked to be remembered, or leaves a one-line "Not saved" notice; Clear memory closes every fact and every earlier conversation of that user. The list is never read back as memory. Each memory.* event is written to a small outbox of ids and times BEFORE any engine call and retried every 30 s until the engine acknowledges it; a failed read of the list is never a sync; rows are re-read after every change so the engine can tell a lost Remove from a vanished table. It prints ids and counts, never a row's content.
"""

# Open WebUI dispatches every event to each active event function as a task after
# the route that raised it has committed (open_webui/events.py
# `dispatch_event_functions`), calling `event(event=<payload>, __id__=..., ...)`
# on this module's instance, which it caches. What arrives here:
#   memory.deleted  subject {type: "user"}          -> Clear memory  (hint `cleared`)
#   memory.deleted  subject {type: "memory", id}    -> Remove        (hint `deleted`)
#   memory.updated  subject {type: "memory", id}    -> Edit          (hint `edited`)
#   memory.created  subject {type: "memory", id}    -> Add Memory    (hint `added`)
#   memory.reset    (a user's /reset, the admin's /reindex) -> a plain sync, NEVER
#                   Clear memory
#   chat.finished   (saved chats only)              -> a sync at +5 s and at +150 s
#
# EVERY SYNC RUNS THE SAME STEPS, whatever raised it:
#   1. a `memory.*` event's hint goes to the OUTBOX first - one JSON file in the
#      bind-mounted data directory, written atomically, ids / kinds / times only;
#   2. the actor's rows are read; a None or failed read is NEVER a sync (the
#      model answers None on any exception) - nothing is posted, the hint waits;
#   3. POST /v1/memory/panel/sync with every pending hint of that user;
#   4. the acked hints leave the outbox;
#   5. when ops were applied, the rows are read back and a `confirm` sync posted,
#      so every insert that committed is confirmed at once.
# A held task re-sends pending hints every `retry_s` until the engine acks them.
# A user who paused memory (Settings > Personalization > Memory switched off) is
# not synced; their pending hints are still delivered.
# =============================================================================

import asyncio
import inspect
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from pydantic import BaseModel

TAG = "[feiwa_memory_panel]"
SYNC_PATH = "/v1/memory/panel/sync"
KINDS = ("deleted", "edited", "added", "cleared")

# ONE REGISTRY FOR EVERY COPY OF THIS MODULE IN THE PROCESS.
# Saving the function again re-caches a NEW module beside the old one; the old
# module's retry task would keep running with its own lock on the same outbox
# file. The lock and the running retry task live on `sys` so the two copies share
# them, and a new copy's retry task replaces the old one's.
_REGISTRY = getattr(sys, "_feiwa_memory_panel_registry", None)
if _REGISTRY is None:
    _REGISTRY = {"lock": threading.Lock(), "retry": None}
    setattr(sys, "_feiwa_memory_panel_registry", _REGISTRY)


def _post_json(url: str, payload: dict, timeout: float) -> tuple:
    """(status, body) - an HTTP error is a status, never an exception; a dead
    port raises (the caller keeps its hints for the retry)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except Exception:  # noqa: BLE001
            return exc.code, {}


class Event:
    class Valves(BaseModel):
        enabled: bool = True
        # host.docker.internal is 127.0.0.1 in the host-network container
        memory_url: str = "http://host.docker.internal:8400"
        # above the engine's settle (retract_settle_s 8 s) plus an add's
        # extraction - the filter's 2 s would send every Remove to the retry
        timeout_s: float = 20.0
        sync_delay_s: float = 5.0
        # past the engine's 120 s idle boundary: a passing mention stored at the
        # boundary reaches the panel within about 180 s of the last turn
        settle_sync_s: float = 150.0
        retry_s: float = 30.0
        outbox_path: str = "/app/backend/data/feiwa_panel_outbox.json"

    def __init__(self):
        self.valves = self.Valves()
        self._timers: dict = {}
        self._user_locks: dict = {}
        self._first_event = True
        self.malformed_dropped = 0
        # the engine call and the clock - replaceable, which is how the hermetic
        # rows run this module against the engine's real route and a fake clock
        self._engine_post = self._http_post
        self._sleep = asyncio.sleep

    # ------------------------------------------------------------ the handler
    async def event(self, event: Optional[dict] = None, **kwargs) -> None:
        if not self.valves.enabled or not isinstance(event, dict):
            return
        try:
            name = str(event.get("event") or "")
            actor = str((event.get("actor") or {}).get("id") or "")
            if not actor:
                return
            if name.startswith("memory."):
                hint = self._hint_for(event, actor)
                if hint is not None:
                    self._outbox_add(hint)
                await self.sync_user(actor)
            elif name == "chat.finished":
                if not await self._paused(actor):
                    self._schedule(actor)
            if self._first_event:
                # a hint left pending across a recreate goes out with the first
                # event of ANY user after it
                self._first_event = False
                others = {h.get("user_id") for h in self._read_outbox()} - {actor}
                for user_id in sorted(u for u in others if u):
                    await self.sync_user(user_id)
            self._ensure_retry()
        except Exception as exc:  # noqa: BLE001 - an event function never raises
            print(f"{TAG} event failed: {type(exc).__name__}", flush=True)

    @staticmethod
    def _hint_for(event: dict, actor: str) -> Optional[dict]:
        name = str(event.get("event") or "")
        subject = event.get("subject") or {}
        if name == "memory.deleted" and subject.get("type") == "user":
            kind, row_id = "cleared", None
        elif name == "memory.deleted":
            kind, row_id = "deleted", subject.get("id")
        elif name == "memory.updated":
            kind, row_id = "edited", subject.get("id")
        elif name == "memory.created":
            kind, row_id = "added", subject.get("id")
        else:
            return None          # memory.reset and anything else: a plain sync
        return {"event_id": str(event.get("id") or ""), "kind": kind,
                "row_id": (str(row_id) if row_id else None), "user_id": actor,
                "created_at": int(event.get("created_at") or time.time())}

    # --------------------------------------------------------------- outbox
    def _read_outbox(self) -> list:
        with _REGISTRY["lock"]:
            return self._load()

    def _load(self) -> list:
        path = self.valves.outbox_path
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return [h for h in data if isinstance(h, dict)] if isinstance(data, list) else []
        except FileNotFoundError:
            return []
        except Exception as exc:  # noqa: BLE001 - a broken file is an empty outbox
            print(f"{TAG} outbox unreadable ({type(exc).__name__}); treated as empty",
                  flush=True)
            return []

    def _save(self, hints: list) -> None:
        path = self.valves.outbox_path
        folder = os.path.dirname(path) or "."
        os.makedirs(folder, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(hints, fh)
        os.replace(tmp, path)

    def _outbox_add(self, hint: dict) -> None:
        with _REGISTRY["lock"]:
            hints = self._load()
            if not any(h.get("event_id") == hint["event_id"] for h in hints):
                hints.append(hint)
                self._save(hints)

    def _outbox_drop(self, event_ids) -> None:
        drop = {str(e) for e in (event_ids or []) if e}
        if not drop:
            return
        with _REGISTRY["lock"]:
            hints = self._load()
            kept = [h for h in hints if str(h.get("event_id")) not in drop]
            if len(kept) != len(hints):
                self._save(kept)

    def _pending(self, user_id: str) -> list:
        mine = [h for h in self._read_outbox() if h.get("user_id") == user_id]
        mine.sort(key=lambda h: (int(h.get("created_at") or 0)))
        return [{k: h.get(k) for k in ("event_id", "kind", "row_id", "created_at")}
                for h in mine]

    # ----------------------------------------------------------------- sync
    def _lock_for(self, user_id: str) -> asyncio.Lock:
        lock = self._user_locks.get(user_id)
        if lock is None:
            lock = self._user_locks[user_id] = asyncio.Lock()
        return lock

    async def sync_user(self, user_id: str) -> dict:
        """The five steps for one user. Never raises."""
        async with self._lock_for(user_id):
            try:
                return await self._sync(user_id)
            except Exception as exc:  # noqa: BLE001
                print(f"{TAG} sync user={user_id} failed: {type(exc).__name__}",
                      flush=True)
                return {"error": type(exc).__name__}

    async def _sync(self, user_id: str) -> dict:
        hints = self._pending(user_id)
        if await self._paused(user_id):
            if not hints:
                return {"skipped": "paused"}
            status, body = await self._post(user_id, [], hints, hints_only=True)
            self._after_post(user_id, status, body, hints)
            return {"status": status, "paused": True}
        rows = await self._read_rows(user_id)
        if rows is None:
            print(f"{TAG} sync user={user_id}: the memory list could not be read - "
                  f"no sync, {len(hints)} hint(s) kept for the retry", flush=True)
            return {"skipped": "read_failed"}
        status, body = await self._post(user_id, rows, hints)
        if not self._after_post(user_id, status, body, hints):
            return {"status": status}
        ops = body.get("ops") or {}
        applied = {}
        if _has_ops(ops):
            applied = await self._apply_ops(user_id, ops)
            again = await self._read_rows(user_id)
            if again is not None:
                status2, body2 = await self._post(user_id, again, [], confirm=True)
                if status2 == 200 and _has_ops((body2 or {}).get("ops")):
                    await self._apply_ops(user_id, body2["ops"])
        print(f"{TAG} sync user={user_id} rows={len(rows)} hints={len(hints)} "
              f"acked={len(body.get('acked') or [])} ops={_op_counts(ops)} "
              f"applied={applied}", flush=True)
        return {"status": status, "ops": _op_counts(ops), "applied": applied}

    def _after_post(self, user_id: str, status, body, hints: list) -> bool:
        if status == 200 and isinstance(body, dict):
            self._outbox_drop(body.get("acked") or [])
            return True
        if status == 422:
            # malformed - it can never succeed; dropped and counted
            self.malformed_dropped += len(hints)
            self._outbox_drop([h.get("event_id") for h in hints])
            print(f"{TAG} sync user={user_id}: the engine refused {len(hints)} "
                  f"hint(s) as malformed (422) - dropped", flush=True)
            return False
        print(f"{TAG} sync user={user_id}: the engine answered {status} - "
              f"{len(hints)} hint(s) kept for the retry", flush=True)
        return False

    async def _post(self, user_id: str, rows: list, hints: list,
                    confirm: bool = False, hints_only: bool = False) -> tuple:
        payload = {"user_id": user_id, "rows": rows, "hints": hints,
                   "confirm": bool(confirm), "hints_only": bool(hints_only)}
        url = self.valves.memory_url.rstrip("/") + SYNC_PATH
        try:
            return await self._engine_post(url, payload)
        except Exception as exc:  # noqa: BLE001 - a dead engine keeps the hints
            print(f"{TAG} sync user={user_id}: the memory engine did not answer "
                  f"({type(exc).__name__}) - {len(hints)} hint(s) kept", flush=True)
            return None, {}

    async def _http_post(self, url: str, payload: dict) -> tuple:
        return await asyncio.to_thread(_post_json, url, payload,
                                       float(self.valves.timeout_s))

    # ------------------------------------------------------- Open WebUI side
    @staticmethod
    async def _read_rows(user_id: str) -> Optional[list]:
        """The ACTOR's rows, or None when they could not be read."""
        try:
            from open_webui.models.memories import Memories
            got = await Memories.get_memories_by_user_id(user_id)
        except Exception:  # noqa: BLE001 - None: a failed read is never a sync
            return None
        if got is None:
            return None
        rows = []
        for m in got:
            meta = getattr(m, "meta", None) or {}
            if not isinstance(meta, dict):
                meta = {}
            rows.append({"id": str(getattr(m, "id", "")),
                         "content": getattr(m, "content", None),
                         "created_by": meta.get("created_by"),
                         "feiwa_fact_id": meta.get("feiwa_fact_id"),
                         "feiwa_notice": bool(meta.get("feiwa_notice")),
                         "updated_at": getattr(m, "updated_at", None)})
        return rows

    async def _apply_ops(self, user_id: str, ops: dict) -> dict:
        """Delete, then add, through Open WebUI's own model and ORM - which
        publish no event, so this never loops. Only the actor's rows; every op in
        its own `try`, so one failure (or a stale concurrent sync's duplicate add)
        costs that op alone."""
        from open_webui.models.memories import Memories, Memory
        from open_webui.internal.db import get_async_db_context
        try:
            from open_webui.retrieval.vector.async_client import ASYNC_VECTOR_DB_CLIENT
        except Exception:  # noqa: BLE001
            ASYNC_VECTOR_DB_CLIENT = None
        done = {"deleted": 0, "added": 0, "skipped": 0, "failed": 0}
        for rid in (ops or {}).get("delete") or []:
            try:
                if await Memories.delete_memory_by_id_and_user_id(str(rid), user_id):
                    done["deleted"] += 1
            except Exception:  # noqa: BLE001
                done["failed"] += 1
            # EVERY deleted row's vector: a /reset or /reindex embeds mirrored rows
            # too; a missing one is swallowed by the vector client
            if ASYNC_VECTOR_DB_CLIENT is not None:
                try:
                    await ASYNC_VECTOR_DB_CLIENT.delete(
                        collection_name=f"user-memory-{user_id}", ids=[str(rid)])
                except Exception:  # noqa: BLE001
                    pass
        for row in list((ops or {}).get("add") or []) + list((ops or {}).get("notice") or []):
            try:
                async with get_async_db_context() as db:
                    if await db.get(Memory, str(row["id"])) is not None:
                        done["skipped"] += 1
                        continue
                    now = int(time.time())
                    db.add(Memory(id=str(row["id"]), user_id=user_id,
                                  type=row.get("type") or "user", path=None,
                                  content=str(row.get("content") or ""),
                                  meta=dict(row.get("meta") or {}),
                                  created_at=now, updated_at=now))
                    await db.commit()
                    done["added"] += 1
            except Exception:  # noqa: BLE001
                done["failed"] += 1
        return done

    @staticmethod
    async def _paused(user_id: str) -> bool:
        """Open WebUI's per-user Memory switch OFF: `settings.ui.memory is
        False`. Absent or true is on; a lookup that fails is on."""
        try:
            from open_webui.models.users import Users
            user = Users.get_user_by_id(user_id)
            if inspect.isawaitable(user):
                user = await user
        except Exception:  # noqa: BLE001
            return False
        settings = getattr(user, "settings", None)
        if isinstance(user, dict):
            settings = user.get("settings")
        ui = settings.get("ui") if isinstance(settings, dict) else getattr(settings, "ui", None)
        if hasattr(ui, "model_dump"):
            ui = ui.model_dump()
        return isinstance(ui, dict) and ui.get("memory") is False

    # --------------------------------------------------- timers and retries
    def _schedule(self, user_id: str) -> None:
        """chat.finished: one coalesced sync at +sync_delay_s and a settle sync at
        +settle_sync_s. A second event while the first sync is still waiting is
        the same sync; one during the settle wait starts a fresh cycle."""
        current = self._timers.get(user_id)
        if current is not None and not current[0].done():
            if current[1]["phase"] == "first":
                return
            current[0].cancel()
        state = {"phase": "first"}
        task = asyncio.create_task(self._timed(user_id, state))
        self._timers[user_id] = (task, state)

    async def _timed(self, user_id: str, state: dict) -> None:
        delay = float(self.valves.sync_delay_s)
        await self._sleep(delay)
        await self.sync_user(user_id)
        state["phase"] = "settle"
        await self._sleep(max(0.0, float(self.valves.settle_sync_s) - delay))
        await self.sync_user(user_id)

    def _ensure_retry(self) -> None:
        if not self._read_outbox():
            return
        task = _REGISTRY.get("retry")
        if task is not None and not task.done():
            if getattr(task, "_feiwa_owner", None) is self:
                return
            task.cancel()            # a previous copy of this module
        task = asyncio.create_task(self._retry_loop())
        task._feiwa_owner = self
        _REGISTRY["retry"] = task

    async def _retry_loop(self) -> None:
        while self._read_outbox():
            await self._sleep(float(self.valves.retry_s))
            await self.retry_once()

    async def retry_once(self) -> None:
        """Send every pending hint, per user, oldest first."""
        users = sorted({str(h.get("user_id")) for h in self._read_outbox()
                        if h.get("user_id")})
        for user_id in users:
            await self.sync_user(user_id)


def _has_ops(ops) -> bool:
    ops = ops or {}
    return bool(ops.get("delete") or ops.get("add") or ops.get("notice"))


def _op_counts(ops) -> dict:
    ops = ops or {}
    return {k: len(ops.get(k) or []) for k in ("delete", "add", "notice")}
