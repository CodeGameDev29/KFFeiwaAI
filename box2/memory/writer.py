"""The memory WRITE path: observe -> durable queue -> idle boundary -> extract ->
dedup/conflict -> adjudicate -> commit.

The part of this box the platform design calls irreplaceable.
The shape is what the design review built out:

    POST /v1/memory/observe      202 in under 50 ms, one SQLite INSERT, no model call
    the idle boundary            a chat is extracted once it has been quiet for
                                 MEMORY_IDLE_SECONDS, or when flushed. NOT per turn.
    voice                        deferred unconditionally (the architecture) — the
                                 idle timer alone never processes a voice chat
    extraction                   ONE call to gateway `extraction` per chat batch
    adjudication                 conflicts and low-confidence proposals, BATCHED, to
                                 gateway `primary`; never to `fallback`, never
                                 auto-committed
    commit                       facts.write_fact_core — the same writer the HTTP
                                 endpoint uses, with supersession

**The gate.** The write path stays disabled until backup and restore are verified.
That is not a config preference: `box2/measurements.json` must carry
`backup_restore_verified: true`, written by `test_50_memory_write.py::
test_backup_and_restore_verified`, or this engine refuses to enable the path
whatever `MEMORY_WRITE_PATH_ENABLED` says, and `/health` reports which of the two
reasons applies. Extracted memory exists nowhere else; a write path running without
a proven restore is a store that can be destroyed by one bad disk with no way back.

**The worker runs inside this process.** An asyncio task, not a second service, so
`run_memory.ps1` and the scheduled task that will wrap it cover the whole write path
with no extra supervision. `MEMORY_WORKER_ENABLED=false` stops it for tests.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import time

try:
    from memory import adjudicate as adj_mod
    from memory import episodes as ep_mod
    from memory import extract as ex
    from memory import recall as recall_mod   # the profile list the mark reports
    from memory import redact as redact_mod
    from memory import reported as reported_mod
    from memory import retract as retract_mod
    from memory import store as store_mod
    from memory.clients import QueryBudget
    from memory.facts import (reopen_utterances, write_fact_core,
                              write_utterance_core)
    from memory.graph import now_iso
    from memory.turnqueue import (
        STATE_AWAITING,
        STATE_DONE,
        STATE_DROPPED,
        STATE_PENDING,
        Backpressure,
        TurnQueue,
        stamp_epoch,
        stamp_seconds_ago,
    )
except ImportError:  # started from inside box2/memory
    import adjudicate as adj_mod
    import episodes as ep_mod
    import extract as ex
    import recall as recall_mod  # type: ignore[no-redef]
    import redact as redact_mod
    import reported as reported_mod  # type: ignore[no-redef]
    import retract as retract_mod
    import store as store_mod
    from clients import QueryBudget
    from facts import (reopen_utterances, write_fact_core,  # type: ignore[no-redef]
                       write_utterance_core)
    from graph import now_iso
    from turnqueue import (  # type: ignore[no-redef]
        STATE_AWAITING,
        STATE_DONE,
        STATE_DROPPED,
        STATE_PENDING,
        Backpressure,
        TurnQueue,
        stamp_epoch,
        stamp_seconds_ago,
    )

log = logging.getLogger("feiwa.memory.write")

# What POST /v1/memory/test/override may change. Tuning knobs only: nothing here
# can reach the collections, change who a fact belongs to, or lift the backup gate.
TUNABLE = {
    "idle_seconds": int,
    "voice_defer_seconds": int,
    "worker_enabled": bool,
    "worker_batch": int,
    "extraction_model": str,
    "adjudication_model": str,
    "directive_enabled": bool,
    "directive_doc_chars": int,
    "directive_max_facts": int,
    "min_confidence": float,
    "adjudicate_below": float,
    "dedup_cosine": float,
    "queue_max": int,
    "queue_user_reserve": int,
    "queue_reserve_overflow": int,
    "adjudication_retry_seconds": int,
    "open_facts_in_prompt": int,
    "episodes_enabled": bool,
    "qualifier_bound": bool,
    "directive_once": bool,
    "predicate_family": bool,
    "statement_user_words": bool,
    "directive_complete": bool,
    "extraction_salvage": bool,
    "recall_profile_pin": bool,
    "works_on_project": bool,
    "recall_pet_pin": bool,
    "works_at_workspace": bool,
    "directive_model": bool,
    "carried_fact": bool,
    "storable_check": bool,
    "faithful_check": bool,
    "reported_speech_guard": bool,
}

# how long after a remember turn's own row was queued its outlet copy is
# still "the same turn". The filter posts the copy the moment the answer finishes; thirty minutes is a
# whole unhurried conversation's margin and still short of a day on which the user says the same
# sentence again on purpose.
DIRECTIVE_COPY_WINDOW_S = 1800

COUNTER_KEYS = (
    "batches", "extracted", "committed", "superseded", "duplicates", "conflicts",
    "adjudicated", "awaiting_total", "discarded", "quote_guard_drops",
    "inferred_drops", "low_confidence_drops", "retraction_guard_skips",
    "extraction_errors", "adjudication_failures", "adjudication_fallback_refusals",
    "observed", "backpressure_refusals",
    "reserve_accepted",
    "utterances", "utterance_duplicates", "statement_guard_drops",
    "adjudication_repairs", "adjudication_partials", "statement_name_anchors",
    "directives", "directive_facts", "document_facts", "directive_empty",
    "directive_duplicates", "directive_quote_guard_drops", "directive_errors",
    "directive_overflow_accepted",
    "retract_turns",
    "retracted_label_skips", "retracted_label_utterances", "label_reasserts",
    "secret_shape_redactions", "wrapper_strips", "markup_utterances",
    "mixed_user_batches", "transport_retries", "transport_drops",
    "adjudication_retraction_skips", "anonymous_write_refusals",
    # ...and the carve-out beside `label_reasserts`: a fact the user
    # withdrew and then ASKED FOR AGAIN, in their own words, stored rather than
    # refused for ever.
    "retraction_reasserts",
    "repairs_qualifier", "repairs_missing_value", "repairs_tie",
    "repairs_refused",
    "question_drops",
    "instruction_drops",
    "task_drops", "role_name_drops", "repairs_alias",
    "utterances_closed_by_supersession", "utterances_reopened_by_coexist",
    "task_reference_drops", "durability_drops", "not_about_user_drops",
    # ...and the definition repair (extract.keep_the_term): a scoped definition
    # whose subject was the scope, given its term back.
    "repairs_scope",
    # Episodes (the episodes design): written, superseded (the chat's
    # previous current one closed), failed, skipped (too little user text),
    # credential shapes masked, and the one-shot per-user backfill.
    "episodes_written", "episodes_superseded", "episode_errors", "episode_skipped",
    "episode_secrets_redacted", "episode_backfills", "episode_backfill_written",
    "episode_withdrawn_turns", "episode_rewrites_at_write",
    "sensitive_drops", "never_list_refusals", "never_numbers_masked",
    "sensitive_utterance_skips",
    "directive_copies_skipped", "predicate_family_dedups", "repairs_possession",
    "repairs_possession_rekeyed",
    "directive_complete_runs", "directive_complete_errors",
    "extraction_cut", "extraction_cut_kept", "directive_cut",
    "repairs_project",
    "repairs_workspace",
    "directive_model_checks", "directive_model_declined", "directive_model_errors",
    "carried_facts", "carried_copies_dropped", "carried_refused",
    "storable_checks", "storable_refusals", "storable_errors",
    "faithful_checks", "faithful_rewrites", "faithful_errors",
    "reported_speech_drops", "reported_speech_utterance_skips",
)

TRANSPORT_ERRORS = (
    "connecterror", "connecttimeout", "readtimeout", "writetimeout",
    "pooltimeout", "timeoutexception", "remoteprotocolerror", "connectionerror",
    "connectionreseterror", "connectionrefusederror", "oserror", "sslerror",
    "proxyerror", "networkerror", "httpxerror", "transporterror",
    "gatewaybudgetexceeded", "cancellederror", "timeouterror",
)
TRANSPORT_STATUSES = ("429", "500", "502", "503", "504", "529",
                      "too many requests", "service unavailable",
                      "bad gateway", "gateway timeout", "internal server error")


def is_transport_failure(message: str) -> bool:
    """Was this the gateway's fault rather than the turn's? Pure.

    Deliberately generous on the transport side: mistaking a parse failure for an
    outage costs a few more retries of a row that will never parse, while
    mistaking an outage for a parse failure costs the user a turn they can never
    get back."""
    text = (message or "").lower()
    if any(name in text for name in TRANSPORT_ERRORS):
        return True
    return any(code in text for code in TRANSPORT_STATUSES)

# How many chats' directive outcomes to keep for `GET /v1/memory/directive`. The
# filter reads the result back on the NEXT turn when the extraction did not finish
# inside the one that asked for it, so this only has to outlive a user's pause —
# it is a breadcrumb, not a store, and the facts themselves are in Qdrant.
DIRECTIVE_MEMO_MAX = 256

GATE_RECHECK_SECONDS = 30.0

ANONYMOUS = "anonymous"

PANEL_CHAT_PREFIX = "panel:"


def is_panel_chat(chat_id) -> bool:
    return str(chat_id or "").startswith(PANEL_CHAT_PREFIX)


def f6_withheld(*texts, category: str | None = None) -> bool:
    """Does a log line have to leave this text out? Yes
    when the candidate is in a sensitive or never-list category, names a health
    condition, or carries a never-list number (raw or masked). Pure; never raises."""
    try:
        if str(category or "none") not in ("none", ""):
            return True
        for text in texts:
            s = str(text or "")
            if s and (ex.health_term(s) or redact_mod.never_shape(s)):
                return True
    except Exception:  # noqa: BLE001 - a log line never fails a batch
        return True
    return False


def shown(text, cand: dict | None = None, withheld: bool = False) -> str:
    """What a write-path log line may carry of a candidate's or a sentence's text:
    the text itself, or `<withheld: category>` - the category and never the value
    One sanitiser under every candidate log line,
    the acceptable alternative to editing each site."""
    cand = cand or {}
    category = str(cand.get("category") or "none")
    if withheld or f6_withheld(text, cand.get("quote"), cand.get("statement"),
                               cand.get("object"), category=category):
        return f"<withheld: {category if category != 'none' else 'sensitive'}>"
    return repr(str(text or "")[:120])


class WritePath:
    def __init__(self, cfg, store, encoders, gateway, measurements_reader):
        self.cfg = cfg
        self.store = store
        self.encoders = encoders
        self.gateway = gateway
        self._measurement = measurements_reader
        self.overrides: dict = {}
        self.counters = {k: 0 for k in COUNTER_KEYS}
        self.counters["extraction_seconds_total"] = 0.0
        self.counters["extraction_prompt_tokens_total"] = 0
        self.counters["extraction_calls"] = 0
        self.queue: TurnQueue | None = None
        self.queue_error: str | None = None
        # chat_id -> the last directive outcome for that chat, for the filter's
        # next-turn status line (GET /v1/memory/directive). Bounded; process state.
        self.last_directive: dict = {}
        self._processing = asyncio.Lock()
        # Adjudication has its own lock: three callers, and two of them
        # did not hold `_processing`, so one waiting item could be ruled on twice.
        self._adjudicating = asyncio.Lock()
        self._episode_locks: dict = {}
        self._episode_tasks: set = set()
        self._task: asyncio.Task | None = None
        self.last_tick: float | None = None
        self.last_error: str | None = None
        self.last_error_at: str | None = None
        self.last_error_overrides: dict | None = None
        self.last_success_at: str | None = None
        self._gate_checked: float = time.time()
        self.gate_transitions: list[dict] = []
        self.enabled, self.reason = self._gate()
        if self.enabled:
            try:
                self.queue = TurnQueue(cfg.queue_db, self.opt("queue_max"))
            except Exception as exc:  # a queue we cannot open is a disabled path
                self.queue_error = f"{type(exc).__name__}: {exc}"
                self.enabled, self.reason = False, "queue_unavailable"
                log.error("could not open the write queue at %s: %s", cfg.queue_db, exc)
        self._sync_switches()

    # ------------------------------------------------------- the extraction switches

    def _switch(self, name: str) -> bool:
        """The switch: the test override, else the config field, else ON (a config object
        built before this version has no such field)."""
        if name in self.overrides:
            return bool(self.overrides[name])
        return bool(getattr(self.cfg, name, True))

    def _sync_switches(self) -> dict:
        """Copy the three switches `extract.py` reads into it (`ex.SWITCHES`). Never raises."""
        try:
            return ex.set_switches(**{name: self._switch(name) for name in ex.SWITCHES})
        except Exception as exc:  # noqa: BLE001 - a switch never fails a batch
            log.warning("could not sync the extraction switches: %s: %s", type(exc).__name__, exc)
            return {}

    # ------------------------------------------------------------------ gate

    def _gate(self) -> tuple[bool, str]:
        """(enabled, reason). The measurement file outranks the config flag.

        """
        verified = self._measurement("backup_restore_verified")
        if verified is not True:
            return False, "backup_restore_not_verified"
        if not bool(self.cfg.write_path_enabled):
            return False, "disabled_by_config"
        return True, "backup_restore_verified"

    def _gate_source(self) -> str | None:
        """WHICH file the gate was read from, asked fresh each time.

        The reader is injected (`config.measurement` in the service, a lambda in
        a test), so the resolver rides on it as `source_of` and a reader without
        one simply answers None rather than a wrong string."""
        resolve = getattr(self._measurement, "source_of", None)
        if not callable(resolve):
            return None
        try:
            return resolve("backup_restore_verified")
        except Exception:  # noqa: BLE001 - /health must never fail over a field
            return None

    def regate(self, force: bool = False) -> dict:
        """Re-read the gate, at most once every `GATE_RECHECK_SECONDS`.


        Both transitions are honoured and both are logged. Closing is the one that
        matters — the marker exists to stop writes going into a store with no
        proven restore — and opening is honoured for the same reason a restart
        would have: the measurement is the permission.

        Never raises. A gate file that cannot be read leaves the path exactly as it
        is and says so once: "the marker is unreadable" is not "the restore was
        never verified", and treating it as the second would close the write path
        of a healthy platform over a transient file lock."""
        now = time.time()
        if not force and (now - self._gate_checked) < GATE_RECHECK_SECONDS:
            return {"checked": False, "enabled": self.enabled, "reason": self.reason}
        self._gate_checked = now
        try:
            enabled, reason = self._gate()
        except Exception as exc:  # noqa: BLE001 - see the docstring
            log.warning("could not re-read the write-path gate (%s: %s); leaving "
                        "it %s", type(exc).__name__, exc,
                        "OPEN" if self.enabled else "CLOSED")
            return {"checked": True, "error": f"{type(exc).__name__}: {exc}",
                    "enabled": self.enabled, "reason": self.reason}
        if enabled == self.enabled and reason == self.reason:
            return {"checked": True, "enabled": self.enabled, "reason": self.reason}
        log.warning("WRITE PATH GATE CHANGED: %s (%s) -> %s (%s)",
                    "enabled" if self.enabled else "disabled", self.reason,
                    "enabled" if enabled else "disabled", reason)
        self.gate_transitions.append(
            {"at": now_iso(), "from": self.reason, "to": reason, "enabled": enabled})
        del self.gate_transitions[:-16]
        self.enabled, self.reason = enabled, reason
        if enabled and self.queue is None:
            try:
                self.queue = TurnQueue(self.cfg.queue_db, self.opt("queue_max"))
                self.queue_error = None
            except Exception as exc:  # noqa: BLE001
                self.queue_error = f"{type(exc).__name__}: {exc}"
                self.enabled, self.reason = False, "queue_unavailable"
        return {"checked": True, "changed": True, "enabled": self.enabled,
                "reason": self.reason}

    def opt(self, name):
        if name in self.overrides:
            return self.overrides[name]
        return getattr(self.cfg, name)

    def set_overrides(self, values: dict) -> dict:
        applied = {}
        for key, raw in (values or {}).items():
            if key not in TUNABLE:
                raise KeyError(key)
            caster = TUNABLE[key]
            if caster is bool:
                value = raw if isinstance(raw, bool) else str(raw).lower() in (
                    "1", "true", "yes", "on")
            else:
                value = caster(raw)
            self.overrides[key] = value
            applied[key] = value
        if "queue_max" in applied and self.queue:
            self.queue.queue_max = int(applied["queue_max"])
        self._sync_switches()
        return applied

    def clear_overrides(self) -> dict:
        had = dict(self.overrides)
        self.overrides = {}
        if self.queue:
            self.queue.queue_max = int(self.cfg.queue_max)
        self._sync_switches()
        return had

    # --------------------------------------------------------------- observe

    def observe(self, user_id: str, chat_id: str, path: str, turn: dict) -> dict:
        """Accept one finished exchange. **No model call, no network, one INSERT.**



        * **Open WebUI's RAG wrapper comes off**. A turn from an unsaved
          chat arrives as `### Task: ... <context><source>...the whole document...
          </source></context>` plus what the person typed, and everything inside
          that document would otherwise be stored as something THE USER said.
        * **Credential shapes are masked**. The secret never reaches the
          queue database, the extraction prompt, Qdrant, or any later prompt.
        * **An unidentified writer is refused**. There is no shared
          memory, so a write under `anonymous` could only put one person's facts
          where another person's recall can find them."""
        if not self.enabled or self.queue is None:
            raise RuntimeError(self.reason)
        who = str(user_id or "").strip()
        if not who or who.lower() == ANONYMOUS:
            self.counters["anonymous_write_refusals"] += 1
            raise ValueError(
                "refusing to write memory for an unidentified caller: memory on "
                "this platform is per-user, and there "
                "is no shared store to put an unattributed turn in"
            )
        user_id = who
        turn = self._clean_turn(turn)
        client_stamped = turn.get("directive") is True
        directive = self.directive_of(turn)
        retract = self.retract_of(turn)
        if directive:
            # Stamped into the row so the worker does not have to re-derive it,
            # and so the durable queue records WHY this turn was treated as one.
            turn = {**turn, "directive": True, "directive_reason": directive}
            if not client_stamped:
                # read off the text by THIS engine's rule table, not decided by a
                # client - the worker puts a `DIRECTIVE_V1_FAMILY` reading to DIRECTIVE.v1 before acting on it
                turn["directive_by"] = "engine_rules"
        elif retract:
            # A WITHDRAWAL IS NOT A DIRECTIVE AND IS NOT EXTRACTED. The sentence
            # that asks for a codename to be forgotten contains the codename, so
            # letting it through the extractor is how the store ends up holding
            # what the user just asked it to drop. `directive: False` is the
            # client-facing flag the worker already honours; `retract` is the
            # record of why this row will be settled without an extraction call.
            turn = {**turn, "directive": False, "retract": True,
                    "retract_reason": retract}
            self.counters["retract_turns"] += 1
        # A turn the human asked for - either way round - is never the one
        # backpressure drops.
        overflow = int(self.opt("directive_overflow")) if (directive or retract) else 0
        depth_before = self.queue.depth()
        row_id, depth = self.queue.enqueue(user_id, chat_id, path, turn,
                                           overflow=overflow,
                                           user_reserve=int(self.opt("queue_user_reserve")),
                                           reserve_overflow=int(self.opt("queue_reserve_overflow")))
        if depth_before >= self.queue.queue_max + overflow:
            self.counters["reserve_accepted"] += 1
            log.warning(
                "queue is at %d (max %d) and %s holds fewer than %d pending turn(s) - accepted under the per-user "
                "reserve rather than refused",
                depth_before, self.queue.queue_max, user_id, int(self.opt("queue_user_reserve")),
            )
        if directive and depth_before >= self.queue.queue_max:
            self.counters["directive_overflow_accepted"] += 1
            log.warning(
                "queue is at %d (max %d) and this turn is a memory directive (%s) "
                "— accepted into the directive overflow rather than refused",
                depth_before, self.queue.queue_max, directive,
            )
        self.counters["observed"] += 1
        return {"id": row_id, "queue_depth": depth, "directive": directive,
                "retract": retract,
                # What this method changed about the text before writing it down,
                # echoed for the same reason `directive` and `retract` are: a
                # client should be able to SEE that its secret was masked and its
                # wrapper removed instead of assuming either.
                "unwrapped": bool(turn.get("unwrapped")),
                "secrets_redacted": int(turn.get("secrets_redacted") or 0),
                # the never-list numbers masked on the way in, by
                # category (`government_id`, `financial_account`), never the value
                "never_saved": list(turn.get("never_saved") or [])}

    def _clean_turn(self, turn: dict) -> dict:
        """The wrapper off and the credential shapes masked. Pure enough to run on
        the 50 ms path: two regex passes over one turn's text, no I/O.

        The ASSISTANT half is scanned for credentials too - the model quotes back
        what it was told - but it is never unwrapped, because the wrapper is only
        ever prepended to the user's message."""
        out = dict(turn or {})
        raw_user = str(out.get("user") or "")
        unwrapped = ex.unwrap_user_text(raw_user)
        if unwrapped != raw_user:
            self.counters["wrapper_strips"] += 1
            out["unwrapped"] = True
            out["wrapped_chars"] = len(raw_user)
            log.info("observe: Open WebUI's RAG wrapper came off this turn "
                     "(%d chars -> %d); the document's own sentences are not "
                     "things the user said", len(raw_user), len(unwrapped))
        found: dict = {}
        for key in ("user", "assistant"):
            text = unwrapped if key == "user" else str(out.get(key) or "")
            clean, hits = redact_mod.redact(text)
            out[key] = clean
            for name, n in (hits or {}).items():
                found[name] = found.get(name, 0) + n
        # the carried decision is a span of the user's text and is masked the same way (its
        # hits are the user text's own, not counted twice); a span that is not in the masked text is dropped here
        if out.get("carried"):
            carried, _ = redact_mod.redact(str(out.get("carried") or ""))
            located = ex.locate_carried(carried, out.get("user") or "")
            if located:
                out["carried"] = located
            else:
                out.pop("carried", None)
        # the never list's NUMBERS are masked by the same pass, with
        # their class, and reported apart - a SIN is not "a secret redacted", it is
        # something the platform never stores and says so (`never_saved`).
        never = redact_mod.never_categories(found)
        found = {k: v for k, v in found.items() if k not in redact_mod.NEVER_CLASSES}
        if never:
            out["never_saved"] = never
            self.counters["never_numbers_masked"] += 1
            log.warning("observe: masked never-list number(s) (%s) before storing this "
                        "turn - the number is not in the queue, the prompt or the store",
                        ", ".join(never))
        if found:
            n = redact_mod.count(found)
            self.counters["secret_shape_redactions"] += n
            out["secrets_redacted"] = n
            out["secret_shapes"] = sorted(found)
            # The CLASS and the count, never the value - the same rule the
            # knowledge base's redactor follows.
            log.warning("observe: masked %d credential shape(s) (%s) before "
                        "storing this turn - the secret is not in the queue, the "
                        "prompt or the store", n, ", ".join(sorted(found)))
        return out

    # ------------------------------------------------------------- directives

    def _reason_of(self, turn: dict) -> str | None:
        """Which directive rule this turn fires, of EITHER kind, or None.

        """
        if not bool(self.opt("directive_enabled")):
            return None
        if turn.get("directive") is True:
            return str(turn.get("directive_reason") or "client")
        if turn.get("directive") is False:
            # A client saying "not a directive" is believed about STORING. It can
            # still name a withdrawal, which is what the filter does when it has
            # already retracted in the inlet and wants this turn left alone.
            reason = turn.get("retract_reason")
            return str(reason) if turn.get("retract") and reason else None
        return ex.directive_reason(turn.get("user") or "")

    def directive_of(self, turn: dict) -> str | None:
        """Is this one turn an instruction to REMEMBER, and by which rule?

        """
        reason = self._reason_of(turn)
        return reason if ex.directive_kind(reason) == "store" else None

    def retract_of(self, turn: dict) -> str | None:
        """Is this one turn an instruction to FORGET, and by which rule?

        The engine does not act on it here: the withdrawal itself is
        `POST /v1/memory/retract`, which the Open WebUI filter calls in its inlet
        while the user's turn is still open, so the answer can say what was
        forgotten. What this decides is that the turn is NOT extracted - see
        `observe` and `_process_chat`."""
        reason = self._reason_of(turn)
        return reason if ex.directive_kind(reason) == "retract" else None

    def _directive_rows(self, rows: list[dict], turns: list[dict]) -> list[tuple]:
        """(row, turn, reason) for every turn in this batch that is a directive."""
        out = []
        for row, turn in zip(rows, turns):
            reason = self.directive_of(turn)
            if reason:
                out.append((row, turn, reason))
        return out

    async def _document_text(self, user_id: str, doc_id: str) -> str:
        """One document's text, read back out of `feiwa_docs` by its id.

        THE DOCUMENTS ARE NOT CARRIED THROUGH THE QUEUE. `POST
        /v1/memory/observe` has a 50 ms budget and the queue row is a durable
        record of an exchange, not a place to put 40 KB of PDF; the filter has
        already ingested the file (its `_keep_uploads`), so the text is in the
        corpus under the Open WebUI file id before the turn is ever observed. The
        observe carries the ID and this reads the text.

        **Scoped to the asking user, in the filter, always.** A directive can
        therefore never reach a document belonging to somebody else, whatever id
        it names — the same rule `store.docs_filter` enforces on the read path,
        spelled here as an exact match because a directive has no business reading
        even the shared corpus."""
        points = await self.store.scroll(
            self.cfg.collection_docs,
            {"must": [{"key": "doc_id", "match": {"value": doc_id}},
                      {"key": "user_id", "match": {"value": user_id}}]},
            limit=1024,
        )
        chunks = sorted(points,
                        key=lambda p: (p.get("payload") or {}).get("chunk_index") or 0)
        return "\n".join((p.get("payload") or {}).get("text") or "" for p in chunks)

    async def _directive_documents(self, user_id: str, turns: list[dict]) -> list[dict]:
        """`[{doc_id, name, text}]` for the documents attached to this batch's
        directive turns. Inline `text` is honoured when a caller supplies it (the
        tests do); otherwise the text comes out of `feiwa_docs`."""
        wanted, seen = [], set()
        for turn in turns:
            for entry in (turn.get("documents") or []):
                if not isinstance(entry, dict):
                    continue
                doc_id = str(entry.get("doc_id") or entry.get("id") or "").strip()
                name = str(entry.get("name") or entry.get("title") or doc_id
                           or "document")
                key = doc_id or name
                if key in seen:
                    continue
                seen.add(key)
                wanted.append({"doc_id": doc_id, "name": name,
                               "text": str(entry.get("text") or "")})
        out = []
        for doc in wanted:
            if not doc["text"].strip() and doc["doc_id"]:
                try:
                    doc["text"] = await self._document_text(user_id, doc["doc_id"])
                except Exception as exc:  # a document is an addition, never a gate
                    log.warning("could not read document %s for %s: %s: %s",
                                doc["doc_id"], user_id, type(exc).__name__, exc)
                    doc["text"] = ""
            if doc["text"].strip():
                out.append(doc)
            else:
                log.warning(
                    "directive names document %r (%s) but %s holds no text for it "
                    "under this user — the facts in that file cannot be extracted",
                    doc["name"], doc["doc_id"] or "no id", self.cfg.collection_docs,
                )
        return out

    # --------------------------------------------- what the user has withdrawn

    def _active_labels(self, user_id: str, rows: list[dict] | None = None,
                       turns: list[dict] | None = None,
                       result: dict | None = None) -> list[str]:
        """The labels this user has asked to forget and has not asked for again.


        AND A LATER DIRECTIVE RE-ASSERTS, BY THE QUEUE'S OWN ORDER. The turn that
        caused this bug is itself a `remember that ...`, so "any directive
        re-asserts" would re-assert from the very row this has to stop. A
        directive re-asserts a label only when the turn carrying it was ENQUEUED
        AFTER the withdrawal - which is what "the user asked for it again" means.

        """
        if self.queue is None:
            return []
        try:
            entries = self.queue.retracted_labels_for(user_id)
        except Exception as exc:  # noqa: BLE001 - never fail a batch on this
            log.warning("could not read the retracted labels for %s: %s: %s",
                        user_id, type(exc).__name__, exc)
            return []
        if not entries:
            return []
        reasserted = []
        for entry in entries:
            label = entry.get("label")
            when_row = int(entry.get("at_row") or 0)
            when = str(entry.get("at") or "")
            for row, turn in zip(rows or [], turns or []):
                if not self.directive_of(turn):
                    continue
                if when_row:
                    if int(row.get("id") or 0) <= when_row:
                        continue    # this row was already queued when they withdrew
                elif str(row.get("enqueued_at") or "") <= when:
                    continue        # a label written before `at_row` existed
                if retract_mod.text_carries_label(turn.get("user") or "", [label]):
                    reasserted.append(label)
                    break
        if reasserted:
            self.queue.clear_retracted_labels(user_id, reasserted)
            self.counters["label_reasserts"] += len(reasserted)
            # the count, and each label through `shown` - a
            # sensitive or never-list label is its category, never its text
            log.info("a later directive re-asserted %d withdrawn label(s) for %s: %s",
                     len(reasserted), user_id,
                     ", ".join(shown(label, withheld=f6_withheld(label)) for label in reasserted))
        labels = [e["label"] for e in entries if e.get("label") not in reasserted]
        if result is not None:
            result["retracted_labels"] = list(labels)
            result["labels_reasserted"] = reasserted
        return labels

    def _already_extracted_copies(self, user_id: str, chat_id: str, rows: list[dict],
                                  turns: list[dict]) -> set:
        if self.queue is None or not self._switch("directive_once"):
            return set()
        try:
            candidates = [(r, t) for r, t in zip(rows, turns) if not self.directive_of(t)]
            if not candidates:
                return set()
            finished = self.queue.extracted_rows_since(
                user_id, chat_id, stamp_seconds_ago(DIRECTIVE_COPY_WINDOW_S))
            claimed = {int(r["id"]) for r in rows}
            texts = set()
            for row in finished:
                if int(row["id"]) in claimed:
                    continue
                turn = json.loads(row["turn_json"])
                if self.directive_of(turn):
                    texts.add(ex.norm_text(turn.get("user") or ""))
            texts.discard("")
            return {int(r["id"]) for r, t in candidates
                    if ex.norm_text(t.get("user") or "") in texts}
        except Exception as exc:  # noqa: BLE001 - never fail a batch on this
            log.warning("could not read the extracted remember turns of chat %s: %s: %s",
                        chat_id, type(exc).__name__, exc)
            return set()

    async def _open_object_spans(self, user_id: str) -> set:
        """The `(normalised object, normalised source_span)` of every current claim of this user
        - what "one object from one quote" is compared against. Never raises; empty on failure."""
        try:
            flt = store_mod.current_facts_filter(user_id, now_iso(), utterances=False)
            scroll_all = getattr(self.store, "scroll_all", None)
            if scroll_all is not None:
                points = await scroll_all(self.cfg.collection_memory, flt, limit=256)
            else:
                points = await self.store.scroll(self.cfg.collection_memory, flt, limit=512)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read %s's open facts for the same-quote check: %s: %s",
                        user_id, type(exc).__name__, exc)
            return set()
        out = set()
        for p in points:
            payload = p.get("payload") or {}
            key = (ex.norm_text(payload.get("object")), ex.norm_text(payload.get("source_span")))
            if key[0] and key[1]:
                out.add(key)
        return out

    def _remember_directive(self, chat_id: str, record: dict) -> dict:
        self.last_directive[chat_id] = record
        while len(self.last_directive) > DIRECTIVE_MEMO_MAX:
            self.last_directive.pop(next(iter(self.last_directive)))
        return record

    # ------------------------------------------ F6: sensitive categories

    @staticmethod
    def _f6_refusal(cand: dict, directive_turn: bool) -> tuple | None:
        """`("never", category)`, `("sensitive", category)` or None, from the two
        fixed lists of sensitive and never-stored categories.

        * NEVER, even when asked: a never-list NUMBER in the candidate's `object`
          or `statement`, raw or masked (`redact.never_shape` - the number decides,
          never the model's `government_id` / `financial_account` label, which
          alone maps to `none`: banking with Meridian Bank is a fact); and the model's
          `criminal_history` / `immigration_status`. The quote never decides - it
          is the model's span and often the whole sentence.
        * SENSITIVE, not stored from a passing mention: the model's health, race
          or ethnicity, religious beliefs, politics, gender identity and other
          similar areas; and the health BELT, a first-person condition frame in
          the candidate's own quote (`extract.health_frame_refuses`, which keeps a
          first-person work / family / home statement). Stored when
          the user asked for it: a directive turn (the rule table, the filter's
          flag, a panel add or edit - `directive_reason: panel`) or the model's
          `asked_to_remember`. Pure."""
        number = (redact_mod.never_shape(str(cand.get("object") or ""))
                  or redact_mod.never_shape(str(cand.get("statement") or "")))
        if number:
            return ("never", number)
        category = str(cand.get("category") or "none")
        if category in ex.F6_NEVER_NUMBERS:
            category = "none"
        if category in ex.F6_NEVER_TOPICS:
            return ("never", category)
        if directive_turn or cand.get("asked_to_remember") is True:
            return None
        if category in ex.F6_SENSITIVE:
            return ("sensitive", category)
        if ex.health_frame_refuses(cand.get("quote"), category):
            return ("sensitive", "health")
        return None

    #: what may stand between two spans of ONE statement (the joined-span rule)
    _F6_JOIN_WORDS = frozenset("on in with while as at under via for since after".split())

    def _f6_joined(self, cand: dict, topics: list, rows: list, turns: list) -> tuple | None:
        """`("never", category)` when this candidate's quote runs straight into a
        never-list TOPIC refusal's quote in the same turn - one statement the 4B
        split in two. Pure but for `_locate`."""
        if cand.get("_source") not in (None, "turn"):
            return None
        quote = str(cand.get("quote") or "")
        row, _ = self._locate(quote, rows, turns)
        text = ""
        for r, t in zip(rows, turns):
            if int(r["id"]) == int(row):
                text = str(t.get("user") or "")
        low = text.lower()
        for t_row, t_quote, category in topics:
            if int(t_row) != int(row):
                continue
            a, b = low.find(quote.lower()), low.find(str(t_quote).lower())
            if a < 0 or b < 0:
                continue
            a_end, b_end = a + len(quote), b + len(t_quote)
            if (a <= b and a_end >= b_end) or (b <= a and b_end >= a_end):
                continue                    # containment: the quote does not decide
            gap = low[a_end:b] if a_end <= b else (low[b_end:a] if b_end <= a else "")
            if any(ch in gap for ch in ",;:-") or len(gap.split()) > 2:
                continue
            if all(w in self._F6_JOIN_WORDS for w in gap.split()):
                return ("never", category)
        return None

    def _f6_drop(self, user_id: str, refusal: tuple, result: dict) -> None:
        """Count and log one never-list refusal - the CATEGORY, never the text."""
        kind, category = refusal
        self.counters["discarded"] += 1
        result["discarded"] += 1
        if kind == "never":
            self.counters["never_list_refusals"] += 1
            if category not in result.setdefault("not_saved", []):
                result["not_saved"].append(category)
            log.info("F6 never-list guard: refused a candidate for %s - %s is never "
                     "stored, even when asked", user_id, category)
            return
        self.counters["sensitive_drops"] += 1
        result["sensitive_dropped"] = int(result.get("sensitive_dropped") or 0) + 1
        log.info("F6 sensitive guard: did not store a candidate for %s - category %s, "
                 "and the user did not ask for it to be remembered", user_id, category)

    # ----------------------------------------------------------------- worker

    def start(self, loop_forever: bool = True):
        if not self.enabled:
            log.warning("write path DISABLED (%s) — no worker started", self.reason)
            return
        if loop_forever and self._task is None:
            self._task = asyncio.create_task(self._loop(), name="feiwa-memory-writer")
            log.info(
                "write path ENABLED (%s); worker every %.1fs, idle %ss, voice defer "
                "%ss, queue %s (max %s)",
                self.reason, self.cfg.worker_tick_seconds, self.opt("idle_seconds"),
                self.opt("voice_defer_seconds"), self.cfg.queue_db,
                self.opt("queue_max"),
            )

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _loop(self):
        while True:
            try:
                await asyncio.sleep(float(self.cfg.worker_tick_seconds))
                self.regate()
                if self.opt("worker_enabled"):
                    await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a worker that dies silently is the worst case
                self._note_error(f"{type(exc).__name__}: {exc}")
                log.exception("write worker tick failed")

    def _note_error(self, msg: str) -> None:
        """The worker's last failure, with its instant and the TEST OVERRIDE (if
        any) it happened under."""
        self.last_error = msg
        self.last_error_at = now_iso()
        self.last_error_overrides = dict(getattr(self, "overrides", None) or {}) or None

    def _note_success(self) -> None:
        """A model call that worked: whatever failed before is history now, and
        /health stops reporting it as the worker's state."""
        # getattr: a test double may build this object without `__init__`
        # (test_51 does), and a recovery line must never fail a commit.
        self.last_success_at = now_iso()
        previous = getattr(self, "last_error", None)
        if previous is not None:
            log.info("write path recovered: the last error (%s, at %s%s) is "
                     "cleared by a successful call", str(previous)[:120],
                     getattr(self, "last_error_at", None),
                     " under a TEST OVERRIDE"
                     if getattr(self, "last_error_overrides", None) else "")
        self.last_error = None
        self.last_error_at = None
        self.last_error_overrides = None

    def _eligible(self, now: float) -> list[dict]:
        """Chats whose idle boundary has passed.

        A chat holding ANY voice turn waits for `MEMORY_VOICE_DEFER_SECONDS`, never
        for the ordinary idle timer — the architecture makes deferral on voice
        unconditional, and a mixed chat is still a chat a voice turn is waiting in."""
        out = []
        for chat in self.queue.pending_chats():
            deferred = "voice" in chat["paths"]
            threshold = float(
                self.opt("voice_defer_seconds") if deferred else self.opt("idle_seconds")
            )
            chat["deferred"] = deferred
            chat["idle_for"] = now - chat["newest_epoch"]
            if chat["idle_for"] >= threshold:
                out.append(chat)
        return out

    async def tick(self) -> dict:
        if not self.enabled or self.queue is None:
            return {"chats": []}
        self.last_tick = time.time()
        results = []
        for chat in self._eligible(time.time())[: int(self.opt("worker_batch"))]:
            results.append(await self.process_chat(chat["chat_id"], chat["user_id"]))
        retried = await self.retry_adjudications()
        return {"chats": results, "adjudications_retried": retried}

    async def flush(self, chat_id: str | None = None,
                    user_id: str | None = None) -> dict:
        """`{chat_id}` forces that chat now; `{}` runs the idle boundary for every
        chat that has reached it. Both wait for the work, so a test can assert
        immediately afterwards instead of polling.

        """
        if not self.enabled or self.queue is None:
            raise RuntimeError(self.reason)
        results = []
        if chat_id:
            rows = self.queue.rows_for(chat_id, user_id=user_id)
            users = list(dict.fromkeys(r["user_id"] for r in rows))
            if user_id and user_id not in users:
                users = [user_id]
            for who in (users or [user_id]):
                results.append(await self.process_chat(chat_id, who))
            retried = await self.retry_adjudications(chat_id=chat_id)
        else:
            for chat in self._eligible(time.time()):
                results.append(await self.process_chat(chat["chat_id"], chat["user_id"]))
            retried = await self.retry_adjudications()
        return {
            "flushed": len(results),
            "chats": results,
            "adjudications_retried": retried,
            "queue": self.queue.counts(),
            # The directive outcome for the chat that was flushed, so the caller
            # that is holding the user's turn open can put the truth on the status
            # line without a second round trip. `null` when THIS flush extracted no
            # directive — read off this run's own result, never off the memo, so a
            # flush that did nothing cannot report the last one's facts as its own.
            "directive": self._directive_for(chat_id, user_id, results),
        }

    def _directive_for(self, chat_id, user_id, results: list) -> dict | None:
        if not chat_id:
            return None
        mine = [r for r in results
                if r.get("directive") and (not user_id or r.get("user_id") == user_id)]
        if not mine:
            return None
        record = self.last_directive.get(chat_id)
        if not record:
            return None
        if record.get("user_id") != mine[0].get("user_id"):
            return None
        return record

    # ------------------------------------------------------------ extraction

    async def _open_facts(self, user_id: str, limit: int) -> list[dict]:
        flt = store_mod.memory_filter(user_id, now_iso(), utterances=False)
        scroll_all = getattr(self.store, "scroll_all", None)
        if scroll_all is not None:
            points = await scroll_all(self.cfg.collection_memory, flt, limit=256,
                                      max_points=max(limit * 16, 512))
        else:
            points = await self.store.scroll(self.cfg.collection_memory, flt,
                                             limit=max(limit * 2, 64))
        facts = []
        for p in points:
            payload = dict(p.get("payload") or {})
            payload["id"] = p.get("id")
            facts.append(payload)
        facts.sort(key=lambda f: (f.get("valid_from") or ""), reverse=True)
        return facts[:limit]

    async def _extract_call(self, messages: list[dict], user_id: str,
                            max_tokens: int, node: str = "extract") -> tuple:
        """One schema-constrained extraction call, and its parsed candidates.

        Lifted out of `_process_chat` unchanged when the directive pass needed the
        same call with a different prompt: two call sites with the same intentions
        drift, and the one that drifts would be the one that runs unattended."""
        answer = await self.gateway.chat(
            messages,
            max_tokens=int(max_tokens),
            user=user_id,
            node=node,
            budget=QueryBudget(4),
            model=self.opt("extraction_model"),
            timeout=float(self.cfg.extraction_timeout_s),
            path="memory-write",
            extra={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "facts", "schema": ex.FACT_JSON_SCHEMA},
                }
            },
        )
        if not self._switch("extraction_salvage"):
            return answer, ex.parse_facts(answer["content"])
        # an answer cut at its token budget keeps its complete candidates and is a SUCCESS -
        # the identical request at temperature 0 would be cut the same way, so a retry only spends the row's attempts.
        # `cut` carries counts and the finish reason, never the answer's text.
        candidates, cut = ex.parse_facts_salvaged(answer["content"])
        if cut is not None:
            answer["cut"] = {**cut, "completion_tokens": (answer.get("usage") or {}).get("completion_tokens"),
                             "finish_reason": answer.get("finish_reason")}
        return answer, candidates

    def _note_cut(self, chat_id: str, node: str, answer: dict, max_tokens: int, counter: str) -> dict | None:
        """Count a cut answer and say so in ONE WARNING line - ids, token counts and the
        number kept, no answer text (the ERROR line it replaces carried the answer's first 200 characters). Returns
        the cut record for the batch's result, or None for an answer that was not cut."""
        cut = answer.get("cut") if isinstance(answer, dict) else None
        if not cut:
            return None
        self.counters[counter] += 1
        self.counters["extraction_cut_kept"] += int(cut.get("kept") or 0)
        log.warning(
            "chat %s: the extraction answer was cut at the token budget (%s of %d, finish %s; node %s, prompt %s "
            "tokens); %d complete candidate(s) kept, the unfinished one dropped - not retried",
            chat_id, cut.get("completion_tokens"), int(max_tokens), cut.get("finish_reason"), node,
            (answer.get("usage") or {}).get("prompt_tokens"), int(cut.get("kept") or 0))
        return dict(cut)

    @staticmethod
    def _triple(cand: dict) -> tuple:
        return (ex.norm_text(cand.get("subject")),
                ex.norm_predicate(cand.get("predicate") or ""),
                ex.norm_text(cand.get("object")))

    @staticmethod
    def _quote_span(quote, turns: list[dict]) -> tuple | None:
        q = ex.norm_text(quote)
        if len(q) < 3:
            return None
        for i, turn in enumerate(turns):
            j = ex.norm_text(turn.get("user") or "").find(q)
            if j >= 0:
                return (i, j, j + len(q))
        return None

    #: words that carry no reading of their own - the stem-stopword list (`extract._STEM_STOPWORDS`), the same words.
    #: Memory span rule counts the OTHER words of a sentence (`_span_kept`).
    _SPAN_FILLER = frozenset("""
    the a an of for to in on at my our your his her their its is are was were be been being this that these
    those and or it with by from as user users s i me mine myself you he him she they them we us who which
    what
    """.split())

    @classmethod
    def _span_kept(cls, cand: dict, text: str) -> int:
        """How much of `text` - the stretch of the user's sentence two overlapping quotes cover together, in
        `ex.norm_text` form - this candidate keeps: the number of distinct content words of `text` (not in
        `_SPAN_FILLER`) its STATEMENT carries, compared by the stem key (a word's first four letters, a
        shorter word whole); its subject, predicate and object stand in when it has no statement. The
        statement, not the object, because the predicate often carries the reading (`commutes_by_cycle | to
        work`). Memory span rule. Pure."""
        def key(word):
            return word if len(word) < 4 else word[:4]
        want = {key(w) for w in text.split() if w not in cls._SPAN_FILLER}
        said = str(cand.get("statement") or "").strip() or " ".join(
            str(cand.get(k) or "") for k in ("subject", "predicate", "object"))
        return len(want & {key(w) for w in ex.norm_text(said).split()})

    def _span_keepable(self, cand: dict, user_id: str, rows: list[dict], turns: list[dict], labels,
                       user_text: str, privacy_only: bool = False) -> bool:
        """Would the per-candidate guards of `_process_chat`'s commit loop keep this candidate on its own
        fields? The same calls in the same order - a withdrawn label, F6 with its turn's directive flag,
        `asserted`, `min_confidence`, the quote in the user's own text, a predicate and an object, the claim
        guard (question, task, durability, not about the user, instruction) and the role guard - with no
        counter moved, no line logged and nothing written onto the candidate. `privacy_only` stops after
        the two privacy guards (the label and F6). Memory span rule asks the whole of it of the
        completing pass's reading and the privacy half of the first pass's. Pure but for `_locate`'s clock."""
        quote = str(cand.get("quote") or "")
        if labels and retract_mod.text_carries_label(
                " ".join(str(cand.get(k) or "") for k in ("quote", "statement", "object", "subject")),
                labels):
            return False
        row, _ = self._locate(quote, rows, turns)
        directive_turn = any(int(r["id"]) == int(row) and bool(self.directive_of(t))
                             for r, t in zip(rows, turns))
        if self._f6_refusal(cand, directive_turn):
            return False
        if privacy_only:
            return True
        if cand.get("kind") != "asserted":
            return False
        if float(cand.get("confidence") or 0) < float(self.opt("min_confidence")):
            return False
        if ex.source_of(quote, user_text, []) != "turn":
            return False
        probe = dict(cand, subject=ex.canonical_subject(str(cand.get("subject") or ""), user_id),
                     predicate=ex.norm_predicate(cand.get("predicate") or ""))
        if not probe["predicate"] or not probe.get("object"):
            return False
        refusal = ex.claim_refusal(self._sentence_for(quote, row, rows, turns), quote,
                                   directive=directive_turn)
        if refusal and refusal[0] in ("question", "task_reference", "durability", "about_user",
                                      "instruction"):
            return False
        return not ex.role_as_name(probe)

    def _span_replace(self, cand: dict, span: tuple, incumbent: list, candidates: list, seen: set,
                      chat_id: str, user_id: str, rows: list[dict], turns: list[dict], labels,
                      user_text: str) -> bool:
        s, old = incumbent
        lo, hi = min(span[1], s[1]), max(span[2], s[2])
        text = ex.norm_text(turns[span[0]].get("user") or "")[lo:hi]
        mine, theirs = self._span_kept(cand, text), self._span_kept(old, text)
        if mine <= theirs:
            return False
        if not (self._span_keepable(old, user_id, rows, turns, labels, user_text, privacy_only=True)
                and self._span_keepable(cand, user_id, rows, turns, labels, user_text)):
            return False
        at = next((i for i, c in enumerate(candidates) if c is old), None)
        if at is None:
            return False
        cand["_pass"] = "directive"
        candidates[at] = cand
        incumbent[0], incumbent[1] = (span[0], lo, hi), cand
        seen.add(self._triple(cand))
        log.info("chat %s: the span rule kept the completing pass's fuller reading of one statement (%d "
                 "content words of the sentence against the first pass's %d) in its place", chat_id,
                 mine, theirs)
        return True

    async def process_chat(self, chat_id: str, user_id: str | None) -> dict:
        async with self._processing:
            return await self._process_chat(chat_id, user_id)

    async def settle_user(self, user_id: str, deadline_s: float = 8.0) -> dict:
        """

        THE HOLE. `retract_core` can only close points that are IN Qdrant, and the
        idle boundary is two minutes: *"I live in Westvale these days."* … thirty
        seconds later *"Actually forget that I live in Westvale."* answered `count:
        0`, `memory: nothing to forget` — and ninety seconds after that the worker
        extracted the first turn and stored the fact and the sentence. The user was
        told the platform had nothing of theirs, and then it had it.

        Bounded by a deadline the caller sets, because the person is waiting: the
        filter allows 10 s for the whole withdrawal. On a timeout the withdrawal
        proceeds against whatever IS in the store, and `record_retraction` still
        sweeps the queue rows that carry the labels it found — so the worst case is
        the behaviour this platform had yesterday, never worse."""
        out = {"user_id": user_id, "chats": [], "timed_out": False}
        if not self.enabled or self.queue is None or not user_id:
            return out
        until = time.time() + max(0.0, float(deadline_s))
        for chat in self.queue.pending_chats(user_id=user_id):
            left = until - time.time()
            if left <= 0:
                out["timed_out"] = True
                break
            try:
                result = await asyncio.wait_for(
                    self.process_chat(chat["chat_id"], user_id), timeout=left)
            except asyncio.TimeoutError:
                out["timed_out"] = True
                log.warning("settle_user(%s): %s did not finish inside the "
                            "withdrawal's deadline; retracting against what is "
                            "stored", user_id, chat["chat_id"])
                break
            except Exception as exc:  # noqa: BLE001 - a withdrawal is not a write
                out["timed_out"] = True
                log.warning("settle_user(%s): %s failed (%s: %s); retracting "
                            "against what is stored", user_id, chat["chat_id"],
                            type(exc).__name__, exc)
                break
            out["chats"].append({k: result.get(k) for k in
                                 ("chat_id", "turns", "committed", "utterances")})
        return out

    async def _process_chat(self, chat_id: str, user_id: str | None) -> dict:
        self._sync_switches()
        rows = self.queue.claim(chat_id, user_id)
        result = {
            "chat_id": chat_id, "user_id": user_id, "turns": len(rows),
            "candidates": 0, "committed": [], "duplicates": 0, "conflicts": 0,
            "awaiting": 0, "discarded": 0, "quote_guard_drops": 0,
            "directive": None, "documents": [], "directive_candidates": 0,
            "directive_seconds": None, "committed_detail": [],
            "retract_turns": 0,
            "retracted_labels": [], "retracted_label_skips": 0,
            "retracted_label_utterances": 0, "labels_reasserted": [],
            # The verbatim sentences stored for this batch, and the ones
            # a re-extraction correctly recognised as already stored.
            "utterances": [], "utterances_deduped": 0,
            "secrets_redacted": 0, "markup_utterances": 0,
            # the never-list categories refused on this batch
            # (the directive record's `not_saved`) and the sensitive candidates
            # not stored from a passing mention
            "not_saved": [], "sensitive_dropped": 0, "sensitive_utterance_skips": 0,
            "extraction_seconds": None, "prompt_tokens": None, "model": None,
            "error": None,
            # the outlet copies of an extracted remember turn that were not extracted
            # again, and the escalated candidates the adjudicator did not commit
            "directive_copies": 0, "rejected": 0,
        }
        if not rows:
            return result
        claimed = list(dict.fromkeys(r["user_id"] for r in rows))
        if len(claimed) > 1:
            self.counters["mixed_user_batches"] += 1
            ids = [int(r["id"]) for r in rows]
            self.queue.finish(ids, STATE_DROPPED, "mixed-user batch refused")
            log.error(
                "REFUSING a batch of chat %s: it carries %d users (%s). Nothing "
                "was extracted and the %d row(s) were dropped - a memory committed "
                "to the wrong person cannot be taken back.",
                chat_id, len(claimed), ",".join(claimed[:4]), len(ids))
            result["error"] = f"mixed-user batch: {len(claimed)} users"
            result["turns"] = 0
            return result
        user_id = claimed[0]
        result["user_id"] = user_id
        turns = [json.loads(r["turn_json"]) for r in rows]
        # What `observe` masked on the way in, carried onto the status line.
        result["secrets_redacted"] = sum(
            int(t.get("secrets_redacted") or 0) for t in turns)

        keep = [(r, t) for r, t in zip(rows, turns) if not self.retract_of(t)]
        dropped = len(rows) - len(keep)
        if dropped:
            withdrawals = [int(r["id"]) for r, t in zip(rows, turns)
                           if self.retract_of(t)]
            self.queue.finish(withdrawals, STATE_DONE)
            log.info("chat %s: %d withdrawal turn(s) settled without extraction",
                     chat_id, dropped)
            result["retract_turns"] = dropped
            rows = [r for r, _ in keep]
            turns = [t for _, t in keep]
            if not rows:
                result["turns"] = 0
                return result

        copies = self._already_extracted_copies(user_id, chat_id, rows, turns)
        if copies:
            self.queue.finish(sorted(copies), STATE_DONE)
            self.counters["directive_copies_skipped"] += len(copies)
            result["directive_copies"] = len(copies)
            log.info("chat %s: %d outlet cop%s of an extracted remember turn not extracted again",
                     chat_id, len(copies), "y" if len(copies) == 1 else "ies")
            keep = [(r, t) for r, t in zip(rows, turns) if int(r["id"]) not in copies]
            rows = [r for r, _ in keep]
            turns = [t for _, t in keep]
            if not rows:
                self._report(chat_id, user_id, result)
                result["episode"] = self._schedule_episode(user_id, chat_id)
                return result
        row_ids = [int(r["id"]) for r in rows]

        # an UNSTAMPED turn the engine's own rule table read as a `note_that` /
        # `for_the_record` / `opener_statement` directive is put to DIRECTIVE.v1 first; a "no" makes it an ordinary
        # turn for everything below (the ordinary pass still runs over it).
        await self._confirm_engine_directives(user_id, chat_id, turns, result)

        labels = self._active_labels(user_id, rows, turns, result)

        known = await self._open_facts(user_id, int(self.opt("open_facts_in_prompt")))
        messages = ex.build_messages(turns, known, int(self.opt("open_facts_in_prompt")))
        t0 = time.time()
        try:
            answer, candidates = await self._extract_call(
                messages, user_id, int(self.cfg.extraction_max_tokens)
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            self.counters["extraction_errors"] += 1
            self._note_error(msg)
            log.error("extraction failed for chat %s: %s", chat_id, msg)
            result.update(self._retry_rows(row_ids, msg, chat_id))
            result["error"] = msg
            await self._store_utterances(user_id, chat_id, rows, turns, [], result,
                                         labels=labels)
            return result

        took = time.time() - t0
        self._note_success()
        prompt_tokens = (answer.get("usage") or {}).get("prompt_tokens")
        self.counters["batches"] += 1
        self.counters["extraction_calls"] += 1
        self.counters["extraction_seconds_total"] += took
        self.counters["extraction_prompt_tokens_total"] += int(prompt_tokens or 0)
        result["extraction_seconds"] = round(took, 3)
        result["prompt_tokens"] = prompt_tokens
        result["model"] = answer.get("model")
        # a cut answer's complete candidates go on exactly as a whole answer's would - the
        # guards, the commit, the sentences, the report and the episode - and the rows end `done`.
        cut = self._note_cut(chat_id, "extract", answer, int(self.cfg.extraction_max_tokens), "extraction_cut")
        if cut:
            result["cut"] = cut

        # ---- the SECOND pass: the user asked to be remembered ----------------
        # Additive, never a replacement. Every conversation without a directive
        # extracts identically: this runs only when a turn in the batch is a
        # directive AND there is something the first pass could not reach — a
        # document it never saw, or nothing at all to show for itself — or,
        # since the completing pass, when the first pass found SOME of it (below).
        documents: list[dict] = []
        directives = self._directive_rows(rows, turns)
        if directives:
            documents = await self._directive_documents(user_id, turns)
            result["directive"] = directives[0][2]
            result["documents"] = [d["name"] for d in documents]
            usable = [c for c in candidates if c.get("kind") == "asserted"
                      and float(c.get("confidence") or 0) >= float(self.opt("min_confidence"))]
            complete = (bool(usable) and not documents
                        and self._switch("directive_complete")
                        and ex.switch("predicate_family")
                        and not is_panel_chat(chat_id))
            if documents or not usable or complete:
                self.counters["directives"] += 1
                if complete:
                    self.counters["directive_complete_runs"] += 1
                # the completing pass reads THE REMEMBER TURNS ONLY - the directive rows'
                # turns, the set the repairs join below - never a sibling turn of the batch. The directive
                # prompt heads what it reads "THE DIRECTIVE, in the user's own words", and the 4B labelled a
                # sibling turn's health passing mention `asked_to_remember` (3 of 3), which F6 then let
                # through. On the two existing triggers the pass reads every turn, as it always has.
                d_turns = [t for _, t, _ in directives] if complete else turns
                d0 = time.time()
                d_answer, d_candidates, d_failure = None, [], None
                try:
                    d_answer, d_candidates = await self._extract_call(
                        ex.build_directive_messages(
                            d_turns, known, int(self.opt("open_facts_in_prompt")),
                            documents=documents,
                            doc_chars=int(self.opt("directive_doc_chars")),
                            max_facts=int(self.opt("directive_max_facts")),
                        ),
                        user_id,
                        int(self.cfg.directive_max_tokens),
                        node="extract-directive",
                    )
                except Exception as failure:  # noqa: BLE001 - handled below, by trigger
                    d_failure = failure
                if d_failure is not None and complete:
                    # ADDITIVE, NEVER DESTRUCTIVE: the first pass's candidates go on to the guards
                    # and the commit exactly as they would have without this pass - nothing retried, nothing
                    # put back on the queue, `last_error` untouched (no data was lost). The line carries the
                    # chat id, the exception's class and a count, never the user's text.
                    self.counters["directive_complete_errors"] += 1
                    log.warning("chat %s: the completing directive pass failed (%s); the first pass's %d "
                                "candidate(s) are committed as they would have been without it - nothing "
                                "retried, nothing lost", chat_id, type(d_failure).__name__, len(candidates))
                elif d_failure is not None:
                    exc = d_failure
                    msg = f"{type(exc).__name__}: {exc}"
                    self.counters["directive_errors"] += 1
                    self.counters["extraction_errors"] += 1
                    self._note_error(msg)
                    log.error("DIRECTIVE extraction failed for chat %s (%s): %s",
                              chat_id, result["directive"], msg)
                    retried = self._retry_rows(row_ids, msg, chat_id)
                    result.update(retried)
                    result["error"] = msg
                    self._remember_directive(chat_id, {
                        "chat_id": chat_id, "user_id": user_id,
                        "reason": result["directive"], "state": "failed",
                        "error": msg, "facts": 0,
                        "retry": retried.get("retry"),
                        "next_try_at": retried.get("next_try_at"),
                        "documents": result["documents"], "at": now_iso(),
                    })
                    await self._store_utterances(user_id, chat_id, rows, turns, [],
                                                 result, labels=labels)
                    return result
                else:
                    self.counters["extraction_calls"] += 1
                    self.counters["extraction_seconds_total"] += time.time() - d0
                    self.counters["extraction_prompt_tokens_total"] += int(
                        (d_answer.get("usage") or {}).get("prompt_tokens") or 0)
                    result["directive_seconds"] = round(time.time() - d0, 3)
                    result["directive_candidates"] = len(d_candidates)
                    # a cut directive answer commits its complete candidates; the record
                    # counts what was committed, as for any directive
                    d_cut = self._note_cut(chat_id, "extract-directive", d_answer,
                                           int(self.cfg.directive_max_tokens), "directive_cut")
                    if d_cut:
                        result["directive_cut"] = d_cut
                # A pass-2 proposal the first pass already made is not a second
                # fact. Deduped here, before the guards, so the counters read as
                # "what the directive added" rather than "what it proposed".
                seen = {self._triple(c) for c in candidates}
                # THE SPAN RULE, on the completing pass only: a proposal whose quote
                # overlaps the quote of ANY first-pass candidate - kept or later refused - is that
                # statement again (`commutes_by_cycle | to work` beside `commutes_by | cycling`), so it is
                # not a second fact and is counted as the duplicate it is. A guard already ruled on that
                # statement, and this pass does not re-litigate it. Taken before any proposal is appended.
                incumbents = ([[s, c] for c, s in ((c, self._quote_span(c.get("quote"), turns))
                                                   for c in candidates) if s] if complete else [])
                span_user_text = ex.user_text(turns) if complete else ""
                for cand in d_candidates:
                    if self._triple(cand) in seen:
                        self.counters["directive_duplicates"] += 1
                        continue
                    if complete:
                        span = self._quote_span(cand.get("quote"), turns)
                        rivals = ([inc for inc in incumbents if span[0] == inc[0][0]
                                   and span[1] < inc[0][2] and inc[0][1] < span[2]] if span else [])
                        if rivals:
                            self.counters["directive_duplicates"] += 1
                            if len(rivals) == 1:
                                self._span_replace(cand, span, rivals[0], candidates, seen, chat_id,
                                                   user_id, rows, turns, labels, span_user_text)
                            continue
                    seen.add(self._triple(cand))
                    cand["_pass"] = "directive"
                    candidates.append(cand)

        result["candidates"] = len(candidates)
        self.counters["extracted"] += len(candidates)
        # the sentences of this batch's remember turns STORABLE.v1 refuses (normalised);
        # read by the verbatim path only
        storable_refused = await self._storable_refusals(user_id, chat_id, rows, turns, result)

        # ---- the guards, in the order that makes the cheapest one first ------
        turns_user_text = ex.user_text(turns)
        # row id -> was THAT turn one the user asked to be remembered
        directive_rows = {int(r["id"]): bool(self.directive_of(t))
                          for r, t in zip(rows, turns)}
        kept = []
        # Every candidate whose quote IS the user's own text, whatever happens to
        # the candidate afterwards. A quote is not a claim, so the guards that
        # protect claims — `inferred`, low confidence, a duplicate, a conflict
        # still awaiting a verdict — have no bearing on whether the user said the
        # sentence. Groundedness does, and it is checked exactly once here.
        grounded_quotes = []
        # the quotes of candidates refused as sensitive or
        # never-list - no verbatim sentence carrying one is stored, on either path
        f6_blocked: list = []
        # ...and the never-list TOPIC refusals (row, quote, category), for the
        # joined-span rule below
        f6_topics: list = []
        directive_kept = 0
        for cand in candidates:
            if labels and retract_mod.text_carries_label(
                    " ".join(str(cand.get(k) or "") for k in
                             ("quote", "statement", "object", "subject")),
                    labels):
                self.counters["retracted_label_skips"] += 1
                self.counters["discarded"] += 1
                result["retracted_label_skips"] += 1
                result["discarded"] += 1
                log.info("retraction guard: dropped a candidate for %s carrying a "
                         "withdrawn label: %s", user_id, shown(cand.get("quote"), cand))
                continue
            # THE ASSISTANT'S OWN WORDS, HELD UP FOR CHECKING, ARE NOT THE USER'S
            # (a turn quoting "you told me: '... So the build is broken.'" -> `The user asserts that the build is
            # broken`). Here, before `grounded_quotes`, for the same reason as the label guard above: a quote
            # counted there is stored as a verbatim sentence even when the candidate is dropped.
            if self._reported_refusal(cand, rows, turns, directive_rows, user_id, result):
                continue
            cand_docs = documents if cand.get("_pass") == "directive" else []
            source = ex.source_of(cand["quote"], turns_user_text, cand_docs)
            cand["_source"] = source
            f6_row, _ = self._locate(cand["quote"], rows, turns)
            f6 = self._f6_refusal(cand, bool(directive_rows.get(int(f6_row))))
            if f6:
                self._f6_drop(user_id, f6, result)
                if source == "turn":
                    f6_blocked.append(cand["quote"])
                    if f6[0] == "never" and f6[1] in ex.F6_NEVER_TOPICS:
                        f6_topics.append((int(f6_row), cand["quote"], f6[1]))
                continue
            if source == "turn":
                grounded_quotes.append(cand["quote"])
            if cand["kind"] != "asserted":
                self.counters["inferred_drops"] += 1
                self.counters["discarded"] += 1
                result["discarded"] += 1
                continue
            if cand["confidence"] < float(self.opt("min_confidence")):
                self.counters["low_confidence_drops"] += 1
                self.counters["discarded"] += 1
                result["discarded"] += 1
                continue
            if source is None:
                self.counters["quote_guard_drops"] += 1
                self.counters["discarded"] += 1
                result["quote_guard_drops"] += 1
                result["discarded"] += 1
                if cand.get("_pass") == "directive":
                    self.counters["directive_quote_guard_drops"] += 1
                log.warning(
                    "quote guard dropped a fact for %s: quote %s is in neither the "
                    "user's own text nor %s", user_id, shown(cand["quote"], cand),
                    ("any attached document" if cand_docs else "(no documents)"),
                )
                continue
            if (cand.get("_pass") == "directive"
                    and directive_kept >= int(self.opt("directive_max_facts"))):
                # The cap is enforced HERE and not only asked for in the prompt:
                # rule 10 is a request, and a 4B that enumerates a whole dossier
                # would otherwise write forty facts into a store that is kept for
                # ever. Dropped quietly — they were never wrong, only too many.
                self.counters["discarded"] += 1
                result["discarded"] += 1
                continue
            cand["subject"] = ex.canonical_subject(cand["subject"], user_id)
            cand["predicate"] = ex.norm_predicate(cand["predicate"])
            if not cand["predicate"] or not cand["object"]:
                self.counters["discarded"] += 1
                result["discarded"] += 1
                continue
            src_row, ts = self._locate(cand["quote"], rows, turns)
            cand["source_turn_id"] = src_row
            cand["chat_id"] = chat_id
            cand["valid_from"] = ts
            # Did the user ASK for this turn to be remembered? Carried on the
            # candidate so it survives the durable queue into adjudication, and
            # read by `_reasserted_after_withdrawal`: a fact the user
            # withdrew may be stored again when they themselves ask for it again,
            # and may never come back on its own.
            cand["_directive_turn"] = bool(directive_rows.get(int(src_row)))
            # A DOCUMENT-SOURCED candidate gets none: `anchor_name` appends "the
            # user said: …" to a statement, and the user did not say it — a file
            # they handed over did. Attributing a document's sentence to the
            # person is the same class of error as the assistant's "I have
            # integrated these details", with a longer shelf life.
            cand["source_sentence"] = (
                self._sentence_for(cand["quote"], src_row, rows, turns)
                if source == "turn" else None
            )
            # A DIRECTIVE TURN IS KEPT. "Please remember this. I just finished
            # my PhD in marine biology." stored nothing: the claim guard read
            # the fact's OWN sentence, which is not the directive sentence, and
            # S3 refused it. `_directive_turn` tells it the turn asked to be
            # remembered, and S1-S3 and U5-U8 do not run; on every turn a
            # durable fact about the user outranks them.
            refusal = ex.claim_refusal(cand.get("source_sentence"), cand.get("quote"),
                                       directive=bool(cand.get("_directive_turn")))
            if refusal and refusal[0] == "question":
                self.counters["question_drops"] += 1
                self.counters["discarded"] += 1
                result["discarded"] += 1
                log.info("question guard: dropped a fact for %s drawn from a "
                         "question (%s) - %s", user_id, refusal[1],
                         shown(cand.get("statement") or cand.get("object"), cand))
                continue
            if refusal and refusal[0] in ("task_reference", "durability", "about_user"):
                key = {"task_reference": "task_reference_drops",
                       "durability": "durability_drops",
                       "about_user": "not_about_user_drops"}[refusal[0]]
                self.counters[key] += 1
                self.counters["discarded"] += 1
                result["discarded"] += 1
                log.info("refusal guard: dropped a fact for %s - %s (%s) - %s", user_id,
                         refusal[0], refusal[1],
                         shown(cand.get("statement") or cand.get("object"), cand))
                continue
            if refusal and refusal[0] == "instruction":
                rule = ex.task_rule(cand.get("source_sentence"))
                self.counters["instruction_drops"] += 1
                if rule:
                    self.counters["task_drops"] += 1
                self.counters["discarded"] += 1
                result["discarded"] += 1
                log.info("instruction guard: dropped a fact for %s drawn from %s - "
                         "%s", user_id,
                         (f"a task set for the assistant ({rule})" if rule
                          else "an answer-format instruction"),
                         shown(cand.get("statement") or cand.get("object"), cand))
                continue
            if ex.role_as_name(cand):
                self.counters["role_name_drops"] += 1
                self.counters["discarded"] += 1
                result["discarded"] += 1
                log.info("role guard: dropped a fact for %s that names somebody "
                         "with a role phrase - %s", user_id,
                         shown(cand.get("statement") or cand.get("object"), cand))
                continue
            if cand.get("_pass") == "directive":
                directive_kept += 1
            kept.append(cand)

        # A SYNTHESISED CANDIDATE IS NOT EXEMPT FROM THE QUOTE GUARD. It is
        # built from the user's own words, so it passes by construction - and it
        # is checked anyway, here, because "by construction" is what every
        # ungrounded fact in this store would have said about itself.
        if kept:
            directive_text = " ".join(
                (t.get("user") or "") for r, t in zip(rows, turns)
                if directive_rows.get(int(r["id"])))
            for cand in kept:
                cand.pop("_repairs", None)
            # each turn's whole user message, so an employer stated in it is never re-keyed
            turn_texts = {int(r["id"]): (t.get("user") or "") for r, t in zip(rows, turns)}
            added = ex.repair_candidates(kept, directive_text, turn_texts)
            for cand in kept:
                notes = cand.get("_repairs") or []
                if "qualifier" in notes:
                    self.counters["repairs_qualifier"] += 1
                    cand["subject"] = ex.canonical_subject(cand["subject"],
                                                           user_id)
                    cand["predicate"] = ex.norm_predicate(cand["predicate"])
                    log.info("repair(qualifier) for %s: the statement kept none "
                             "of the user's own words for this value; it now "
                             "reads %s", user_id, shown(cand["statement"], cand))
                if "possession" in notes:
                    # "my dog Pretzel" - the name of the user's dog,
                    # not an errand; the key moved with it (`user's dog | name`)
                    self.counters["repairs_possession"] += 1
                    if cand.pop("_possession_rekeyed", False):
                        self.counters["repairs_possession_rekeyed"] += 1
                    cand["subject"] = ex.canonical_subject(cand["subject"], user_id)
                    cand["predicate"] = ex.norm_predicate(cand["predicate"])
                    log.info("repair(possession) for %s: a name the user gave with its noun is "
                             "that name; it now reads %s", user_id, shown(cand["statement"], cand))
                if "project" in notes:
                    # "the service I look after is called X" - what they work on, not
                    # their employer; the key moved with it (`user | works_on`)
                    self.counters["repairs_project"] += 1
                    cand["subject"] = ex.canonical_subject(cand["subject"], user_id)
                    cand["predicate"] = ex.norm_predicate(cand["predicate"])
                    log.info("repair(project) for %s: an employer slot named the thing the user looks "
                             "after; it now reads %s", user_id, shown(cand["statement"], cand))
                if "workspace" in notes:
                    self.counters["repairs_workspace"] += 1
                    cand["subject"] = ex.canonical_subject(cand["subject"], user_id)
                    cand["predicate"] = ex.norm_predicate(cand["predicate"])
                    log.info("repair(workspace) for %s: an employer slot named the user's desk or screen; it "
                             "now reads %s", user_id, shown(cand["statement"], cand))
                if "tie" in notes:
                    self.counters["repairs_tie"] += 1
                if "scope" in notes:
                    # a scoped definition's subject was the SCOPE
                    # ("acme | defines | ...") and is now the TERM
                    self.counters["repairs_scope"] += 1
                    cand["subject"] = ex.canonical_subject(cand["subject"], user_id)
                    log.info("repair(scope) for %s: a definition's subject was its "
                             "scope; it is now the term %s", user_id,
                             shown(cand["subject"], cand))
                if "alias" in notes:
                    self.counters["repairs_alias"] += 1
                    cand["subject"] = ex.canonical_subject(cand["subject"],
                                                           user_id)
                    cand["predicate"] = ex.norm_predicate(cand["predicate"])
                    log.info("repair(alias) for %s: a codename/alias the user "
                             "gave was in the name slot; it now reads %s",
                             user_id, shown(cand["statement"], cand))
            for cand in added:
                if ex.source_of(cand["quote"], turns_user_text, []) != "turn":
                    self.counters["repairs_refused"] += 1
                    log.warning("repair(missing value) for %s refused by the "
                                "quote guard: %s", user_id, shown(cand["quote"], cand))
                    continue
                cand["subject"] = ex.canonical_subject(cand["subject"], user_id)
                cand["predicate"] = ex.norm_predicate(cand["predicate"])
                if not cand["predicate"] or not cand["object"]:
                    self.counters["repairs_refused"] += 1
                    continue
                self.counters["repairs_missing_value"] += 1
                result["candidates"] += 1
                # AND THE CASCADE HAS TO SEE IT. `_store_utterances` collects a
                # sentence's `fact_ids` per QUOTE, out of `grounded_quotes`; a
                # repaired fact whose quote is not in that set would be stored
                # with the sentence pointing at its sibling only, and deleting
                # it would leave the sentence open with nothing left to explain
                # (`test_50::test_verbatim_utterance_stored` is the alarm). Both
                # quotes are spans of the SAME sentence, so the entry merges.
                grounded_quotes.append(cand["quote"])
                log.info("repair(missing value) for %s: the user asked for %s to "
                         "be remembered and nothing had stored it", user_id,
                         shown(cand["statement"], cand))
                kept.append(cand)
            # F6 AGAIN, AFTER THE REPAIRS: a repaired or
            # synthesised candidate is rebuilt out of the user's own sentence, and a
            # never-list number in that sentence must not come back in through it.
            survivors = []
            for cand in kept:
                f6 = self._f6_refusal(cand, bool(cand.get("_directive_turn", True)))
                # ONE STATEMENT, ONE REFUSAL (the never TOPICS): "I'm abroad on an
                # expired work permit" is an immigration status, and the 4B splits it
                # into "lives abroad" + "expired work permit"; the half whose span
                # runs straight into the refused one's is part of the same statement.
                # A span that only CONTAINS it ("I work at Northline and ..." quoted
                # whole) or is joined by "and"/a comma is its own fact.
                if not f6 and f6_topics:
                    f6 = self._f6_joined(cand, f6_topics, rows, turns)
                if f6:
                    self._f6_drop(user_id, f6, result)
                    if cand.get("_source") in (None, "turn"):
                        f6_blocked.append(cand.get("quote") or "")
                    continue
                survivors.append(cand)
            kept = survivors
        # ONE BIRTHDAY: the predicate keys its FAMILY's slot, after the repairs
        # (which may re-key it) and before the dedup reads the slot. `extract.PREDICATE_FAMILIES`.
        for cand in kept:
            cand["predicate"] = ex.family_predicate(cand["predicate"])
        # The never-list numbers `observe` masked in a turn that asked to be
        # remembered are "not saved" too: said even when the model proposed
        # nothing for them.
        for r, t in zip(rows, turns):
            if directive_rows.get(int(r["id"])):
                for category in (t.get("never_saved") or []):
                    if category not in result["not_saved"]:
                        result["not_saved"].append(category)

        # THE CARRIED DECISION, AS ONE FACT IN THE USER'S WORDS - and a candidate drawn from
        # (most of) the same span is that decision again and is not added beside it. FAITHFUL.v1 then reads
        # each remaining candidate about something other than the user whose statement says more than its span.
        kept = self._with_carried(user_id, chat_id, rows, turns, directive_rows, kept, labels, result,
                                  grounded_quotes)
        kept = await self._faithful(user_id, chat_id, kept, result)

        # ---- dedup, conflict, escalation -------------------------------------
        # (quote, fact id) for every fact this batch commits, so the verbatim
        # sentence stored below can point at the facts it produced.
        committed_pairs: list[tuple] = []
        to_adjudicate = []
        family_seen: set = set()
        open_spans = None
        for cand in kept:
            if cand.get("_carried"):
                committed = await self._commit_carried(cand, user_id, result)
                if committed:
                    committed_pairs.append((cand.get("quote"), committed["id"]))
                continue
            if ex.switch("predicate_family"):
                key = (ex.norm_text(cand.get("object")), ex.norm_text(cand.get("quote")))
                if key[0] and key[1]:
                    if open_spans is None:
                        open_spans = await self._open_object_spans(user_id)
                    if key in family_seen or key in open_spans:
                        self.counters["predicate_family_dedups"] += 1
                        self.counters["duplicates"] += 1
                        result["duplicates"] += 1
                        continue
                    family_seen.add(key)
            existing = await self._colliding_facts(user_id, cand)
            same = [
                e for e in existing
                if ex.norm_text(e.get("object")) == ex.norm_text(cand["object"])
            ]
            if same:
                self.counters["duplicates"] += 1
                result["duplicates"] += 1
                continue
            if await self._was_retracted(user_id, cand):
                self.counters["retraction_guard_skips"] += 1
                result["discarded"] += 1
                continue
            if existing:
                self.counters["conflicts"] += 1
                result["conflicts"] += 1
                to_adjudicate.append(
                    {"candidate": cand, "existing": existing,
                     "reason": "conflicts with a stored fact"}
                )
            elif cand["confidence"] < float(self.opt("adjudicate_below")):
                to_adjudicate.append(
                    {"candidate": cand, "existing": [],
                     "reason": f"the proposer is only {cand['confidence']:.2f} sure"}
                )
            else:
                committed = await self._commit(cand, user_id, adjudicated_by=None)
                result["committed"].append(committed["id"])
                result["committed_detail"].append(self._detail(cand, committed))
                committed_pairs.append((cand.get("quote"), committed["id"]))

        if to_adjudicate:
            adj_ids = []
            for item in to_adjudicate:
                adj_ids.append(
                    self.queue.add_adjudication(
                        user_id, chat_id, item, item["candidate"].get("source_turn_id")
                    )
                )
            self.counters["awaiting_total"] += len(adj_ids)
            result["awaiting"] = len(adj_ids)
            # The queue rows go to `awaiting_adjudication`, not `done`: the batch is
            # not finished until every escalated item has a verdict.
            self.queue.finish(row_ids, STATE_AWAITING)
            settled = await self.retry_adjudications(chat_id=chat_id)
            result["adjudicated"] = settled.get("adjudicated", 0)
            result["rejected"] = int(settled.get("rejected") or 0)
            result["committed"].extend(settled.get("committed", []))
            result["committed_detail"].extend(settled.get("committed_detail", []))
            committed_pairs.extend(settled.get("committed_pairs", []))
            result["awaiting"] = len(
                self.queue.awaiting_adjudications(chat_id=chat_id)
            )
        else:
            self.queue.finish(row_ids, STATE_DONE)

        # the quotes of sensitive facts stored on an explicit ask - their
        # sentence may be stored, and its log line names no text
        f6_withheld_quotes = [c.get("quote") for c in kept
                              if str(c.get("category") or "none") in ex.F6_SENSITIVE]
        await self._store_utterances(user_id, chat_id, rows, turns, committed_pairs,
                                     result, grounded_quotes, labels=labels,
                                     blocked=f6_blocked, withheld=f6_withheld_quotes,
                                     storable_refused=storable_refused)
        self._report(chat_id, user_id, result)
        # THE EPISODE (the episodes design), AFTER the
        # facts and OFF this batch's path: a flush the filter holds a turn open
        # for (the first turn of a new chat, a store directive) must not wait on
        # a second model call, so it is scheduled and the batch returns.
        result["episode"] = self._schedule_episode(user_id, chat_id)
        return result

    # ------------------------------------------------------------- episodes

    def _schedule_episode(self, user_id: str, chat_id: str) -> str | None:
        if not self.opt("episodes_enabled") or self.queue is None:
            return None
        if is_panel_chat(chat_id):
            # a panel Add or Edit is not a
            # conversation, and gets no episode
            return None
        task = asyncio.create_task(self._write_episode(user_id, chat_id),
                                   name=f"feiwa-episode-{chat_id[:12]}")
        self._track(task, user_id, chat_id)
        return "scheduled"

    def _track(self, task, user_id: str, chat_id: str | None) -> None:
        self._episode_tasks.add(task)
        task.add_done_callback(self._episode_tasks.discard)

    def _episode_lock_for(self, user_id: str) -> asyncio.Lock:
        """This user's episode lock. Created on first use; the event loop
        is single-threaded, so the get-or-create cannot race."""
        lock = self._episode_locks.get(user_id)
        if lock is None:
            lock = self._episode_locks[user_id] = asyncio.Lock()
        return lock


    # the and-cut's `supersede_fact` - a forget's replacement
    # stored through `write_fact_core` from the retract path - is REMOVED. A
    # forget never stores a value; the new value is stored when the user states
    # it on a turn of its own, through the ordinary extraction and the
    # supersession cascade.

    async def drain_episodes(self, timeout: float = 120.0) -> int:
        """Wait for every scheduled episode write (tests, the replay, a flush
        that asks for it). Returns how many were waited on."""
        pending = list(self._episode_tasks)
        if pending:
            await asyncio.wait(pending, timeout=timeout)
        return len(pending)

    async def _write_episode(self, user_id: str, chat_id: str,
                             source: str = "boundary") -> dict:
        """One episode of the WHOLE chat, from the queue's copy of it. Never
        raises: an episode that could not be written costs the user nothing
        but the episode, and never a fact. Under THIS user's lock."""
        async with self._episode_lock_for(user_id):
            out: dict = {"chat_id": chat_id, "user_id": user_id}
            if is_panel_chat(chat_id):
                out["skipped"] = "a panel add or edit is not a conversation"
                return out
            try:
                rows = self.queue.chat_history(user_id, chat_id,
                                               int(self.cfg.episode_max_turns))
                # a withdrawal turn is never written into a summary: it carries
                # the very thing the user asked the platform to drop
                every = [(r, json.loads(r["turn_json"])) for r in rows]
                base = [(r, t) for r, t in every if not self.retract_of(t)]
                # ...nor a turn said before "forget everything about me,
                # confirmed" (the clear-all, marked with `*`)
                pairs = self._without_withdrawn_turns(user_id, base)
                # THE CLEAR-ALL IS READ AGAIN AFTER THE MODEL CALL (the and-cut's
                # case, narrowed to the clear-all): a "forget everything ... confirmed"
                # that arrives while the model is writing the summary is not
                # undone by the write that was already under way.
                answer = None
                for _attempt in range(3):
                    turns = [t for _, t in pairs]
                    user_chars = sum(len(ex.norm_text(t.get("user") or ""))
                                     for t in turns)
                    if not turns or user_chars < int(self.cfg.episode_min_chars):
                        self.counters["episode_skipped"] += 1
                        out["skipped"] = "too little said"
                        return out
                    answer = await self.gateway.chat(
                        ep_mod.build_episode_messages(
                            turns, int(self.cfg.episode_max_chars),
                            int(self.cfg.episode_assistant_chars)),
                        max_tokens=int(self.cfg.episode_max_tokens),
                        user=user_id, node="episode", budget=QueryBudget(2),
                        model=self.opt("extraction_model"),
                        timeout=float(self.cfg.extraction_timeout_s),
                        path="memory-write",
                        extra={"response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "episode",
                                            "schema": ep_mod.EPISODE_JSON_SCHEMA}}},
                    )
                    again = self._without_withdrawn_turns(user_id, base, count=False)
                    if [int(r["id"]) for r, _ in again] == [int(r["id"]) for r, _ in pairs]:
                        break
                    self.counters["episode_rewrites_at_write"] += 1
                    log.info("episode for chat %s (%s): everything was forgotten while it "
                             "was being written - %d turn(s) left, summarised again",
                             chat_id, user_id, len(again))
                    pairs = again
                    answer = None
                if answer is None:
                    out["error"] = "the chat kept changing under its episode"
                    return out
                episode = ep_mod.parse_episode(answer.get("content") or "")
                if not episode:
                    self.counters["episode_errors"] += 1
                    out["error"] = "the model's answer was not an episode"
                    log.warning("episode for chat %s (%s): unparseable answer (%d "
                                "chars)", chat_id, user_id,
                                len(str(answer.get("content") or "")))
                    return out
                stamps = [self._ts(t, r) for r, t in pairs]
                written = await ep_mod.write_episode(
                    self.cfg, self.store, self.encoders, self.counters,
                    user_id=user_id, chat_id=chat_id, episode=episode,
                    turns=len(turns), started=min(stamps) if stamps else None,
                    ended=max(stamps) if stamps else None, model=answer.get("model"),
                    labels=self._active_labels(user_id), source=source)
                out.update(written)
                # the episode's ID, not its title: the title is the model's
                # summary of the user's own words (the never-list logs)
                log.info("episode for chat %s (%s): %s - %d turn(s), %d superseded",
                         chat_id, user_id, written.get("id"), len(turns),
                         written.get("superseded") or 0)
            except Exception as exc:  # an episode is an addition, never a gate
                self.counters["episode_errors"] += 1
                out["error"] = f"{type(exc).__name__}: {exc}"
                log.warning("episode for chat %s (%s) failed: %s", chat_id, user_id,
                            out["error"])
            return out

    def _without_withdrawn_turns(self, user_id: str, pairs: list,
                                 count: bool = True) -> list:
        getter = getattr(self.queue, "episode_withdrawals_for", None)
        if getter is None:
            return pairs
        try:
            withdrawn = getter(user_id)
        except Exception as exc:  # noqa: BLE001 - an episode is never a gate
            log.warning("episode for %s: could not read the withdrawals: %s", user_id, exc)
            return pairs
        everything = max((int(w.get("at_row") or 0) for w in withdrawn or []
                          if w.get("term") == ep_mod.EPISODE_ALL), default=0)
        if not everything:
            return pairs
        kept = [(row, turn) for row, turn in pairs if int(row["id"]) > everything]
        if count and len(kept) != len(pairs):
            self.counters["episode_withdrawn_turns"] = (
                self.counters.get("episode_withdrawn_turns", 0) + len(pairs) - len(kept))
        return kept

    async def backfill_episodes(self, user_id: str, exclude_chat_id: str | None = None,
                                cap: int | None = None) -> dict:
        """The ONE-SHOT per-user backfill: episodes for this user's most
        recent finished chats that have none, capped at
        `episode_backfill_max_chats` model calls, claimed once per user in the
        queue database so a restart never runs it twice."""
        cap = int(cap if cap is not None else self.cfg.episode_backfill_max_chats)
        if (not self.enabled or self.queue is None or not self.opt("episodes_enabled")
                or cap <= 0):
            return {"started": False, "why": "episodes or the write path are off"}
        if not self.queue.start_episode_backfill(user_id):
            return {"started": False, "why": "already run for this user",
                    "state": self.queue.episode_backfill_state(user_id)}
        self.counters["episode_backfills"] += 1
        chats = [c for c in self.queue.user_chats(user_id, cap + 1)
                 if c["chat_id"] != exclude_chat_id
                 and not is_panel_chat(c["chat_id"])][:cap]
        written, error = 0, None
        try:
            for c in chats:
                # ANY episode, closed ones too: a chat whose episode a
                # FORGET closed has been written, and is never written again
                have = await self.store.scroll(
                    self.cfg.collection_episodes,
                    store_mod.episodes_filter(user_id, chat_id=c["chat_id"], current=False),
                    limit=1)
                if have:
                    continue
                res = await self._write_episode(user_id, c["chat_id"], source="backfill")
                if res.get("id"):
                    written += 1
                    self.counters["episode_backfill_written"] += 1
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            error = f"{type(exc).__name__}: {exc}"
        self.queue.finish_episode_backfill(user_id, len(chats), written, error)
        log.info("episode backfill for %s: %d chat(s) looked at, %d written%s", user_id,
                 len(chats), written, f" ({error})" if error else "")
        return {"started": True, "chats": len(chats), "written": written, "error": error}

    def _retry_rows(self, row_ids: list, msg: str, chat_id: str) -> dict:
        """Put a failed batch back, and say honestly what became of it.

        The classification is `is_transport_failure`: the gateway being
        down is not the turn's fault and must not spend one of its five attempts.
        Returns the keys the caller merges into its result and the directive memo
        carries onto the status line."""
        transport = is_transport_failure(msg)
        out = self.queue.retry(row_ids, msg, transport=transport)
        if transport:
            self.counters["transport_retries"] += len(out["pending"])
        if out["dropped"]:
            if transport:
                self.counters["transport_drops"] += len(out["dropped"])
            log.warning(
                "DROPPED %d turn(s) of chat %s after giving up: %s. Extracted "
                "memory exists nowhere else - these exchanges are not recoverable "
                "from any upstream.", len(out["dropped"]), chat_id, msg[:200])
        elif transport:
            log.warning(
                "chat %s: %d turn(s) sleep until %s after a transport failure "
                "(%s); attempts NOT spent", chat_id, len(out["pending"]),
                out["sleeping_until"], msg[:120])
        return {
            "retry": "dropped" if out["dropped"] else (
                "sleeping" if transport else "queued"),
            "retry_transport": transport,
            "next_try_at": out["sleeping_until"],
            "dropped_rows": out["dropped"],
        }

    # -------------------------------------------------------- saying what happened

    @staticmethod
    def _detail(cand: dict, written: dict) -> dict:
        """One committed fact, in the form the status line and the acknowledgement
        sentence are built from: what it says and where it came from."""
        return {
            "id": written["id"],
            "statement": written.get("statement"),
            "subject": written.get("subject"),
            "predicate": written.get("predicate"),
            "object": written.get("object"),
            "source": cand.get("_source") or "turn",
            "pass": cand.get("_pass") or "conversation",
        }

    def _report(self, chat_id: str, user_id: str, result: dict) -> None:
        """ONE LINE PER BATCH, ALWAYS — including the batch that stored nothing.

        """
        docs = result.get("documents") or []
        detail = result.get("committed_detail") or []
        from_docs = [d for d in detail if str(d.get("source", "")).startswith("document:")]
        line = (
            "extraction chat=%s user=%s turns=%d candidates=%d committed=%d "
            "duplicates=%d awaiting=%d dropped=%d directive=%s documents=%s "
            "from_documents=%d copies=%d rejected=%d"
        )
        args = (chat_id, user_id, result.get("turns"), result.get("candidates"),
                len(result.get("committed") or []), result.get("duplicates"),
                result.get("awaiting"), result.get("discarded"),
                result.get("directive") or "-", ",".join(docs) or "-",
                len(from_docs), int(result.get("directive_copies") or 0),
                int(result.get("rejected") or 0))
        if result.get("directive"):
            self.counters["directive_facts"] += len(
                [d for d in detail if d.get("pass") == "directive"])
            self.counters["document_facts"] += len(from_docs)
            self._remember_directive(chat_id, {
                "chat_id": chat_id,
                "user_id": user_id,
                "reason": result["directive"],
                "state": "stored" if detail else "empty",
                "facts": len(detail),
                "from_documents": len(from_docs),
                "secrets_redacted": int(result.get("secrets_redacted") or 0),
                # the never-list categories this turn
                # asked for and the platform refused - `government_id`,
                # `financial_account`, `criminal_history`, `immigration_status` -
                # so the status line and the actions block can SAY it (the value
                # is never in this record)
                "not_saved": sorted(result.get("not_saved") or []),
                "documents": docs,
                "statements": [d.get("statement") for d in detail][:12],
                "awaiting": result.get("awaiting") or 0,
                "at": now_iso(),
            })
            if not detail:
                self.counters["directive_empty"] += 1
                log.warning(
                    line + " — THE USER ASKED TO BE REMEMBERED AND NOTHING WAS "
                    "STORED", *args
                )
                return
        log.info(line, *args)

    # ----------------------------------------------------- verbatim utterances

    async def _store_utterances(self, user_id: str, chat_id: str, rows: list[dict],
                                turns: list[dict], committed_pairs: list,
                                result: dict, grounded_quotes: list | None = None,
                                labels: list | None = None,
                                blocked: list | None = None,
                                withheld: list | None = None,
                                storable_refused=None):
        """

        WHICH SENTENCES, and why exactly these two sets:

        * **The sentences a candidate was drawn from.** The span is already
          proven to be the user's text by the quote guard, so the sentence it
          sits in is a sentence the user wrote. Every fact committed from that
          sentence is listed in the point's `fact_ids`, which is what the
          deletion cascade keys on.
        * **First-person declaratives the extractor produced nothing from**
          (`extract.is_first_person_declarative`, five patterns). This is the
          failure mode the pattern path exists for: the extraction is silently
          empty or wrong and the natural question then has nothing to match.
          A quote of the sentence always contains the user's own words.

        Questions, greetings and everything the ASSISTANT said are excluded —
        turn text here is `turn["user"]` only, and the pattern test refuses a
        sentence carrying a question mark.

        One point per (chat_id, turn, sentence); `facts.write_utterance_core`
        owns that dedup and the fact-id union. Never raises: a quote that could
        not be stored must not fail a batch whose facts are already committed."""
        by_quote: dict = {}
        for quote, fact_id in committed_pairs or []:
            by_quote.setdefault(quote, []).append(fact_id)

        refused_n = set(storable_refused or ())

        def _storable_refused(unit: str, sentence: str, row_id: str) -> bool:
            # a remember turn's sentence STORABLE.v1 refused is not stored verbatim
            if not refused_n or not directive_by_row.get(row_id, False):
                return False
            if ex.norm_text(sentence) in refused_n or ex.norm_text(unit) in refused_n:
                self.counters["storable_refusals"] += 1
                result["storable_refusals"] = int(result.get("storable_refusals") or 0) + 1
                return True
            return False

        sentences_by_row, ts_by_row, directive_by_row = {}, {}, {}
        text_by_row: dict = {}   # the turn's own text, for the reported-speech guard
        for row, turn in zip(rows, turns):
            row_id = str(row["id"])
            sentences_by_row[row_id] = ex.split_sentences(turn.get("user") or "")
            text_by_row[row_id] = turn.get("user") or ""
            ts_by_row[row_id] = self._ts(turn, row)
            directive_by_row[row_id] = bool(self.directive_of(turn))

        planned: dict = {}   # (row_id, normalised sentence) -> [row, sentence, ts, ids]

        blocked_n = [n for n in (ex.norm_text(q) for q in (blocked or [])) if n]
        withheld_n = [n for n in (ex.norm_text(q) for q in (withheld or [])) if n]

        def _f6_skip(unit: str, row_id: str, pattern_path: bool) -> str | None:
            n = ex.norm_text(unit)
            if any(b in n for b in blocked_n):
                return "a refused candidate"
            if redact_mod.never_shape(unit):
                return "a never-list number"
            if (pattern_path and not directive_by_row.get(row_id, False)
                    and ex.health_frame_refuses(unit)):
                return "a first-person condition frame"
            return None

        def _f6_skipped(why: str) -> None:
            self.counters["sensitive_utterance_skips"] += 1
            result["sensitive_utterance_skips"] = int(
                result.get("sensitive_utterance_skips") or 0) + 1
            log.info("F6: did not store a verbatim sentence for %s - it carries %s",
                     user_id, why)

        for quote in dict.fromkeys(grounded_quotes or []):
            located, ts = self._locate(quote, rows, turns)
            row_id = str(located)
            sentence = ex.sentence_for_quote_w9(quote, sentences_by_row.get(row_id, []))
            unit = (ex.storable_unit_for_quote(quote, sentence,
                                               directive=directive_by_row.get(row_id, False))
                    if sentence else None)
            if not unit:
                continue
            if _storable_refused(unit, sentence, row_id):
                continue
            if self._reported_unit_skip(unit, row_id, text_by_row, directive_by_row, user_id, result):
                continue
            if self._refuse_markup(user_id, unit, result):
                continue
            why = _f6_skip(unit, row_id, pattern_path=False)
            if why:
                _f6_skipped(why)
                continue
            key = (row_id, ex.norm_text(unit))
            entry = planned.setdefault(key, [row_id, unit, ts, []])
            for fact_id in by_quote.get(quote, []):
                if fact_id not in entry[3]:
                    entry[3].append(fact_id)

        # 2. first-person declaratives nothing was drawn from - per storable
        #    unit (`extract.first_person_declaratives`)
        for row_id, sentences in sentences_by_row.items():
            for sentence in sentences:
                for unit in ex.first_person_declaratives(
                        sentence, directive=directive_by_row.get(row_id, False)):
                    key = (row_id, ex.norm_text(unit))
                    if key in planned:
                        continue
                    if _storable_refused(unit, sentence, row_id):
                        continue
                    if self._reported_unit_skip(unit, row_id, text_by_row, directive_by_row, user_id,
                                                result):
                        continue
                    if self._refuse_markup(user_id, unit, result):
                        continue
                    why = _f6_skip(unit, row_id, pattern_path=True)
                    if why:
                        _f6_skipped(why)
                        continue
                    planned[key] = [row_id, unit, ts_by_row[row_id], []]

        active = self._active_labels(user_id) if labels is None else list(labels)
        if active:
            for key in list(planned):
                if retract_mod.text_carries_label(planned[key][1], active):
                    planned.pop(key)
                    self.counters["retracted_label_utterances"] += 1
                    result["retracted_label_utterances"] = result.get(
                        "retracted_label_utterances", 0) + 1
                    log.info("retraction guard: did not store a verbatim sentence "
                             "for %s - it carries a withdrawn label", user_id)

        for row_id, sentence, ts, fact_ids in planned.values():
            try:
                out = await write_utterance_core(
                    self.cfg, self.store, self.encoders, self.counters,
                    user_id=user_id,
                    chat_id=chat_id,
                    source_turn_id=row_id,
                    statement=sentence,
                    fact_ids=fact_ids,
                    valid_from=ts,
                )
            except Exception as exc:  # a quote is an addition, never a gate
                log.warning("could not store a verbatim utterance for %s: %s: %s",
                            user_id, type(exc).__name__, exc)
                continue
            if out.get("deduped"):
                result["utterances_deduped"] += 1
            elif out.get("id"):
                result["utterances"].append(out["id"])
                n = ex.norm_text(sentence)
                log.info("stored a verbatim utterance for %s (%d fact(s)): %s %s",
                         user_id, len(fact_ids), out["id"],
                         shown(out["statement"],
                               withheld=any(w in n for w in withheld_n)))
        return result

    # ------------------------------------------------------------ the reported-speech guard

    def _reported_refusal(self, cand: dict, rows: list[dict], turns: list[dict], directive_rows: dict,
                          user_id: str, result: dict) -> bool:
        """The reported-speech guard (`memory/reported.py`): is this candidate the ASSISTANT's statement the user
        held up for checking, or (on such a turn) a remark that only makes sense against it? Only on a turn that did
        not ask to be remembered, and only the candidate's own QUOTE is read - "You said my sister is Anna, but her
        name is Hannah" keeps `her name is Hannah`. True = dropped (counted, logged without the user's words)."""
        if not self._switch("reported_speech_guard"):
            return False
        quote = str(cand.get("quote") or "")
        row, _ = self._locate(quote, rows, turns)
        if directive_rows.get(int(row)):
            return False
        text = next((t.get("user") or "" for r, t in zip(rows, turns) if int(r["id"]) == int(row)), "")
        why = reported_mod.refusal(quote, None, text)
        if not why:
            return False
        self.counters["reported_speech_drops"] += 1
        self.counters["discarded"] += 1
        result["reported_speech_drops"] = int(result.get("reported_speech_drops") or 0) + 1
        result["discarded"] += 1
        log.info("reported-speech guard (%s): dropped a candidate for %s - %s", why, user_id,
                 shown(cand.get("statement") or cand.get("object"), cand))
        return True

    def _reported_unit_skip(self, unit: str, row_id: str, text_by_row: dict, directive_by_row: dict,
                            user_id: str, result: dict) -> bool:
        """The reported-speech guard: the verbatim twin of `_reported_refusal`, for a UNIT either path would
        store - one turn's "I'm going to put that in the memo's unknowns as a blocker" (the pattern path, no
        model) and "But the zip you cited has ... which reads to me like 14 January 2026." True = not stored."""
        if not self._switch("reported_speech_guard") or directive_by_row.get(row_id, False):
            return False
        why = reported_mod.refusal(unit, unit, text_by_row.get(row_id) or "")
        if not why:
            return False
        self.counters["reported_speech_utterance_skips"] += 1
        result["reported_speech_utterance_skips"] = int(result.get("reported_speech_utterance_skips") or 0) + 1
        log.info("reported-speech guard (%s): did not store a verbatim sentence for %s", why, user_id)
        return True

    # ------------------------------------------------------------ the extraction calls

    async def _w16_call(self, messages: list, user_id: str, node: str, max_tokens: int,
                        name: str, schema: dict) -> str:
        """One local decision: the extraction model (Box 2's 4B), temperature 0, thinking off, a strict JSON
        schema - the extraction call's own client and path, so the gateway attributes it to `memory-write`."""
        answer = await self.gateway.chat(
            messages, max_tokens=int(max_tokens), user=user_id, node=node, budget=QueryBudget(2),
            model=self.opt("extraction_model"), timeout=float(self.cfg.extraction_timeout_s), path="memory-write",
            extra={"response_format": {"type": "json_schema",
                                       "json_schema": {"name": name, "strict": True, "schema": schema}}})
        return str((answer or {}).get("content") or "")

    async def _confirm_engine_directives(self, user_id: str, chat_id: str, turns: list, result: dict) -> int:
        """DIRECTIVE.v1 on every turn of this batch that THIS engine's rule table read as a
        `DIRECTIVE_V1_FAMILY` directive (`directive_by: engine_rules`, an unstamped client). A "no" makes it an
        ordinary turn (`directive: False`); a "yes" on a decision carries its own words. A turn the filter stamped is
        the filter's decision and is never asked again. Never raises: a failed call leaves the rule's reading.
        The log line carries ids, the rule and the outcome - never the text."""
        if not self._switch("directive_model"):
            return 0
        declined = 0
        for turn in turns:
            if turn.get("directive") is not True or turn.get("directive_by") != "engine_rules":
                continue
            rule = str(turn.get("directive_reason") or "")
            if rule not in ex.DIRECTIVE_V1_FAMILY:
                continue
            self.counters["directive_model_checks"] += 1
            decision, why = None, ""
            try:
                decision = ex.parse_directive_v1(await self._w16_call(
                    ex.directive_v1_messages(turn.get("user") or ""), user_id, "directive-v1",
                    240, "directive", ex.DIRECTIVE_V1_SCHEMA))
                why = "" if decision is not None else "invalid"
            except Exception as exc:  # noqa: BLE001 - a decision never costs a batch
                why = type(exc).__name__
            if decision is None:
                self.counters["directive_model_errors"] += 1
                log.warning("chat %s: DIRECTIVE.v1 gave no decision on an unstamped %s turn (%s) - the rule's "
                            "reading stands", chat_id, rule, why)
                continue
            if not decision["store"]:
                turn["directive"] = False
                turn["directive_by"] = "engine_model"
                turn["directive_declined"] = rule
                turn.pop("directive_reason", None)
                declined += 1
                self.counters["directive_model_declined"] += 1
                log.info("chat %s: DIRECTIVE.v1 - the %s reading is not a request to remember; the turn is an "
                         "ordinary one", chat_id, rule)
                continue
            turn["directive_by"] = "engine_model"
            if decision["kind"] == "decision":
                located = ex.locate_carried(decision["carried"], turn.get("user") or "")
                if located:
                    turn["carried"] = located
        if declined:
            result["directive_model_declined"] = declined
        return declined

    async def _storable_refusals(self, user_id: str, chat_id: str, rows: list, turns: list,
                                 result: dict) -> set:
        """STORABLE.v1 over the sentences of this batch's remember turns (at most
        `W16_MAX_ITEMS`), ONE call; the normalised sentences it refuses. Read by the verbatim path only - the facts
        are the extraction guards' business. Off, no remember turn, or a failed call: nothing refused."""
        if not self._switch("storable_check"):
            return set()
        sentences: list = []
        for turn in turns:
            if not self.directive_of(turn):
                continue
            for s in ex.split_sentences(turn.get("user") or ""):
                if s not in sentences:
                    sentences.append(s)
        sentences = sentences[:ex.W16_MAX_ITEMS]
        if not sentences:
            return set()
        self.counters["storable_checks"] += 1
        verdicts = None
        try:
            verdicts = ex.parse_verdicts(await self._w16_call(
                ex.storable_v1_messages(sentences), user_id, "storable-v1", 400, "storable",
                ex.STORABLE_V1_SCHEMA), "keep", len(sentences))
        except Exception as exc:  # noqa: BLE001 - a check never costs a batch
            log.warning("chat %s: STORABLE.v1 failed (%s) - the verbatim path still stores it",
                        chat_id, type(exc).__name__)
        if verdicts is None:
            self.counters["storable_errors"] += 1
            return set()
        refused = {ex.norm_text(s) for s, v in zip(sentences, verdicts) if v is False}
        log.info("chat %s: STORABLE.v1 read %d remember-turn sentence(s); %d not for the verbatim path",
                 chat_id, len(sentences), len(refused))
        return refused

    def _carried_protected(self, cand: dict, user_id: str) -> bool:
        subject = str(cand.get("subject") or "")
        return (cand.get("predicate") in recall_mod.PROFILE_PREDICATES
                or subject.startswith(f"user:{user_id}'s ") or subject.startswith("user's "))

    def _with_carried(self, user_id: str, chat_id: str, rows: list, turns: list, directive_rows: dict,
                      kept: list, labels, result: dict, grounded_quotes: list) -> list:
        """the kept candidates plus, for each remember turn that carries its decision
        (`turn.carried`, re-located in the turn's own text), ONE fact in the user's words - and without the
        candidates of that turn that are that decision again (`ex.carried_copy`; never an identity or possession
        fact). The withdrawn-label guard and F6 read the carried fact like any other. Off: `kept` unchanged."""
        if not self._switch("carried_fact"):
            return kept
        out = list(kept)
        for row, turn in zip(rows, turns):
            if not directive_rows.get(int(row["id"])) or not turn.get("carried"):
                continue
            carried = ex.locate_carried(turn.get("carried") or "", turn.get("user") or "")
            if not carried or (labels and retract_mod.text_carries_label(carried, labels)):
                self.counters["carried_refused"] += 1
                continue
            sentence = ex.sentence_for_quote_w9(carried, ex.split_sentences(turn.get("user") or ""))
            cand = ex.carried_candidate(carried, sentence, user_id)
            cand.update(source_turn_id=int(row["id"]), chat_id=chat_id, valid_from=self._ts(turn, row))
            f6 = self._f6_refusal(cand, True)
            if f6:
                self._f6_drop(user_id, f6, result)
                self.counters["carried_refused"] += 1
                continue
            before = len(out)
            out = [c for c in out
                   if c.get("_carried") or str(c.get("source_turn_id")) != str(row["id"])
                   or self._carried_protected(c, user_id) or not ex.carried_copy(c.get("quote"), carried)]
            dropped = before - len(out)
            if dropped:
                self.counters["carried_copies_dropped"] += dropped
                result["carried_copies_dropped"] = int(result.get("carried_copies_dropped") or 0) + dropped
            grounded_quotes.append(carried)
            out.append(cand)
            log.info("chat %s: the carried decision for %s goes in as one fact (%d chars); %d copy candidate(s) not "
                     "added", chat_id, user_id, len(carried), dropped)
        return out

    async def _commit_carried(self, cand: dict, user_id: str, result: dict) -> dict | None:
        """commit one carried decision - beside the user's earlier decisions, never
        adjudicated against them (`coexist`), a duplicate when the same words are already open, refused when the user
        withdrew it - and mark the point `statement_kind: decision` (its `kind` stays a plain fact's)."""
        try:
            points = await self.store.scroll(
                self.cfg.collection_memory,
                store_mod.open_facts_filter(user_id, cand["subject"], ex.DECISION_PREDICATE), limit=64)
        except Exception:  # noqa: BLE001 - a failed read is not a duplicate
            points = []
        if any(ex.norm_text((p.get("payload") or {}).get("object")) == ex.norm_text(cand["object"])
               and not (p.get("payload") or {}).get("retracted") for p in points or []):
            self.counters["duplicates"] += 1
            result["duplicates"] += 1
            return None
        if await self._was_retracted(user_id, cand):
            self.counters["retraction_guard_skips"] += 1
            result["discarded"] += 1
            return None
        committed = await self._commit(cand, user_id, adjudicated_by="carried", coexist=True)
        try:
            await self.store.set_payload(self.cfg.collection_memory, [committed["id"]],
                                         {"statement_kind": ex.DECISION_KIND})
        except Exception as exc:  # noqa: BLE001 - the fact is stored either way
            log.warning("could not mark %s as a decision: %s", committed["id"], type(exc).__name__)
        self.counters["carried_facts"] += 1
        result["carried_facts"] = int(result.get("carried_facts") or 0) + 1
        result["committed"].append(committed["id"])
        result["committed_detail"].append(self._detail(cand, committed))
        return committed

    async def _faithful(self, user_id: str, chat_id: str, kept: list, result: dict) -> list:
        """FAITHFUL.v1 on the kept candidates `ex.needs_faithful_check` selects (about
        something other than the user, a statement carrying a content word its span lacks), ONE call; a reading the
        span does not entail is stored as the span (`ex.faithful_rewrite`). Off or a failed call: unchanged."""
        if not self._switch("faithful_check"):
            return kept
        todo = [c for c in kept if ex.needs_faithful_check(c, user_id)][:ex.W16_MAX_ITEMS]
        if not todo:
            return kept
        self.counters["faithful_checks"] += 1
        verdicts = None
        try:
            verdicts = ex.parse_verdicts(await self._w16_call(
                ex.faithful_v1_messages([(c.get("quote"), c.get("statement")) for c in todo]), user_id,
                "faithful-v1", 400, "faithful", ex.FAITHFUL_V1_SCHEMA), "entailed", len(todo))
        except Exception as exc:  # noqa: BLE001 - a check never costs a batch
            log.warning("chat %s: FAITHFUL.v1 failed (%s) - the candidates are stored as is",
                        chat_id, type(exc).__name__)
        if verdicts is None:
            self.counters["faithful_errors"] += 1
            return kept
        n = 0
        for cand, verdict in zip(todo, verdicts):
            if verdict is False:
                ex.faithful_rewrite(cand)
                n += 1
        if n:
            self.counters["faithful_rewrites"] += n
            result["faithful_rewrites"] = int(result.get("faithful_rewrites") or 0) + n
        log.info("chat %s: FAITHFUL.v1 read %d candidate(s); %d stored as their span", chat_id, len(todo), n)
        return kept

    def _refuse_markup(self, user_id: str, sentence: str, result: dict) -> bool:
        """

        `observe` already unwraps the turn, so nothing should reach here - this is
        the belt, and it is worth having because the failure it stops is a
        colleague's CV stored as the user's own first-person sentences and recalled
        into every later chat of theirs."""
        if not ex.carries_source_markup(sentence):
            return False
        self.counters["markup_utterances"] += 1
        result["markup_utterances"] = result.get("markup_utterances", 0) + 1
        log.warning("refusing to store a verbatim sentence for %s: it carries "
                    "document markup, so it is not something this person typed",
                    user_id)
        return True

    def _locate(self, quote: str, rows: list[dict], turns: list[dict]) -> tuple[int, str]:
        """Which queued turn this quote came from — `source_turn_id` is the queue row
        id and `valid_from` is that turn's own timestamp, so a
        back-dated exchange extracted a day later still lands at the right instant."""
        q = ex.norm_text(quote)
        for row, turn in zip(rows, turns):
            if q and q in ex.norm_text(turn.get("user") or ""):
                return int(row["id"]), self._ts(turn, row)
        return int(rows[-1]["id"]), self._ts(turns[-1], rows[-1])

    @staticmethod
    def _sentence_for(quote: str, src_row: int, rows: list[dict],
                      turns: list[dict]) -> str | None:
        """The sentence of `src_row` the quote was taken from — the same turn
        `_locate` resolved, so a fact and its sentence can never disagree about
        which turn they came from."""
        for row, turn in zip(rows, turns):
            if int(row["id"]) == int(src_row):
                # a quote that runs across a sentence end is placed in
                # the sentence its first complete piece lies in, not the
                # question that followed it (`extract.sentence_for_quote_w9`)
                return ex.sentence_for_quote_w9(
                    quote, ex.split_sentences(turn.get("user") or "")
                )
        return None

    @staticmethod
    def _ts(turn: dict, row: dict) -> str:
        """When this turn happened — the client's own stamp, CLAMPED to now.

        """
        ts = (turn or {}).get("ts")
        if isinstance(ts, str) and ts.strip():
            stamp, now = ts.strip(), now_iso()
            if stamp_epoch(stamp) and stamp_epoch(stamp) > stamp_epoch(now):
                log.warning("a turn arrived stamped %s, which is in the future "
                            "(now %s); storing it as now so recall can see it",
                            stamp, now)
                return now
            return stamp
        return (row["enqueued_at"] or now_iso())[:19] + "Z"

    async def _colliding_facts(self, user_id: str, cand: dict) -> list[dict]:
        """Open facts that occupy the same slot as this candidate.

        Two ways in: the exact `(subject, predicate)` key — which is
        what supersession actually keys on — and a vector near-match at
        `MEMORY_DEDUP_COSINE` (0.92), which catches the case the key misses: the same
        fact proposed under a different predicate spelling the vocabulary hint did not
        reach. The near-match embeds the candidate's **statement form** because that
        is the form the store holds a vector for, so the comparison is like for
        like."""
        out, seen = [], set()
        # the slot is the predicate's FAMILY - an open `born_on` written before the family rule is the
        # slot a new `birthday` candidate lands in (same object: a duplicate; new object: supersession)
        for predicate in ex.family_members(cand["predicate"]):
            points = await self.store.scroll(
                self.cfg.collection_memory,
                store_mod.open_facts_filter(user_id, cand["subject"], predicate),
                limit=32,
            )
            for p in points:
                if p["id"] in seen:
                    continue
                payload = dict(p.get("payload") or {})
                if payload.get("retracted"):
                    continue
                payload["id"] = p["id"]
                payload["match"] = "subject+predicate"
                seen.add(p["id"])
                out.append(payload)

        statement = ex.statement_for(cand["subject"], cand["predicate"], cand["object"])
        try:
            (vector,) = await self.encoders.embed([statement], input_type="document")
            hits = await self.store.search(
                self.cfg.collection_memory, vector, 10,
                # `utterances=False` is load-bearing: a verbatim quote of the
                # very sentence this candidate came from embeds almost on top of
                # it, so including quotes here would make every fact "conflict"
                # with its own source sentence and send the batch to `primary`
                # for adjudication against a quote. A quote is not a claim and
                # cannot collide with one (store.py::UTTERANCE_KIND).
                store_mod.memory_filter(user_id, now_iso(), utterances=False),
            )
        except Exception as exc:
            log.warning("near-match search failed (%s); exact key only", exc)
            hits = []
        threshold = float(self.opt("dedup_cosine"))
        for hit in hits:
            if hit["id"] in seen or float(hit.get("score") or 0) < threshold:
                continue
            payload = dict(hit.get("payload") or {})
            if payload.get("retracted"):
                continue
            payload["id"] = hit["id"]
            payload["match"] = f"cosine {float(hit['score']):.4f}"
            out.append(payload)
        return out

    def _reasserted_after_withdrawal(self, user_id: str, cand: dict) -> bool:
        """Did the user ASK FOR THIS AGAIN, after they withdrew it?

        `_was_retracted` below is "a fact the user deleted is never re-created",
        and without a carve-out that is FOR EVER: the guard compares a candidate
        against every retracted point of that user's, with no notion of when, so a
        person who withdrew a codename in March and deliberately told the platform
        to remember it again in September was silently refused, told `memory:
        nothing to store from this turn`, and left with only the quote.

        The carve-out is narrow on purpose - a STORE DIRECTIVE only, i.e. the user
        saying in their own words "remember this", never the platform deciding on
        its own that an old exchange is worth another go - and it is decided by
        ROW ID: the withdrawal wrote down the queue's watermark, so a turn accepted
        afterwards has a higher id and one accepted before it does not. Integers,
        not two millisecond timestamps."""
        if not cand.get("_directive_turn"):
            return False
        row_id = int(cand.get("source_turn_id") or 0)
        if not row_id or self.queue is None:
            return False
        try:
            mark = self.queue.retraction_mark_for(user_id)
        except Exception as exc:  # noqa: BLE001 - never fail a batch on this
            log.warning("could not read the retraction mark for %s: %s: %s",
                        user_id, type(exc).__name__, exc)
            return False
        if not mark:
            return False
        return row_id > int(mark.get("at_row") or 0)

    async def _was_retracted(self, user_id: str, cand: dict) -> bool:
        """A fact the user deleted is never re-created from the same sentence.

        Without this, a retraction survives exactly until the next time that chat is
        extracted — the quote is still in the transcript, the extractor proposes it
        again, and the user's deletion silently undoes itself.

        ...UNLESS THEY ASKED FOR IT AGAIN — `_reasserted_after_withdrawal`."""
        if self.store is None:
            # A caller with no store cannot have retracted points to compare
            # against. Said out loud rather than left to an AttributeError,
            # because `retry_adjudications` consults this guard now and
            # some callers of that path carry a queue and nothing else.
            return False
        if self._reasserted_after_withdrawal(user_id, cand):
            # Its OWN counter, not `label_reasserts`: that one counts LABELS a
            # later directive brought back, and this is the fact-level carve-out
            # beside it. Sharing one would double-count every re-assertion that
            # carries a label, which is most of them.
            self.counters["retraction_reasserts"] += 1
            # through `shown` - a sensitive fact is its category
            log.info("a later directive re-asserted a withdrawn fact for %s: %s",
                     user_id, shown(cand.get("statement") or cand.get("quote"), cand))
            return False
        flt = {"must": [{"key": "user_id", "match": {"value": user_id}},
                        {"key": "retracted", "match": {"value": True}}]}
        scroll_all = getattr(self.store, "scroll_all", None)
        if scroll_all is not None:
            # PAGINATED: the first 256 retracted points were treated as
            # all of them, so a heavy user's deletion stopped protecting itself.
            points = await scroll_all(self.cfg.collection_memory, flt, limit=256)
        else:
            points = await self.store.scroll(self.cfg.collection_memory, flt,
                                             limit=256)
        q = ex.norm_text(cand["quote"])
        triple = (ex.norm_text(cand["subject"]), ex.norm_predicate(cand["predicate"]),
                  ex.norm_text(cand["object"]))
        for p in points:
            payload = p.get("payload") or {}
            if q and ex.norm_text(payload.get("source_span") or "") == q:
                return True
            if triple == (ex.norm_text(payload.get("subject")),
                          ex.norm_predicate(payload.get("predicate") or ""),
                          ex.norm_text(payload.get("object"))):
                return True
        return False

    # ---------------------------------------------------------- adjudication

    async def retry_adjudications(self, chat_id: str | None = None) -> dict:
        """Rule on everything waiting (for one chat, or everything past the retry
        interval). One `primary` call for the whole batch.

        """
        if self.queue is None:
            return {"adjudicated": 0, "committed": [], "still_awaiting": 0}
        async with self._adjudicating:
            return await self._retry_adjudications(chat_id)

    async def _retry_adjudications(self, chat_id: str | None = None) -> dict:
        self._sync_switches()
        cutoff = None
        if chat_id is None:
            cutoff = time.time() - float(self.opt("adjudication_retry_seconds"))
        waiting = self.queue.awaiting_adjudications(
            chat_id=chat_id, older_than_epoch=cutoff
        )
        if not waiting:
            return {"adjudicated": 0, "committed": [], "still_awaiting": 0}
        first_user = waiting[0]["user_id"]
        deferred = [w for w in waiting if w["user_id"] != first_user]
        waiting = [w for w in waiting if w["user_id"] == first_user]
        if deferred:
            log.info("adjudicating %d item(s) for %s; %d item(s) for %d other "
                     "user(s) wait for the next cycle", len(waiting), first_user,
                     len(deferred), len({w["user_id"] for w in deferred}))

        items = [w["candidate"] for w in waiting]
        messages = adj_mod.build_messages(items)
        budget = QueryBudget(4)
        model = self.opt("adjudication_model")
        max_tokens = adj_mod.budget_for(
            len(items),
            floor=int(self.cfg.adjudication_max_tokens),
            per_item=int(self.cfg.adjudication_max_tokens_per_item),
        )
        try:
            answer = await self.gateway.chat(
                messages,
                max_tokens=max_tokens,
                user=waiting[0]["user_id"],
                node="adjudicate",
                budget=budget,
                model=model,
                timeout=float(self.cfg.adjudication_timeout_s),
                path="memory-write",
                extra={
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "verdicts",
                                        "schema": adj_mod.VERDICT_JSON_SCHEMA},
                    }
                },
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            self.counters["adjudication_failures"] += 1
            self._note_error(f"adjudication: {msg}")
            self.queue.touch_adjudications([w["id"] for w in waiting], msg)
            log.warning("adjudication call failed, items stay awaiting: %s", msg)
            return {"adjudicated": 0, "committed": [], "still_awaiting": len(waiting),
                    "error": msg}

        served = answer.get("model")
        if served == model:
            self._note_success()
        if served != model:
            # GUARD 2 (the design review): `fallback` and `extraction` are
            # the same 4B under two names, and `fallback` is what the gateway
            # substitutes for `primary` automatically. A substitution here is the
            # proposer grading its own work, so it is a FAILURE, not a degraded
            # success. The items wait for Box 1 to come back.
            msg = (f"adjudication was served by {served!r}, not {model!r} — refusing "
                   "to let the proposer grade its own work")
            self.counters["adjudication_fallback_refusals"] += 1
            self.counters["adjudication_failures"] += 1
            self.queue.touch_adjudications([w["id"] for w in waiting], msg)
            log.warning("%s; %d items stay awaiting", msg, len(waiting))
            return {"adjudicated": 0, "committed": [], "still_awaiting": len(waiting),
                    "error": msg}

        try:
            read = adj_mod.read_verdicts(answer["content"], len(items))
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            self.counters["adjudication_failures"] += 1
            self.queue.touch_adjudications([w["id"] for w in waiting], msg)
            log.warning("adjudication answer unusable, items stay awaiting: %s", msg)
            return {"adjudicated": 0, "committed": [], "still_awaiting": len(waiting),
                    "error": msg}

        verdicts = read["verdicts"]
        usage = answer.get("usage") or {}
        if read["repaired"]:
            # The answer ran past its budget. Guard 4: the verdicts that ARE whole
            # are used, because throwing them away is what kept two correct rulings
            # out of the store for 41 cycles, and the rest simply wait.
            self.counters["adjudication_repairs"] += 1
            log.warning(
                "adjudication answer was cut off and REPAIRED (%s): %d of %d items "
                "ruled on; finish_reason %s, %s completion tokens of %d",
                read["repaired"], len(verdicts), len(items),
                answer.get("finish_reason"), usage.get("completion_tokens"),
                max_tokens,
            )
        for n, why in read["ignored"]:
            log.warning("adjudication item %s has no usable verdict: %s", n, why)
        if not verdicts:
            msg = (f"the adjudicator ruled on 0 of {len(items)} items"
                   + (f" ({read['repaired']})" if read["repaired"] else ""))
            self.counters["adjudication_failures"] += 1
            self.queue.touch_adjudications([w["id"] for w in waiting], msg)
            log.warning("%s; items stay awaiting", msg)
            return {"adjudicated": 0, "committed": [], "still_awaiting": len(waiting),
                    "error": msg}

        committed, committed_pairs, committed_detail, chats = [], [], [], set()
        settled, unsettled = 0, []
        rejected = 0          # verdicts that committed nothing (the extraction line)
        for n, waiting_row in enumerate(waiting, 1):
            item = waiting_row["candidate"]
            cand = item["candidate"]
            ruling = verdicts.get(n)
            if ruling is None:
                # No verdict for this one. Guard 1 is unchanged: it goes back to
                # `awaiting_adjudication` and is retried, never auto-committed.
                unsettled.append(waiting_row)
                continue
            verdict = ruling["verdict"]
            chats.add(waiting_row["chat_id"])
            self.counters["adjudicated"] += 1
            settled += 1
            if verdict in ("commit_new", "commit_both"):
                row_user = waiting_row["user_id"]
                labels = self._active_labels(row_user)
                text = " ".join(str(cand.get(k) or "") for k in
                                ("quote", "statement", "object", "subject"))
                if (labels and retract_mod.text_carries_label(text, labels)) or \
                        await self._was_retracted(row_user, cand):
                    self.counters["adjudication_retraction_skips"] += 1
                    self.counters["discarded"] += 1
                    log.info("adjudication verdict %s DISCARDED for %s: the user "
                             "withdrew this before the verdict arrived (%s)",
                             verdict, row_user, shown(text, cand))
                    self.queue.finish_adjudication(
                        waiting_row["id"], STATE_DONE,
                        "discarded: the user withdrew this before the verdict")
                    continue
            if verdict in ("commit_new", "commit_both"):
                if verdict == "commit_new" and item.get("existing"):
                    # ADOPT THE STORED SLOT'S KEY. Supersession keys on
                    # (user_id, subject, predicate), so a replacement proposed under
                    # a different spelling — `residence` where the store holds
                    # `lives_in`, which is exactly the case the cosine near-match
                    # exists to find — would leave the old fact OPEN and the store
                    # holding two current cities. A verdict of commit_new says "this
                    # replaces that", so it is written into that fact's slot.
                    old = item["existing"][0]
                    same_subject = (ex.norm_text(old.get("subject"))
                                    == ex.norm_text(cand.get("subject")))
                    cand = dict(cand)
                    if same_subject:
                        cand["statement_subject"] = cand["subject"]
                        cand["statement_predicate"] = cand["predicate"]
                        cand["subject"] = old.get("subject") or cand["subject"]
                        cand["predicate"] = old.get("predicate") or cand["predicate"]
                    else:
                        log.info(
                            "commit_new keeps its own key: the stored fact is "
                            "about %r and this candidate is about %r",
                            old.get("subject"), cand.get("subject"))
                written = await self._commit(
                    cand, waiting_row["user_id"], adjudicated_by=model,
                    coexist=(verdict == "commit_both"),
                )
                committed.append(written["id"])
                committed_detail.append(self._detail(cand, written))
                committed_pairs.append((cand.get("quote"), written["id"]))
            else:
                self.counters["discarded"] += 1
                rejected += 1
            why = ruling["why"]
            if ruling.get("truncated"):
                why = f"{why} […the answer was cut off here and repaired]"
            self.queue.finish_adjudication(waiting_row["id"], STATE_DONE, why)

        if unsettled:
            self.counters["adjudication_partials"] += 1
            msg = (f"the adjudicator ruled on {settled} of {len(items)} items"
                   + (f" ({read['repaired']})" if read["repaired"] else "")
                   + " — this one waits for the next cycle")
            self.queue.touch_adjudications([w["id"] for w in unsettled], msg)
            log.warning("%s; %d item(s) stay awaiting", msg, len(unsettled))

        # Every turn row whose escalations are all settled is finished.
        for cid in chats:
            if not self.queue.awaiting_adjudications(chat_id=cid):
                ids = [int(r["id"]) for r in self.queue.rows_for(cid, STATE_AWAITING)]
                self.queue.finish(ids, STATE_DONE)
        return {
            "adjudicated": settled,
            "committed": committed,
            # (quote, id) for the caller that is still holding this batch's turns
            # and can attach them to the verbatim sentence (_store_utterances).
            "committed_pairs": committed_pairs,
            "committed_detail": committed_detail,
            "still_awaiting": len(unsettled),
            "rejected": rejected,
            "repaired": read["repaired"],
            "verdicts": {n: v["verdict"] for n, v in verdicts.items()},
            "model": served,
        }

    # --------------------------------------------------------------- commit

    async def _commit(self, cand: dict, user_id: str, adjudicated_by: str | None,
                      coexist: bool = False) -> dict:
        statement, notes = ex.statement_to_store(
            cand,
            subject=cand.get("statement_subject") or cand["subject"],
            predicate=cand.get("statement_predicate") or cand["predicate"],
        )
        if "guard" in notes:
            self.counters["statement_guard_drops"] += 1
        if "anchor" in notes:
            self.counters["statement_name_anchors"] += 1
            log.info("statement anchored on the user's own sentence for %s %s %s",
                     cand["subject"], cand["predicate"], shown(cand["object"], cand))
        statement, redacted = redact_mod.redact(statement)
        obj, obj_hits = redact_mod.redact(str(cand.get("object") or ""))
        span, span_hits = redact_mod.redact(str(cand.get("quote") or ""))
        masked = (redact_mod.count(redacted) + redact_mod.count(obj_hits)
                  + redact_mod.count(span_hits))
        if masked:
            self.counters["secret_shape_redactions"] += masked
            log.warning("masked %d credential shape(s) on a fact for %s before "
                        "committing it", masked, user_id)
        written = await write_fact_core(
            self.cfg, self.store, self.encoders, None,
            subject=cand["subject"],
            predicate=cand["predicate"],
            object=obj,
            user_id=user_id,
            statement=statement,
            valid_from=cand.get("valid_from"),
            source_turn_id=str(cand.get("source_turn_id")),
            source_span=span,
            confidence=cand.get("confidence"),
            proposed_by="extraction",
            adjudicated_by=adjudicated_by,
            chat_id=cand.get("chat_id"),
            # `turn` or `document:<name>` — set by the guard loop out of
            # `ex.source_of`, never by the model, and carried through the durable
            # queue so an adjudicated commit keeps it too.
            source=cand.get("_source") or "turn",
        )
        superseded = written.get("superseded") or []
        closed_utterances = written.get("utterances_closed") or []
        self.counters["utterances_closed_by_supersession"] += len(closed_utterances)
        if closed_utterances:
            log.info("supersession by %s closed %d verbatim sentence(s) whose "
                     "every fact is now closed: %s", written["id"],
                     len(closed_utterances), ",".join(closed_utterances[:8]))
        if coexist and superseded:
            # `commit_both` says the two are different facets of one predicate, not a
            # contradiction — two employers, two languages. The writer closes by
            # (user, subject, predicate) unconditionally, so the close is undone here
            # rather than by giving the writer a second mode: one writer, one set of
            # rules, and this is the documented exception.
            await self.store.set_payload(
                self.cfg.collection_memory, superseded,
                {"valid_to": None, "superseded_by": None},
            )
            await self.store.set_payload(
                self.cfg.collection_memory, [written["id"]],
                {"supersedes": None, "supersedes_ids": [], "coexists_with": superseded},
            )
            reopened = await reopen_utterances(
                self.cfg, self.store, closed_utterances)
            self.counters["utterances_reopened_by_coexist"] += len(reopened)
            self.counters["utterances_closed_by_supersession"] -= len(reopened)
            written["utterances_closed"] = [
                u for u in closed_utterances if u not in set(reopened)]
            written["superseded"] = []
            superseded = []
        self.counters["committed"] += 1
        self.counters["superseded"] += len(superseded)
        log.info(
            "committed %s %s %s for %s (superseded %d, adjudicated_by %s)",
            cand["subject"], cand["predicate"], shown(cand["object"], cand), user_id,
            len(superseded), adjudicated_by,
        )
        return written

    # ---------------------------------------------------------------- health

    def stats(self) -> dict:
        counts = self.queue.counts() if self.queue else {}
        awaiting = len(self.queue.awaiting_adjudications()) if self.queue else 0
        counters = dict(self.counters)
        counters["awaiting"] = awaiting
        calls = counters.get("extraction_calls") or 0
        counters["extraction_seconds_mean"] = (
            round(counters["extraction_seconds_total"] / calls, 3) if calls else None
        )
        counters["extraction_prompt_tokens_mean"] = (
            round(counters["extraction_prompt_tokens_total"] / calls, 1) if calls else None
        )
        extracted = counters.get("extracted") or 0
        counters["quote_guard_drop_rate"] = (
            round(counters["quote_guard_drops"] / extracted, 4) if extracted else None
        )
        return {
            "enabled": self.enabled,
            "reason": self.reason,
            "gate": {
                "measurement": "backup_restore_verified",
                "value": self._measurement("backup_restore_verified"),
                "config_flag": bool(self.cfg.write_path_enabled),
                "rechecked": True,
                "recheck_seconds": GATE_RECHECK_SECONDS,
                "source": self._gate_source(),
                "search_order": getattr(self._measurement, "search_order", None),
                "transitions": list(self.gate_transitions),
                "why": "the platform design — extracted memory exists nowhere else, "
                       "so a verified RESTORE, not a configured backup, is what opens "
                       "this path",
            },
            "queue": {
                "db": self.cfg.queue_db,
                "max": self.opt("queue_max"),
                "user_reserve": self.opt("queue_user_reserve"),
                "reserve_overflow": self.opt("queue_reserve_overflow"),
                "depth": self.queue.depth() if self.queue else None,
                "states": counts,
                "error": self.queue_error,
            },
            "worker": {
                "running": bool(self._task and not self._task.done()),
                "enabled": bool(self.opt("worker_enabled")),
                "tick_seconds": self.cfg.worker_tick_seconds,
                "batch": self.opt("worker_batch"),
                "idle_seconds": self.opt("idle_seconds"),
                "voice_defer_seconds": self.opt("voice_defer_seconds"),
                "last_tick_age_s": (
                    round(time.time() - self.last_tick, 1) if self.last_tick else None
                ),
                "last_error": self.last_error,
                # when it happened, whether a TEST OVERRIDE was active
                # then (and which), and the last call that worked - so a stale
                # error from a test window is never read as the worker's state.
                "last_error_at": self.last_error_at,
                "last_error_under_test_override": bool(self.last_error_overrides),
                "last_error_overrides": self.last_error_overrides,
                "last_success_at": self.last_success_at,
            },
            "directive": {
                "enabled": bool(self.opt("directive_enabled")),
                "doc_chars": self.opt("directive_doc_chars"),
                "max_facts": self.opt("directive_max_facts"),
                "overflow": self.opt("directive_overflow"),
                "rules": [name for name, _ in ex.STORE_RULES],
                "chats_remembered": len(self.last_directive),
                "repairs": sorted(ex.REPAIRS),
                "why": "a turn in which the user TOLD this platform to remember "
                       "something gets a second extraction pass that may also read "
                       "the documents attached to it",
                "retract": {
                    "enabled": True,
                    "endpoint": "POST /v1/memory/retract",
                    "observe_stamp": True,
                    "queue_guard": True,
                    "rules": [name for name, _ in ex.RETRACT_RULES],
                    "cosine": float(self.cfg.retract_cosine),
                    "max": int(self.cfg.retract_max),
                    "clause_scope": True,
                    "ambiguity": True,
                    "bulk_confirmation": retract_mod.BULK_CONFIRMATION,
                    "settles_queue_first": True,
                    "counters": {},
                    "why": "a turn in which the user told this platform to FORGET "
                           "something closes the memories it names - valid_to, "
                           "retracted, retracted_at, retracted_by - and is never "
                           "extracted",
                },
            },
            "models": {
                "extraction": self.opt("extraction_model"),
                "adjudication": self.opt("adjudication_model"),
                "min_confidence": self.opt("min_confidence"),
                "adjudicate_below": self.opt("adjudicate_below"),
                "dedup_cosine": self.opt("dedup_cosine"),
                "structured_output": ex.STRUCTURED_OUTPUT_NOTE,
                # Which extraction rules the RUNNING build carries. A prompt is
                # read at import, so this is how a test tells "the rule is wrong"
                # from "the engine has not been restarted since it was written"
                # (extract.py::PROMPT_RULES).
                "prompt_rules": ex.PROMPT_RULES,
            },
            "guards": {
                # every queue operation keyed on (user_id, chat_id).
                "per_user_queue": True,
                # Open WebUI's RAG wrapper comes off the turn HERE, and an
                # utterance carrying document markup is refused.
                "unwraps_rag_template": True,
                # a transport failure sleeps on a backoff instead of
                # spending one of the row's five attempts.
                "transport_backoff": True,
                # a write for `anonymous` or an empty user id is refused.
                "refuses_anonymous_writes": True,
                # credential shapes are masked before anything is stored.
                "redacts_credentials": True,
                # withdrawal bookkeeping is keyed on queue row ids,
                # and a verdict that arrives after a withdrawal is discarded.
                "retraction_row_watermark": True,
                "adjudication_retraction_guard": True,
                "unsaved_turn_dedup": True,
                # `all` is a scope only in front of a memory-wide object,
                # so "forget all my medication details" is a narrow withdrawal.
                "bulk_scope_needs_object": True,
                # "forget my old address" closes nothing rather than the
                # address the user lives at.
                "refuses_stale_value": True,
                "question_only": "question_only" in ex.GUARDS,
                "instruction_only": "instruction_only" in ex.GUARDS,
                "task_rules": (ex.TASK_RULES_MARK if "task_rules" in ex.GUARDS
                               else None),
                "role_name": "role_name" in ex.GUARDS,
                "supersession_closes_utterances": True,
                "extraction_rules": ex.EXTRACT_RULES_MARK,
                "sensitive": ex.F6_MARK,
                "directive_once": "directive_once" in ex.GUARDS,
            },
            "extraction": {
                "mark": "qualifier bound, one extraction per remember turn, one birthday, "
                        "the user's words (a possession under 'my <noun> <Name>' is the name), "
                        "the recall text",
                "switches": {name: self._switch(name) for name in (
                    "qualifier_bound", "directive_once", "predicate_family",
                    "statement_user_words")},
                "families": {k: list(v) for k, v in ex.PREDICATE_FAMILIES.items()},
                "copy_window_s": DIRECTIVE_COPY_WINDOW_S,
            },
            "complete_statements": {
                "mark": "every statement of a remember turn",
                "switches": {"directive_complete": self._switch("directive_complete")},
                "requires": "predicate_family",
            },
            "cut_salvage": {
                "mark": "a cut extraction answer keeps its complete facts, not retried, never dropped",
                "switches": {"extraction_salvage": self._switch("extraction_salvage")},
            },
            "recall_profile": {
                "mark": "the about-you facts ride along in retrieval recall, the service the user looks "
                        "after is works_on",
                "switches": {name: self._switch(name) for name in ("recall_profile_pin", "works_on_project")},
                "profile_predicates": list(recall_mod.PROFILE_PREDICATES),
                "profile_pin_max": recall_mod.PROFILE_PIN_MAX,
                # the works_on rule's own prompt sentence (extract.PROMPT_RULES_WORKS_ON; static text, on with either switch)
                "prompt_rules": ex.PROMPT_RULES_WORKS_ON,
            },
            "queue_reserve": {
                "mark": "a user's turn is never refused because another user filled the queue",
                "switches": {"queue_user_reserve": int(self.opt("queue_user_reserve")),
                             "queue_reserve_overflow": int(self.opt("queue_reserve_overflow"))},
            },
            "pet_pin": {
                "mark": "the user's own pet rides along with the identity pin, a desk is not an "
                        "employer",
                "switches": {name: self._switch(name) for name in ("recall_pet_pin", "works_at_workspace")},
                "pet_heads": list(recall_mod.PET_HEADS),
            },
            "keeps": {
                "mark": "memory keeps what the user asked it to keep - DIRECTIVE.v1, the carried decision, "
                        "STORABLE.v1, FAITHFUL.v1",
                "switches": {name: self._switch(name) for name in (
                    "directive_model", "carried_fact", "storable_check", "faithful_check")},
                "decisions": [ex.DIRECTIVE_V1_VERSION, ex.STORABLE_V1_VERSION, ex.FAITHFUL_V1_VERSION],
                "directive_family": sorted(ex.DIRECTIVE_V1_FAMILY),
                "prompt_sha256": {
                    name: hashlib.sha256(text.encode("utf-8")).hexdigest()
                    for name, text in (("DIRECTIVE.v1", ex.DIRECTIVE_V1_SYSTEM),
                                       ("STORABLE.v1", ex.STORABLE_V1_SYSTEM),
                                       ("FAITHFUL.v1", ex.FAITHFUL_V1_SYSTEM))},
            },
            "reported_speech": {
                "mark": "the assistant's own words held up for checking are not the user's - REPORTED.v2",
                "switches": {"reported_speech_guard": self._switch("reported_speech_guard")},
                "decisions": [reported_mod.VERSION],
            },
            # EPISODES: one record per chat at its idle boundary, in its own collection.
            "episodes": {
                "enabled": bool(self.opt("episodes_enabled")),
                "collection": self.cfg.collection_episodes,
                "prompt": ep_mod.EPISODE_PROMPT_RULES,
                "max_turns": self.cfg.episode_max_turns,
                "min_chars": self.cfg.episode_min_chars,
                "backfill_max_chats": self.cfg.episode_backfill_max_chats,
                "pending_writes": len(self._episode_tasks),
                "counters": {k: self.counters.get(k, 0) for k in (
                    "episodes_written", "episodes_superseded", "episode_errors",
                    "episode_skipped", "episode_secrets_redacted", "episode_backfills",
                    "episode_backfill_written", "episode_withdrawn_turns",
                    "episode_rewrites_at_write")},
                "forget": "a forget removes stored facts and nothing else; an episode "
                          "closes on 'forget everything ... confirmed' and when its chat "
                          "is deleted (POST /v1/memory/episodes/close)",
            },
            "overrides": dict(self.overrides),
            "counters": counters,
        }
