"""The durable write-path queue: SQLite at `MEMORY_QUEUE_DB`, WAL mode.

Named `turnqueue`, not `queue`: `box2/memory` lands on `sys.path[0]` whenever this
package is started by file path rather than as `memory.main`, and a module called
`queue` there shadows the standard library's for every library in the process.

**Why a file and not an in-process deque.** The architecture makes the write path
asynchronous and queued, and the platform design makes extracted memory the one
thing on this box that cannot be rebuilt from source. A turn that was accepted with
a 202 and then lost to a restart is a fact the platform will never learn — there is
no upstream to replay it from, because Open WebUI's own database holds the chat but
nothing knows which chats were already extracted. So acceptance is durable *before*
the 202 goes back: one INSERT, one commit, no model call.
`test_50_memory_write.py::test_queue_survives_restart` is the assertion.

**Why SQLite specifically.** It is in the standard library (this venv is deliberately
CPU-only and dependency-light — see `requirements.txt`), it survives a hard kill
mid-write, and WAL mode lets the worker read while `/v1/memory/observe` writes. The
alternative on this box would be a Qdrant collection, which would put the queue in
the same store whose loss the queue exists to survive.

Row states, and the one that matters:

    pending                 accepted, not yet extracted
    processing              claimed by a worker tick or a flush
    awaiting_adjudication   extracted; a candidate collided with a stored fact and
                            `primary` has not ruled on it yet. **This state never
                            auto-commits** (the design review's guard 1): when
                            Box 1 is down, adjudication waits.
    done                    extracted and committed (or correctly extracted to nothing)
    dropped                 gave up after MAX_ATTEMPTS, or backpressure evicted it

Timestamps are RFC3339 with microseconds and a literal `Z`, so `MAX(enqueued_at)`
per chat is a plain string comparison and the idle boundary needs no index gymnastics.

Backpressure is a *refusal*, not an eviction. The design review originally
said "drop the oldest unextracted exchange and log it"; refusing the newest is
better on the same reasoning that produced that line — the queue is bounded either
way, and dropping the oldest silently destroys the exchange that has been waiting
longest, while a 503 is visible to the caller that is causing it. The caller is Open
WebUI's filter function, which can and does retry.


"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

STATE_PENDING = "pending"
STATE_PROCESSING = "processing"
STATE_AWAITING = "awaiting_adjudication"
STATE_DONE = "done"
STATE_DROPPED = "dropped"
STATES = (STATE_PENDING, STATE_PROCESSING, STATE_AWAITING, STATE_DONE, STATE_DROPPED)

# A turn that has failed extraction this many times is dropped rather than retried
# for ever: a batch the model cannot parse will not start parsing on attempt 50, and
# an unbounded retry is how a poison row consumes the extraction GPU.
MAX_ATTEMPTS = 5

# How long a transport failure (a dead gateway, a 429, a 5xx) puts a row to sleep,
# by consecutive failure. 30 s covers a service restart, 6 h covers a box that is
# off — and the row is still there when it comes back, which is the whole point.
TRANSPORT_BACKOFF_S = (30, 120, 600, 3600, 21600)
# ...and a ceiling, because "retry for ever" is how a permanently misconfigured
# dependency turns into an unbounded queue. 20 attempts on the schedule above is
# a little over four days of trying before the row is dropped, loudly.
MAX_TRANSPORT_ATTEMPTS = 20


def backoff_seconds(transport_attempts: int) -> int:
    """The delay after the Nth consecutive transport failure (1-based)."""
    n = max(1, int(transport_attempts))
    return int(TRANSPORT_BACKOFF_S[min(n, len(TRANSPORT_BACKOFF_S)) - 1])


SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      TEXT NOT NULL,
    chat_id      TEXT NOT NULL,
    path         TEXT NOT NULL,
    turn_json    TEXT NOT NULL,
    enqueued_at  TEXT NOT NULL,
    state        TEXT NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    last_error   TEXT
);
CREATE INDEX IF NOT EXISTS turns_state_chat ON turns(state, chat_id);
CREATE INDEX IF NOT EXISTS turns_chat ON turns(chat_id);
CREATE INDEX IF NOT EXISTS turns_state_user_chat ON turns(state, user_id, chat_id);

CREATE TABLE IF NOT EXISTS adjudications (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        TEXT NOT NULL,
    chat_id        TEXT NOT NULL,
    candidate_json TEXT NOT NULL,
    source_turn_id INTEGER,
    created_at     TEXT NOT NULL,
    last_try_at    TEXT,
    attempts       INTEGER NOT NULL DEFAULT 0,
    last_error     TEXT,
    state          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS adj_state ON adjudications(state, chat_id);

CREATE TABLE IF NOT EXISTS retracted_labels (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    label      TEXT NOT NULL,
    statement  TEXT,
    at         TEXT NOT NULL,
    at_row     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS retracted_labels_user ON retracted_labels(user_id);
CREATE UNIQUE INDEX IF NOT EXISTS retracted_labels_one
    ON retracted_labels(user_id, label);

-- WHEN THIS USER LAST WITHDREW ANYTHING, as a QUEUE ROW ID and not as a clock
-- reading. `writer._active_labels` and `writer._was_retracted`
-- both have to answer "was this turn accepted before or after the withdrawal",
-- and they answered it by comparing two RFC3339 strings written milliseconds
-- apart. `turns.id` is a monotonic integer that cannot tie.
CREATE TABLE IF NOT EXISTS retraction_marks (
    user_id  TEXT PRIMARY KEY,
    at       TEXT NOT NULL,
    at_row   INTEGER NOT NULL DEFAULT 0
);

-- The one-shot per-user EPISODE backfill a user's
-- first episode request starts. One row per user, written when it starts and
-- stamped when it ends, so a restart never runs it twice for the same person.
CREATE TABLE IF NOT EXISTS episode_backfill (
    user_id     TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    done_at     TEXT,
    chats       INTEGER NOT NULL DEFAULT 0,
    written     INTEGER NOT NULL DEFAULT 0,
    error       TEXT
);

-- The CLEAR-ALL, AT WHICH ROW - so an episode
-- written later (the chat's next idle boundary, the one-shot backfill) leaves
-- out of the chat it summarises every turn accepted before "forget everything
-- about me, confirmed" (term `*`).
-- `*` is the only term written - an earlier version also wrote a single forget's words here
-- (and each chat's own words in a second table), which rewrote what a past
-- conversation's summary said; that is deleted.
CREATE TABLE IF NOT EXISTS episode_withdrawals (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id  TEXT NOT NULL,
    term     TEXT NOT NULL,
    at       TEXT NOT NULL,
    at_row   INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS episode_withdrawals_one
    ON episode_withdrawals(user_id, term);

-- THE PANEL MIRROR'S ONE PIECE OF
-- STATE - the fact ids whose row in the user's Open WebUI memory panel has been
-- CONFIRMED (read back after its insert). A confirmed id whose row is gone with no
-- event hint is the belt for a lost Remove, under the mass-delete valve
-- (`panel.py`). Ids and times only, never content.
CREATE TABLE IF NOT EXISTS panel_seen (
    user_id  TEXT NOT NULL,
    fact_id  TEXT NOT NULL,
    seen_at  TEXT NOT NULL,
    PRIMARY KEY (user_id, fact_id)
);
"""

# Columns added after the first build. SQLite has no `ADD COLUMN IF NOT EXISTS`,
# so each is applied only when `PRAGMA table_info` says it is absent — the queue
# database on this box is months old and must not be rebuilt to gain a column.
MIGRATIONS = (
    # (table, column, DDL)
    ("turns", "next_try_at", "ALTER TABLE turns ADD COLUMN next_try_at TEXT"),
    ("turns", "transport_attempts",
     "ALTER TABLE turns ADD COLUMN transport_attempts INTEGER NOT NULL DEFAULT 0"),
    ("retracted_labels", "at_row",
     "ALTER TABLE retracted_labels ADD COLUMN at_row INTEGER NOT NULL DEFAULT 0"),
)


class Backpressure(RuntimeError):
    """The queue is at `MEMORY_QUEUE_MAX` pending turns."""


def now_stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def stamp_seconds_ago(seconds: float) -> str:
    """`now_stamp()`'s format, `seconds` ago - comparable as a string with `enqueued_at`."""
    return (datetime.now(timezone.utc) - timedelta(seconds=float(seconds))).isoformat(
        timespec="microseconds").replace("+00:00", "Z")


def stamp_epoch(stamp: str) -> float:
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


class TurnQueue:
    """One connection, one lock, every call synchronous.

    The calls are microseconds — an INSERT plus a WAL commit — so they run on the
    event loop rather than in a thread: `asyncio.to_thread` would cost more in
    executor hand-off than the write costs, and `/v1/memory/observe` has a 50 ms
    budget it has to hold under a 3,000-request burst
    (`test_queue_backpressure`)."""

    def __init__(self, db_path: str, queue_max: int):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.queue_max = int(queue_max)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        # NORMAL, not FULL: WAL + NORMAL loses at most the last commits to a host
        # power cut, never to a process kill, and the process kill is the case this
        # queue exists for (test_queue_survives_restart kills the engine with
        # taskkill /F). FULL would fsync on every observe and put the 50 ms budget
        # at the mercy of this laptop's NVMe write latency.
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.commit()
        # Anything left `processing` was interrupted by a restart. It was never
        # committed (commit is the last step), so it goes back on the queue.
        self.db.execute(
            "UPDATE turns SET state=? WHERE state=?", (STATE_PENDING, STATE_PROCESSING)
        )
        self.db.commit()
        self._pending = self._count_state(STATE_PENDING)

    def _migrate(self) -> list[str]:
        """Add the columns this build needs to a database written by an older one."""
        applied = []
        for table, column, ddl in MIGRATIONS:
            cols = {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
            if column in cols:
                continue
            self.db.execute(ddl)
            applied.append(f"{table}.{column}")
        if applied:
            self.db.commit()
        return applied

    # ------------------------------------------------------------------ counts

    def _count_state(self, state: str) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM turns WHERE state=?", (state,)
        ).fetchone()
        return int(row["n"])

    def depth(self) -> int:
        """Pending turns. Kept in memory rather than counted: `observe` must not do
        a table scan per request during a burst."""
        return self._pending

    def counts(self) -> dict:
        with self._lock:
            rows = self.db.execute(
                "SELECT state, COUNT(*) AS n FROM turns GROUP BY state"
            ).fetchall()
            out = {s: 0 for s in STATES}
            for r in rows:
                out[r["state"]] = int(r["n"])
            adj = self.db.execute(
                "SELECT state, COUNT(*) AS n FROM adjudications GROUP BY state"
            ).fetchall()
            out["adjudications"] = {r["state"]: int(r["n"]) for r in adj}
            self._pending = out[STATE_PENDING]
            return out

    # ----------------------------------------------------------------- enqueue

    def pending_for_user(self, user_id: str) -> int:
        """Pending turns of one user (index `turns_state_user_chat`). Read only at the cap - never on the
        ordinary observe path, which keeps its one INSERT."""
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM turns WHERE state=? AND user_id=?", (STATE_PENDING, user_id)
        ).fetchone()
        return int(row["n"])

    def enqueue(self, user_id: str, chat_id: str, path: str, turn: dict,
                overflow: int = 0, user_reserve: int = 0,
                reserve_overflow: int = 0) -> tuple[int, int]:
        """Accept one turn. Raises `Backpressure` at the cap. Returns (row id, depth).


        """
        with self._lock:
            cap = self.queue_max + max(0, int(overflow))
            if self._pending >= cap and int(user_reserve) > 0 \
                    and self._pending < self.queue_max + max(0, int(overflow), int(reserve_overflow)) \
                    and self.pending_for_user(user_id) < int(user_reserve):
                cap = self._pending + 1
            if self._pending >= cap:
                raise Backpressure(
                    f"{self._pending} turns pending, MEMORY_QUEUE_MAX is "
                    f"{self.queue_max}"
                    + (f" (+{int(overflow)} directive overflow)" if overflow else "")
                )
            cur = self.db.execute(
                "INSERT INTO turns (user_id, chat_id, path, turn_json, enqueued_at, "
                "state, attempts) VALUES (?,?,?,?,?,?,0)",
                (user_id, chat_id, path, json.dumps(turn, ensure_ascii=False),
                 now_stamp(), STATE_PENDING),
            )
            self.db.commit()
            self._pending += 1
            return int(cur.lastrowid), self._pending

    # ------------------------------------------------------------------ reads

    def pending_chats(self, user_id: str | None = None) -> list[dict]:
        """One group per (user, chat) with pending turns: chat_id, user_id, the
        set of paths in it, the newest enqueued_at, and how many turns are waiting.

        """
        now = now_stamp()
        sql = ("SELECT chat_id, user_id, MAX(enqueued_at) AS newest, "
               "COUNT(*) AS n, GROUP_CONCAT(DISTINCT path) AS paths "
               "FROM turns WHERE state=? AND (next_try_at IS NULL OR next_try_at<=?)")
        args: tuple = (STATE_PENDING, now)
        if user_id:
            sql += " AND user_id=?"
            args = (*args, user_id)
        sql += " GROUP BY user_id, chat_id ORDER BY newest"
        with self._lock:
            rows = self.db.execute(sql, args).fetchall()
        return [
            {
                "chat_id": r["chat_id"],
                "user_id": r["user_id"],
                "newest": r["newest"],
                "newest_epoch": stamp_epoch(r["newest"]),
                "turns": int(r["n"]),
                "paths": set((r["paths"] or "").split(",")) - {""},
            }
            for r in rows
        ]

    def rows_for(self, chat_id: str, state: str = STATE_PENDING,
                 user_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM turns WHERE chat_id=? AND state=?"
        args: tuple = (chat_id, state)
        if user_id:
            sql += " AND user_id=?"
            args = (*args, user_id)
        sql += " ORDER BY id"
        with self._lock:
            rows = self.db.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def extracted_rows_since(self, user_id: str, chat_id: str, since: str) -> list[dict]:
        """this user's rows of this chat that were EXTRACTED - `done` or
        `awaiting_adjudication` - and enqueued at or after `since` (the table keeps no finish time, so
        the enqueue time bounds the window). `writer._already_extracted_copies` reads it to tell the
        outlet's copy of a remember turn from a turn nobody has extracted yet."""
        with self._lock:
            rows = self.db.execute(
                "SELECT id, turn_json, state, enqueued_at FROM turns WHERE user_id=? AND chat_id=? "
                "AND state IN (?, ?) AND enqueued_at>=? ORDER BY id",
                (user_id, chat_id, STATE_DONE, STATE_AWAITING, since)).fetchall()
        return [dict(r) for r in rows]

    def row_watermark(self) -> int:
        """The highest row id issued so far. A turn accepted LATER has a higher
        one, which is how `writer` tells "this was already queued when the user
        withdrew it" from "the user asked for it again afterwards" without
        comparing two millisecond timestamps."""
        with self._lock:
            row = self.db.execute("SELECT MAX(id) AS m FROM turns").fetchone()
        return int((row["m"] if row else 0) or 0)

    def state_of(self, row_id: int) -> str | None:
        with self._lock:
            row = self.db.execute(
                "SELECT state FROM turns WHERE id=?", (row_id,)
            ).fetchone()
        return row["state"] if row else None

    # ------------------------------------------------------------------ claim

    def claim(self, chat_id: str, user_id: str | None = None) -> list[dict]:
        """Move ONE USER's pending turns in this chat to `processing` and hand them
        back.

        Atomic under the lock, so a flush and a worker tick racing on the same chat
        cannot both extract it — the loser gets an empty list and does nothing.

        """
        now = now_stamp()
        with self._lock:
            if not user_id:
                first = self.db.execute(
                    "SELECT user_id FROM turns WHERE chat_id=? AND state=? AND "
                    "(next_try_at IS NULL OR next_try_at<=?) ORDER BY id LIMIT 1",
                    (chat_id, STATE_PENDING, now),
                ).fetchone()
                if first is None:
                    return []
                user_id = first["user_id"]
            rows = self.db.execute(
                "SELECT * FROM turns WHERE chat_id=? AND user_id=? AND state=? AND "
                "(next_try_at IS NULL OR next_try_at<=?) ORDER BY id",
                (chat_id, user_id, STATE_PENDING, now),
            ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            self.db.execute(
                f"UPDATE turns SET state=?, next_try_at=NULL WHERE id IN "
                f"({','.join('?' * len(ids))})",
                (STATE_PROCESSING, *ids),
            )
            self.db.commit()
            self._pending = self._count_state(STATE_PENDING)
            return [dict(r) for r in rows]

    def finish(self, ids: list[int], state: str, error: str | None = None):
        if not ids:
            return
        with self._lock:
            self.db.execute(
                f"UPDATE turns SET state=?, last_error=? WHERE id IN "
                f"({','.join('?' * len(ids))})",
                (state, error, *ids),
            )
            self.db.commit()
            if state == STATE_PENDING:
                self._pending = self._count_state(STATE_PENDING)

    def retry(self, ids: list[int], error: str, transport: bool = False) -> dict:
        """Failed extraction: back on the queue, or dropped once it has given up.


        * `transport=False` — the model answered and the answer was unusable. That
          is the row's own fault, it counts toward `MAX_ATTEMPTS`, and the row is
          dropped when it runs out. Unchanged.
        * `transport=True` — the gateway or `extraction` could not be reached, or
          answered 429 or 5xx. Nothing about the row caused it and nothing about
          the row will fix it, so `attempts` is NOT touched: the row sleeps on
          `next_try_at` for 30 s, then 2 min, 10 min, 1 h, 6 h, and is dropped only
          after `MAX_TRANSPORT_ATTEMPTS` of those. Before this, a ten-second outage
          burned five attempts in five ticks and destroyed the turn.

        Returns `{"pending": [...], "dropped": [...], "sleeping_until": stamp|None}`
        so the caller can say what really happened instead of guessing."""
        if not ids:
            return {"pending": [], "dropped": [], "sleeping_until": None}
        marks = ",".join("?" * len(ids))
        with self._lock:
            if transport:
                self.db.execute(
                    f"UPDATE turns SET transport_attempts=transport_attempts+1, "
                    f"last_error=? WHERE id IN ({marks})",
                    (error[:500], *ids),
                )
                rows = self.db.execute(
                    f"SELECT id, transport_attempts FROM turns WHERE id IN ({marks})",
                    tuple(ids),
                ).fetchall()
                sleeping = None
                for row in rows:
                    n = int(row["transport_attempts"] or 0)
                    if n >= MAX_TRANSPORT_ATTEMPTS:
                        self.db.execute(
                            "UPDATE turns SET state=?, next_try_at=NULL WHERE id=?",
                            (STATE_DROPPED, int(row["id"])),
                        )
                        continue
                    until = datetime.fromtimestamp(
                        datetime.now(timezone.utc).timestamp() + backoff_seconds(n),
                        timezone.utc,
                    ).isoformat(timespec="microseconds").replace("+00:00", "Z")
                    sleeping = until if sleeping is None else min(sleeping, until)
                    self.db.execute(
                        "UPDATE turns SET state=?, next_try_at=? WHERE id=?",
                        (STATE_PENDING, until, int(row["id"])),
                    )
            else:
                self.db.execute(
                    f"UPDATE turns SET attempts=attempts+1, last_error=?, "
                    f"next_try_at=NULL, "
                    f"state=CASE WHEN attempts+1 >= {MAX_ATTEMPTS} "
                    f"THEN '{STATE_DROPPED}' ELSE '{STATE_PENDING}' END "
                    f"WHERE id IN ({marks})",
                    (error[:500], *ids),
                )
                sleeping = None
            self.db.commit()
            states = self.db.execute(
                f"SELECT id, state FROM turns WHERE id IN ({marks})", tuple(ids)
            ).fetchall()
            self._pending = self._count_state(STATE_PENDING)
        return {
            "pending": [int(r["id"]) for r in states if r["state"] == STATE_PENDING],
            "dropped": [int(r["id"]) for r in states if r["state"] == STATE_DROPPED],
            "sleeping_until": sleeping,
        }

    # ---------------------------------------------------------- adjudications

    def add_adjudication(self, user_id: str, chat_id: str, candidate: dict,
                         source_turn_id: int | None) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO adjudications (user_id, chat_id, candidate_json, "
                "source_turn_id, created_at, attempts, state) VALUES (?,?,?,?,?,0,?)",
                (user_id, chat_id, json.dumps(candidate, ensure_ascii=False),
                 source_turn_id, now_stamp(), STATE_AWAITING),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def awaiting_adjudications(self, chat_id: str | None = None,
                               older_than_epoch: float | None = None) -> list[dict]:
        with self._lock:
            if chat_id:
                rows = self.db.execute(
                    "SELECT * FROM adjudications WHERE state=? AND chat_id=? ORDER BY id",
                    (STATE_AWAITING, chat_id),
                ).fetchall()
            else:
                rows = self.db.execute(
                    "SELECT * FROM adjudications WHERE state=? ORDER BY id",
                    (STATE_AWAITING,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if older_than_epoch is not None:
                last = d["last_try_at"] or d["created_at"]
                if stamp_epoch(last) > older_than_epoch:
                    continue
            d["candidate"] = json.loads(d["candidate_json"])
            out.append(d)
        return out

    def finish_adjudication(self, adj_id: int, state: str, error: str | None = None):
        with self._lock:
            self.db.execute(
                "UPDATE adjudications SET state=?, last_error=?, last_try_at=? WHERE id=?",
                (state, error, now_stamp(), adj_id),
            )
            self.db.commit()

    def touch_adjudications(self, ids: list[int], error: str | None = None):
        """A retry that did not resolve: record the attempt so the retry timer does
        not spin on it, and leave it awaiting."""
        if not ids:
            return
        with self._lock:
            self.db.execute(
                f"UPDATE adjudications SET attempts=attempts+1, last_try_at=?, "
                f"last_error=? WHERE id IN ({','.join('?' * len(ids))})",
                (now_stamp(), (error or "")[:500], *ids),
            )
            self.db.commit()

    # ------------------------------------------------- what a withdrawal took

    def record_retracted_labels(self, user_id: str, labels: list,
                                statements: list | tuple = (),
                                at: str | None = None) -> str:
        """Remember that these labels were withdrawn, when, and AT WHICH ROW.
        Idempotent: a second withdrawal of the same label moves both forward,
        because what they are for is deciding whether a later turn re-asserts it.

        `at_row` is the queue's row watermark at this instant: every turn
        accepted after this withdrawal has a higher id, and every turn that was
        already waiting has a lower one. That comparison is an integer and cannot
        tie; the timestamp it replaces was written milliseconds apart from the
        rows it was compared against."""
        stamp = at or now_stamp()
        first = next((s for s in (statements or []) if s), None)
        with self._lock:
            row = self.db.execute("SELECT MAX(id) AS m FROM turns").fetchone()
            at_row = int((row["m"] if row else 0) or 0)
            for label in labels or []:
                item = str(label or "").strip()
                if not item:
                    continue
                self.db.execute(
                    "INSERT INTO retracted_labels (user_id, label, statement, at, "
                    "at_row) VALUES (?,?,?,?,?) ON CONFLICT(user_id, label) DO "
                    "UPDATE SET at=excluded.at, statement=excluded.statement, "
                    "at_row=excluded.at_row",
                    (user_id, item, (first or "")[:500], stamp, at_row),
                )
            self.db.commit()
        return stamp

    def record_retraction_mark(self, user_id: str, at: str | None = None) -> dict:
        """Write down that this user withdrew something just now, whether or not
        the withdrawal carried a LABEL.

        `retracted_labels` only ever records the words nobody could have written
        unless the user did. A withdrawal of "my address" carries none, and
        `writer._was_retracted` still has to be able to tell a re-assertion after
        it from the turn it was about — so the watermark is kept for every
        withdrawal, labelled or not."""
        stamp = at or now_stamp()
        with self._lock:
            row = self.db.execute("SELECT MAX(id) AS m FROM turns").fetchone()
            at_row = int((row["m"] if row else 0) or 0)
            self.db.execute(
                "INSERT INTO retraction_marks (user_id, at, at_row) VALUES (?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET at=excluded.at, "
                "at_row=excluded.at_row",
                (user_id, stamp, at_row),
            )
            self.db.commit()
        return {"at": stamp, "at_row": at_row}

    def retraction_mark_for(self, user_id: str) -> dict | None:
        with self._lock:
            row = self.db.execute(
                "SELECT at, at_row FROM retraction_marks WHERE user_id=?", (user_id,)
            ).fetchone()
        return dict(row) if row else None

    def retracted_labels_for(self, user_id: str) -> list[dict]:
        """`[{"label", "at", "at_row", "statement"}]` for this user, oldest first."""
        with self._lock:
            rows = self.db.execute(
                "SELECT label, statement, at, at_row FROM retracted_labels "
                "WHERE user_id=? ORDER BY at, id", (user_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_retracted_labels(self, user_id: str, labels: list) -> int:
        """Forget that these were withdrawn - the user asked for them again."""
        items = [str(l or "").strip() for l in (labels or []) if str(l or "").strip()]
        if not items:
            return 0
        with self._lock:
            n = self.db.execute(
                "DELETE FROM retracted_labels WHERE user_id=? AND label IN "
                f"({','.join('?' * len(items))})", (user_id, *items)
            ).rowcount
            self.db.commit()
        return int(n)

    def drop_pending_with_label(self, user_id: str, labels: list,
                                matcher) -> list[int]:
        """Close every still-PENDING turn of this user's that carries one of
        these labels: `state=dropped`, `last_error=retracted`.

        `matcher(text, labels) -> bool` is passed in rather than imported, so
        this module goes on depending on nothing but the standard library (see
        the header) and the whole-word rule lives in ONE place - `retract.py`,
        beside the rule that chose the points.

        Only `pending`. A row already `processing` is claimed by a worker that is
        mid-extraction, and reaching into it from here would race with the very
        code path this is protecting; that row is caught on the way out instead,
        by the writer's own label guard."""
        items = [str(l or "").strip() for l in (labels or []) if str(l or "").strip()]
        if not items:
            return []
        with self._lock:
            rows = self.db.execute(
                "SELECT id, turn_json FROM turns WHERE user_id=? AND state=?",
                (user_id, STATE_PENDING),
            ).fetchall()
            hits = []
            for row in rows:
                try:
                    turn = json.loads(row["turn_json"])
                except (ValueError, TypeError):
                    continue
                if matcher(str(turn.get("user") or ""), items):
                    hits.append(int(row["id"]))
            if hits:
                self.db.execute(
                    f"UPDATE turns SET state=?, last_error=? WHERE id IN "
                    f"({','.join('?' * len(hits))})",
                    (STATE_DROPPED, "retracted", *hits),
                )
                self.db.commit()
                self._pending = self._count_state(STATE_PENDING)
        return hits

    def drop_awaiting_with_label(self, user_id: str, labels: list,
                                 matcher) -> list[int]:
        """

        THE HOLE THIS CLOSES. A candidate that collided with a stored fact, or that
        the extractor was only 0.7 sure of, is parked in `adjudications` until Box 1
        can rule on it. `drop_pending_with_label` above sweeps `turns` and has never
        looked at this table, so: the user withdrew the fact, `retract_core` closed
        every point, Box 1 came back, the verdict arrived, and `_commit` wrote the
        withdrawn fact straight back into the store — reproduced in
        `driver_adjudication_resurrect.py`. The row is finished `done` with
        `last_error='retracted'`, which is exactly how a withdrawn TURN is
        recorded, so the two read the same in `/v1/memory/queue`."""
        items = [str(l or "").strip() for l in (labels or []) if str(l or "").strip()]
        if not items:
            return []
        with self._lock:
            rows = self.db.execute(
                "SELECT id, candidate_json FROM adjudications WHERE user_id=? AND "
                "state=?", (user_id, STATE_AWAITING),
            ).fetchall()
            hits = []
            for row in rows:
                try:
                    item = json.loads(row["candidate_json"])
                except (ValueError, TypeError):
                    continue
                cand = (item or {}).get("candidate") or {}
                text = " ".join(str(cand.get(k) or "") for k in
                                ("quote", "statement", "object", "subject",
                                 "source_sentence"))
                if matcher(text, items):
                    hits.append(int(row["id"]))
            if hits:
                self.db.execute(
                    f"UPDATE adjudications SET state=?, last_error=?, last_try_at=? "
                    f"WHERE id IN ({','.join('?' * len(hits))})",
                    (STATE_DONE, "retracted", now_stamp(), *hits),
                )
                self.db.commit()
        return hits


    def chat_history(self, user_id: str, chat_id: str, limit: int = 40) -> list[dict]:
        """The chat's LAST `limit` turns of this user, oldest first, any state but
        dropped - the rows an episode of it is written from."""
        with self._lock:
            rows = self.db.execute(
                "SELECT * FROM turns WHERE user_id=? AND chat_id=? AND state<>? "
                "ORDER BY id DESC LIMIT ?",
                (user_id, chat_id, STATE_DROPPED, int(limit))).fetchall()
        return [dict(r) for r in reversed(rows)]

    def user_chats(self, user_id: str, limit: int = 12) -> list[dict]:
        """This user's most recent chats that have finished extracting (every row
        `done`), newest first: `[{chat_id, turns, first_at, last_at}]`."""
        with self._lock:
            rows = self.db.execute(
                "SELECT chat_id, COUNT(*) AS turns, MIN(enqueued_at) AS first_at, "
                "MAX(enqueued_at) AS last_at, "
                "SUM(CASE WHEN state<>? THEN 1 ELSE 0 END) AS open_rows "
                "FROM turns WHERE user_id=? GROUP BY chat_id "
                "ORDER BY MAX(id) DESC LIMIT ?",
                (STATE_DONE, user_id, int(limit) * 3)).fetchall()
        out = [dict(r) for r in rows if not r["open_rows"]]
        return [{k: r[k] for k in ("chat_id", "turns", "first_at", "last_at")}
                for r in out[:int(limit)]]

    def episode_backfill_state(self, user_id: str) -> dict | None:
        with self._lock:
            row = self.db.execute("SELECT * FROM episode_backfill WHERE user_id=?",
                                  (user_id,)).fetchone()
        return dict(row) if row else None

    def start_episode_backfill(self, user_id: str) -> bool:
        """Claim the one backfill for this user. False when it was ever started."""
        with self._lock:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO episode_backfill(user_id, started_at) VALUES (?, ?)",
                (user_id, now_stamp()))
            self.db.commit()
            return cur.rowcount == 1

    def finish_episode_backfill(self, user_id: str, chats: int, written: int,
                                error: str | None = None) -> None:
        with self._lock:
            self.db.execute(
                "UPDATE episode_backfill SET done_at=?, chats=?, written=?, error=? "
                "WHERE user_id=?", (now_stamp(), int(chats), int(written), error, user_id))
            self.db.commit()

    def record_episode_withdrawals(self, user_id: str, terms: list,
                                   at: str | None = None) -> dict:
        """Remember these terms and this instant's row watermark for the user.
        Idempotent: a second clear-all moves it forward."""
        stamp = at or now_stamp()
        items = [str(t or "").strip() for t in (terms or []) if str(t or "").strip()]
        with self._lock:
            row = self.db.execute("SELECT MAX(id) AS m FROM turns").fetchone()
            at_row = int((row["m"] if row else 0) or 0)
            for term in items:
                self.db.execute(
                    "INSERT INTO episode_withdrawals (user_id, term, at, at_row) "
                    "VALUES (?,?,?,?) ON CONFLICT(user_id, term) DO UPDATE SET "
                    "at=excluded.at, at_row=excluded.at_row",
                    (user_id, term, stamp, at_row))
            self.db.commit()
        return {"at": stamp, "at_row": at_row, "terms": items}

    def episode_withdrawals_for(self, user_id: str) -> list[dict]:
        """`[{"term", "at", "at_row"}]` for this user, oldest first."""
        with self._lock:
            return [dict(r) for r in self.db.execute(
                "SELECT term, at, at_row FROM episode_withdrawals WHERE user_id=? "
                "ORDER BY at, id", (user_id,)).fetchall()]

    def clear_episode_state(self, user_id: str) -> dict:
        """Test support (`/v1/memory/test/purge_retractions`): this user's episode
        withdrawals and the claim on their one-shot backfill."""
        with self._lock:
            w = self.db.execute("DELETE FROM episode_withdrawals WHERE user_id=?",
                                (user_id,)).rowcount
            b = self.db.execute("DELETE FROM episode_backfill WHERE user_id=?",
                                (user_id,)).rowcount
            self.db.commit()
        return {"episode_withdrawals": int(w), "episode_backfill": int(b)}

    # test support for
    # `/v1/memory/test/purge_episodes`. The one-shot backfill summarises a user's
    # finished chats out of `turns`, so a purge that cleared the claim on it and
    # left the turns behind would write the purged episodes straight back on the
    # user's next episode request - the account's turns go with it, BY USER_ID and
    # in every state, which also covers a chat deleted in Open WebUI before the
    # purge (`purge_residue.py`'s WANTED_ENDPOINT item 2).
    def purge_user_rows(self, user_id: str) -> dict:
        """Delete every `turns` and `adjudications` row of this user. Test support."""
        if not user_id:
            raise ValueError("refusing to purge with an empty user_id")
        with self._lock:
            t = self.db.execute("DELETE FROM turns WHERE user_id=?", (user_id,)).rowcount
            a = self.db.execute("DELETE FROM adjudications WHERE user_id=?",
                                (user_id,)).rowcount
            self.db.commit()
            self._pending = self._count_state(STATE_PENDING)
        return {"turns": int(t), "adjudications": int(a)}

    def user_rows(self, user_id: str) -> dict:
        """What the queue still holds of this user: `turns`, `episode_backfill`,
        `episode_withdrawals`. Read-only."""
        with self._lock:
            return {table: int(self.db.execute(
                f"SELECT COUNT(*) FROM {table} WHERE user_id=?", (user_id,)).fetchone()[0])
                for table in ("turns", "episode_backfill", "episode_withdrawals")}


    def panel_seen_ids(self, user_id: str) -> set:
        with self._lock:
            return {str(r[0]) for r in self.db.execute(
                "SELECT fact_id FROM panel_seen WHERE user_id=?", (user_id,)).fetchall()}

    def panel_seen_add(self, user_id: str, fact_ids) -> int:
        ids = sorted({str(i) for i in (fact_ids or []) if str(i or "").strip()})
        if not ids:
            return 0
        with self._lock:
            n = 0
            for fid in ids:
                n += self.db.execute(
                    "INSERT OR IGNORE INTO panel_seen (user_id, fact_id, seen_at) "
                    "VALUES (?,?,?)", (user_id, fid, now_stamp())).rowcount
            self.db.commit()
        return int(n)

    def panel_seen_drop(self, user_id: str, fact_ids) -> int:
        ids = sorted({str(i) for i in (fact_ids or []) if str(i or "").strip()})
        if not ids:
            return 0
        with self._lock:
            n = 0
            for fid in ids:
                n += self.db.execute("DELETE FROM panel_seen WHERE user_id=? AND fact_id=?",
                                     (user_id, fid)).rowcount
            self.db.commit()
        return int(n)

    def panel_chat_states(self, chat_id: str, user_id: str) -> list[str]:
        """The states of every queue row of one `panel:` chat of this user."""
        with self._lock:
            return [str(r[0]) for r in self.db.execute(
                "SELECT state FROM turns WHERE chat_id=? AND user_id=? ORDER BY id",
                (chat_id, user_id)).fetchall()]

    def panel_counts(self, user_id: str) -> dict:
        """What the queue still holds of this user's panel: `panel_seen` rows and
        `panel:<user_id>:` turn rows. Read-only."""
        like = ("panel:" + user_id + ":").replace("%", r"\%").replace("_", r"\_") + "%"
        with self._lock:
            s = self.db.execute("SELECT COUNT(*) FROM panel_seen WHERE user_id=?",
                                (user_id,)).fetchone()[0]
            t = self.db.execute(
                r"SELECT COUNT(*) FROM turns WHERE user_id=? AND chat_id LIKE ? ESCAPE '\'",
                (user_id, like)).fetchone()[0]
        return {"panel_seen": int(s), "panel_turns": int(t)}

    def clear_panel(self, user_id: str) -> dict:
        """Test support (`/v1/memory/test/purge` with `user_id`):
        this user's `panel_seen` rows and the queue rows of their `panel:<user_id>:`
        chats. Nobody else's."""
        if not user_id:
            raise ValueError("refusing to clear the panel state of an empty user_id")
        like = ("panel:" + user_id + ":").replace("%", r"\%").replace("_", r"\_") + "%"
        with self._lock:
            s = self.db.execute("DELETE FROM panel_seen WHERE user_id=?",
                                (user_id,)).rowcount
            t = self.db.execute(
                r"DELETE FROM turns WHERE user_id=? AND chat_id LIKE ? ESCAPE '\'",
                (user_id, like)).rowcount
            a = self.db.execute(
                r"DELETE FROM adjudications WHERE user_id=? AND chat_id LIKE ? ESCAPE '\'",
                (user_id, like)).rowcount
            self.db.commit()
            self._pending = self._count_state(STATE_PENDING)
        return {"panel_seen": int(s), "panel_turns": int(t), "panel_adjudications": int(a)}

    # ------------------------------------------------------------------ admin

    def purge_prefix(self, prefix: str) -> dict:
        """Delete every row whose chat_id starts with `prefix`. Test support only —
        see `main.py`'s `/v1/memory/test/*` block for what guards it. The queue is
        not the irreplaceable store; the collections are, and nothing here can
        touch them."""
        if not prefix:
            raise ValueError("refusing to purge with an empty prefix")
        like = prefix.replace("%", r"\%").replace("_", r"\_") + "%"
        with self._lock:
            t = self.db.execute(
                r"DELETE FROM turns WHERE chat_id LIKE ? ESCAPE '\'", (like,)
            ).rowcount
            a = self.db.execute(
                r"DELETE FROM adjudications WHERE chat_id LIKE ? ESCAPE '\'", (like,)
            ).rowcount
            self.db.commit()
            self._pending = self._count_state(STATE_PENDING)
        return {"turns": t, "adjudications": a, "pending": self._pending}

    def close(self):
        with self._lock:
            self.db.close()
