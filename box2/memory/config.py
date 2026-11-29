"""Configuration for the Box 2 memory engine (box2:8400, box2-LOCAL).

Nothing here is a literal that belongs somewhere else. Contract values come from
`box2/services.env` — the single source of truth, the same role `box1/serving.env`
plays on Box 1 — and secrets from `box2/.env` (gitignored). The resolution order
is the tests' own (`box2/tests/conftest.py::secret`): **the process environment
first, then the file**, so a one-off run can override anything by exporting it
without editing a tracked file.

Two classes of setting, and the line between them is deliberate:

* **Contract** — read from `services.env`: `MEMORY_PORT`, `QDRANT_COLLECTION_DOCS`,
  `QDRANT_COLLECTION_MEMORY`, `MEMORY_MAX_GENERATION_CALLS`, `EMBEDDING_DIM`,
  `ENCODERS_PORT`, `ENCODERS_MODEL_DIR`, `EMBEDDING_MODEL`. Changing one of these
  is a change to what the platform promises.
* **Tuning** — code defaults, overridable from the environment: `MEMORY_MAX_HOPS`,
  the top-k/top-n numbers, the hop threshold, the chunk size, the generation
  max_tokens, the virtual key's caps. These are knobs for this box on this day,
  and `box2/encoders/README.md` states the rule they follow: promote one into
  `services.env` the day it becomes a decision instead of a default.

"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BOX2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BOX2_DIR.parent
SERVICES_ENV_FILE = BOX2_DIR / "services.env"
ENV_FILE = BOX2_DIR / ".env"
MEASUREMENTS_FILE = BOX2_DIR / "measurements.json"


# `box2/measurements.json` is a GIT-TRACKED file that every pytest run rewrites,
# and `conftest.record_measurement` rewrites the WHOLE file with a truncating
# `write_text` — resetting it to a single key when it cannot parse what is there.
# Two suites overlapping (which happens on this box: a live suite, the fleet
# worker, a hook) is enough to lose `backup_restore_verified`, and the next engine
# restart then comes up with the write path DISABLED and every observe a silent
# 503. It is also the wrong place on its own terms: a git checkout, a revert or a
# merge should not be able to decide whether this platform may write memory.
#
# The backup runbook's "The write-path gate file" section is the human procedure.
GATE_FILE = Path(
    os.environ.get("MEMORY_GATE_FILE") or str(REPO_ROOT / "memory-write-gate.json")
)


def _read_json(path: Path) -> dict | None:
    import json

    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def measurement(key: str, default=None):
    """

    The write path's gate reads `backup_restore_verified` through here, which is why
    this lives in config rather than in a test helper: the service must be able to
    refuse to open the write path on its own, without a test present.

    """
    data = _read_json(GATE_FILE)
    if isinstance(data, dict) and key in data:
        return data.get(key, default)
    data = _read_json(MEASUREMENTS_FILE)
    if isinstance(data, dict):
        return data.get(key, default)
    return default


def measurement_source(key: str = "backup_restore_verified") -> str:
    """Which file answered — for `/health`, so a human can see WHICH marker this
    engine is running on rather than infer it.

    """
    data = _read_json(GATE_FILE)
    if isinstance(data, dict) and key in data:
        return str(GATE_FILE)
    if MEASUREMENTS_FILE.exists():
        return str(MEASUREMENTS_FILE)
    return "none"


# Carried ON the reader, because `WritePath` is handed the reader and not this
# module (a test passes its own lambda). `source_of` is the file that ANSWERED and
# is called per read; `search_order` is the order it looks in, which is a
# different fact and is labelled as one.
measurement.source_of = measurement_source  # type: ignore[attr-defined]
measurement.search_order = str(GATE_FILE) + " then " + str(MEASUREMENTS_FILE)  # type: ignore[attr-defined]


def _load_kv(path: Path) -> dict[str, str]:
    """Parse a KEY=value file. CRLF-tolerant, comment-tolerant, exactly the way
    conftest.load_services_env / load_env_file do it — one parser shape across the
    box means a file that works for the tests works for the service."""
    out: dict[str, str] = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


def load_services_env() -> dict[str, str]:
    return _load_kv(SERVICES_ENV_FILE)


def load_env_file() -> dict[str, str]:
    """box2/.env. SECRETS — nothing may print, log or record a value from here."""
    return _load_kv(ENV_FILE)


def secret(name: str, default: str | None = None) -> str | None:
    """A secret by name: process environment first, then box2/.env. Never print
    the result; `fingerprint()` is how a log line says *which* key it holds."""
    return os.environ.get(name) or load_env_file().get(name, default)


def fingerprint(value: str | None) -> str:
    """Short, non-reversible tag for a secret — conftest.secret_fingerprint's
    scheme, so a health body and a failing test name the same key the same way."""
    import hashlib

    return hashlib.sha256((value or "").encode()).hexdigest()[:12]


def _env(name: str, services: dict[str, str], default):
    """Environment override, then services.env, then the code default."""
    raw = os.environ.get(name, services.get(name))
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class MemoryConfig:
    # --- contract (services.env) ---------------------------------------------
    port: int = 8400
    host: str = "0.0.0.0"
    collection_docs: str = "feiwa_docs"
    collection_memory: str = "feiwa_memory"
    embedding_dim: int = 1024
    max_generation_calls: int = 15

    # --- where the neighbours are --------------------------------------------
    qdrant_url: str = "http://127.0.0.1:6333"
    encoders_url: str = "http://127.0.0.1:8300"
    gateway_url: str = "http://127.0.0.1:4000"

    # --- tuning ---------------------------------------------------------------
    generation_model: str = "primary"
    max_hops: int = 2
    retrieve_top_k: int = 20
    rerank_top_n: int = 8
    hop_score_threshold: float = 0.5
    synth_max_tokens: int = 512
    hop_max_tokens: int = 64
    chunk_tokens: int = 512
    chunk_overlap: int = 64
    key_alias: str = "memory-engine"
    key_max_parallel: int = 2
    key_rpm: int = 60

    recall_max_facts: int = 24
    recall_max_tokens: int = 1200
    recall_threshold: float = 0.002
    recall_retrieve_top_k: int = 64
    request_timeout_s: float = 900.0
    encoders_timeout_s: float = 180.0
    qdrant_timeout_s: float = 60.0

    # --- write path ------------------------------------------------------------
    # Contract, all from services.env. `write_path_enabled` is NOT on its own
    # permission to write: writer.WritePath also requires
    # `backup_restore_verified: true` in box2/measurements.json and reports which
    # of the two closed the gate (the platform design).
    write_path_enabled: bool = True
    queue_db: str = str(REPO_ROOT / "memory" / "queue.db")
    queue_max: int = 2000
    queue_user_reserve: int = 32
    queue_reserve_overflow: int = 400
    idle_seconds: int = 120
    voice_defer_seconds: int = 900
    worker_enabled: bool = True
    worker_batch: int = 4
    worker_tick_seconds: float = 2.0
    extraction_model: str = "extraction"
    adjudication_model: str = "primary"
    min_confidence: float = 0.6
    adjudicate_below: float = 0.8
    dedup_cosine: float = 0.92
    adjudication_retry_seconds: int = 300
    extraction_max_tokens: int = 1024
    adjudication_max_tokens: int = 256
    adjudication_max_tokens_per_item: int = 64
    open_facts_in_prompt: int = 50
    extraction_timeout_s: float = 180.0
    adjudication_timeout_s: float = 600.0

    directive_enabled: bool = True
    directive_doc_chars: int = 48000
    directive_max_facts: int = 12
    directive_max_tokens: int = 2048
    directive_overflow: int = 200

    # NEITHER IS IN services.env, deliberately, and this is the documented pattern
    # for a knob that is tuning rather than contract (box2/memory/README.md: nine
    # others are read the same way). `_env` still reads services.env first, so
    # promoting one is adding a line there and nothing else.
    retract_cosine: float = 0.80
    retract_max: int = 12

    timezone: str = ""

    collection_episodes: str = "feiwa_episodes"
    episodes_enabled: bool = True
    # the chat text one episode call may see: the most recent turns, capped
    episode_max_turns: int = 40
    episode_max_chars: int = 12000
    episode_assistant_chars: int = 900     # of each assistant answer
    episode_min_chars: int = 40            # of user text in the whole chat
    episode_max_tokens: int = 700
    # the backfill a user's first episode request starts (one model call a chat)
    episode_backfill_max_chats: int = 12
    episode_recall_scan: int = 64          # scroll+rerank up to this many; else search

    qualifier_bound: bool = True          # the qualifier repair stays in one clause
    directive_once: bool = True           # one extraction per remember turn
    predicate_family: bool = True         # one birthday
    statement_user_words: bool = True     # a stored fact reads as the user's sentence
    directive_complete: bool = True       # every statement of a remember turn
    extraction_salvage: bool = True       # a cut answer keeps its complete facts
    recall_profile_pin: bool = True       # the "about you" facts ride along in retrieval recall
    works_on_project: bool = True         # the service/project the user looks after is works_on
    recall_pet_pin: bool = True           # the user's own pet rides along with the identity pin
    works_at_workspace: bool = True       # a desk/table after "work at" is not an employer
    directive_model: bool = True          # DIRECTIVE.v1 on an unstamped note_that/for_the_record turn
    carried_fact: bool = True             # the carried decision is one fact, in the user's words
    storable_check: bool = False          # STORABLE.v1 on the verbatim path (OFF: measured below the bar)
    faithful_check: bool = True           # FAITHFUL.v1: a reading beyond its span is stored as the span
    reported_speech_guard: bool = True    # the assistant's words held up for checking are not the user's

    # --- derived / discovered --------------------------------------------------
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    encoders_model_dir: str = str(REPO_ROOT / "models" / "encoders")
    services_env_file: str = field(default_factory=lambda: str(SERVICES_ENV_FILE))
    env_file: str = field(default_factory=lambda: str(ENV_FILE))

    @classmethod
    def load(cls) -> "MemoryConfig":
        s = load_services_env()
        encoders_port = _env("ENCODERS_PORT", s, 8300)
        return cls(
            port=_env("MEMORY_PORT", s, 8400),
            host=os.environ.get("MEMORY_HOST", "0.0.0.0"),
            collection_docs=_env("QDRANT_COLLECTION_DOCS", s, "feiwa_docs"),
            collection_memory=_env("QDRANT_COLLECTION_MEMORY", s, "feiwa_memory"),
            embedding_dim=_env("EMBEDDING_DIM", s, 1024),
            max_generation_calls=_env("MEMORY_MAX_GENERATION_CALLS", s, 15),
            qdrant_url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/"),
            encoders_url=os.environ.get(
                "ENCODERS_URL", f"http://127.0.0.1:{encoders_port}"
            ).rstrip("/"),
            gateway_url=os.environ.get("GATEWAY_URL", "http://127.0.0.1:4000").rstrip("/"),
            generation_model=_env("MEMORY_GENERATION_MODEL", s, "primary"),
            max_hops=_env("MEMORY_MAX_HOPS", s, 2),
            retrieve_top_k=_env("MEMORY_RETRIEVE_TOP_K", s, 20),
            rerank_top_n=_env("MEMORY_RERANK_TOP_N", s, 8),
            hop_score_threshold=_env("MEMORY_HOP_SCORE_THRESHOLD", s, 0.5),
            synth_max_tokens=_env("MEMORY_SYNTH_MAX_TOKENS", s, 512),
            hop_max_tokens=_env("MEMORY_HOP_MAX_TOKENS", s, 64),
            chunk_tokens=_env("MEMORY_CHUNK_TOKENS", s, 512),
            chunk_overlap=_env("MEMORY_CHUNK_OVERLAP", s, 64),
            key_alias=_env("MEMORY_KEY_ALIAS", s, "memory-engine"),
            key_max_parallel=_env("MEMORY_KEY_MAX_PARALLEL", s, 2),
            key_rpm=_env("MEMORY_KEY_RPM", s, 60),
            recall_max_facts=_env("MEMORY_RECALL_MAX_FACTS", s, 24),
            recall_max_tokens=_env("MEMORY_RECALL_MAX_TOKENS", s, 1200),
            recall_threshold=_env("MEMORY_RECALL_THRESHOLD", s, 0.002),
            recall_retrieve_top_k=_env("MEMORY_RECALL_RETRIEVE_TOP_K", s, 64),
            request_timeout_s=_env("MEMORY_REQUEST_TIMEOUT_S", s, 900.0),
            write_path_enabled=_env("MEMORY_WRITE_PATH_ENABLED", s, True),
            queue_db=_env("MEMORY_QUEUE_DB", s, str(REPO_ROOT / "memory" / "queue.db")),
            queue_max=_env("MEMORY_QUEUE_MAX", s, 2000),
            queue_user_reserve=_env("MEMORY_QUEUE_USER_RESERVE", s, 32),
            queue_reserve_overflow=_env("MEMORY_QUEUE_RESERVE_OVERFLOW", s, 400),
            idle_seconds=_env("MEMORY_IDLE_SECONDS", s, 120),
            voice_defer_seconds=_env("MEMORY_VOICE_DEFER_SECONDS", s, 900),
            worker_enabled=_env("MEMORY_WORKER_ENABLED", s, True),
            worker_batch=_env("MEMORY_WORKER_BATCH", s, 4),
            worker_tick_seconds=_env("MEMORY_WORKER_TICK_SECONDS", s, 2.0),
            extraction_model=_env("MEMORY_EXTRACTION_MODEL", s, "extraction"),
            adjudication_model=_env("MEMORY_ADJUDICATION_MODEL", s, "primary"),
            min_confidence=_env("MEMORY_MIN_CONFIDENCE", s, 0.6),
            adjudicate_below=_env("MEMORY_ADJUDICATE_BELOW", s, 0.8),
            dedup_cosine=_env("MEMORY_DEDUP_COSINE", s, 0.92),
            adjudication_retry_seconds=_env("MEMORY_ADJUDICATION_RETRY_SECONDS", s, 300),
            extraction_max_tokens=_env("MEMORY_EXTRACTION_MAX_TOKENS", s, 1024),
            adjudication_max_tokens=_env("MEMORY_ADJUDICATION_MAX_TOKENS", s, 256),
            adjudication_max_tokens_per_item=_env(
                "MEMORY_ADJUDICATION_MAX_TOKENS_PER_ITEM", s, 64
            ),
            open_facts_in_prompt=_env("MEMORY_OPEN_FACTS_IN_PROMPT", s, 50),
            extraction_timeout_s=_env("MEMORY_EXTRACTION_TIMEOUT_S", s, 180.0),
            adjudication_timeout_s=_env("MEMORY_ADJUDICATION_TIMEOUT_S", s, 600.0),
            directive_enabled=_env("MEMORY_DIRECTIVE_ENABLED", s, True),
            directive_doc_chars=_env("MEMORY_DIRECTIVE_DOC_CHARS", s, 48000),
            directive_max_facts=_env("MEMORY_DIRECTIVE_MAX_FACTS", s, 12),
            directive_max_tokens=_env("MEMORY_DIRECTIVE_MAX_TOKENS", s, 2048),
            directive_overflow=_env("MEMORY_DIRECTIVE_OVERFLOW", s, 200),
            retract_cosine=_env("MEMORY_RETRACT_COSINE", s, 0.80),
            retract_max=_env("MEMORY_RETRACT_MAX", s, 12),
            timezone=_env("MEMORY_TIMEZONE", s, ""),
            collection_episodes=_env("QDRANT_COLLECTION_EPISODES", s, "feiwa_episodes"),
            episodes_enabled=_env("MEMORY_EPISODES_ENABLED", s, True),
            episode_max_turns=_env("MEMORY_EPISODE_MAX_TURNS", s, 40),
            episode_max_chars=_env("MEMORY_EPISODE_MAX_CHARS", s, 12000),
            episode_assistant_chars=_env("MEMORY_EPISODE_ASSISTANT_CHARS", s, 900),
            episode_min_chars=_env("MEMORY_EPISODE_MIN_CHARS", s, 40),
            episode_max_tokens=_env("MEMORY_EPISODE_MAX_TOKENS", s, 700),
            episode_backfill_max_chats=_env("MEMORY_EPISODE_BACKFILL_MAX_CHATS", s, 12),
            episode_recall_scan=_env("MEMORY_EPISODE_RECALL_SCAN", s, 64),
            qualifier_bound=_env("MEMORY_QUALIFIER_BOUND", s, True),
            directive_once=_env("MEMORY_DIRECTIVE_ONCE", s, True),
            predicate_family=_env("MEMORY_PREDICATE_FAMILY", s, True),
            statement_user_words=_env("MEMORY_STATEMENT_USER_WORDS", s, True),
            directive_complete=_env("MEMORY_DIRECTIVE_COMPLETE", s, True),
            extraction_salvage=_env("MEMORY_EXTRACTION_SALVAGE", s, True),
            recall_profile_pin=_env("MEMORY_RECALL_PROFILE_PIN", s, True),
            works_on_project=_env("MEMORY_WORKS_ON_PROJECT", s, True),
            recall_pet_pin=_env("MEMORY_RECALL_PET_PIN", s, True),
            works_at_workspace=_env("MEMORY_WORKS_AT_WORKSPACE", s, True),
            directive_model=_env("MEMORY_DIRECTIVE_MODEL", s, True),
            carried_fact=_env("MEMORY_CARRIED_FACT", s, True),
            storable_check=_env("MEMORY_STORABLE_CHECK", s, False),
            faithful_check=_env("MEMORY_FAITHFUL_CHECK", s, True),
            reported_speech_guard=_env("MEMORY_REPORTED_SPEECH_GUARD", s, True),
            embedding_model=_env("EMBEDDING_MODEL", s, "Qwen/Qwen3-Embedding-0.6B"),
            encoders_model_dir=_env(
                "ENCODERS_MODEL_DIR", s, str(REPO_ROOT / "models" / "encoders")
            ),
        )

    def public(self) -> dict:
        """What /health may show. No secrets are in this dataclass, but the rule
        is stated here so it survives someone adding one."""
        return {
            "port": self.port,
            "collection_docs": self.collection_docs,
            "collection_memory": self.collection_memory,
            "embedding_dim": self.embedding_dim,
            "embedding_model": self.embedding_model,
            "max_generation_calls": self.max_generation_calls,
            "max_hops": self.max_hops,
            "retrieve_top_k": self.retrieve_top_k,
            "rerank_top_n": self.rerank_top_n,
            "hop_score_threshold": self.hop_score_threshold,
            # recall — the per-turn injection budget for ordinary chats
            "recall_max_facts": self.recall_max_facts,
            "recall_max_tokens": self.recall_max_tokens,
            "recall_threshold": self.recall_threshold,
            "recall_retrieve_top_k": self.recall_retrieve_top_k,
            "synth_max_tokens": self.synth_max_tokens,
            "hop_max_tokens": self.hop_max_tokens,
            "chunk_tokens": self.chunk_tokens,
            "chunk_overlap": self.chunk_overlap,
            "generation_model": self.generation_model,
            "qdrant_url": self.qdrant_url,
            "encoders_url": self.encoders_url,
            "gateway_url": self.gateway_url,
            "services_env_file": self.services_env_file,
            # write path. The live state, the queue counts and the
            # counters are under /health's `write_path` key; these are the
            # configured values that produced them.
            "write_path_enabled": self.write_path_enabled,
            "queue_db": self.queue_db,
            "queue_max": self.queue_max,
            "queue_user_reserve": self.queue_user_reserve,
            "queue_reserve_overflow": self.queue_reserve_overflow,
            "idle_seconds": self.idle_seconds,
            "voice_defer_seconds": self.voice_defer_seconds,
            "worker_enabled": self.worker_enabled,
            "worker_batch": self.worker_batch,
            "worker_tick_seconds": self.worker_tick_seconds,
            "extraction_model": self.extraction_model,
            "adjudication_model": self.adjudication_model,
            "min_confidence": self.min_confidence,
            "adjudicate_below": self.adjudicate_below,
            "dedup_cosine": self.dedup_cosine,
            "adjudication_retry_seconds": self.adjudication_retry_seconds,
            "extraction_max_tokens": self.extraction_max_tokens,
            "adjudication_max_tokens": self.adjudication_max_tokens,
            "adjudication_max_tokens_per_item": self.adjudication_max_tokens_per_item,
            "open_facts_in_prompt": self.open_facts_in_prompt,
            "directive_enabled": self.directive_enabled,
            "directive_doc_chars": self.directive_doc_chars,
            "directive_max_facts": self.directive_max_facts,
            "directive_max_tokens": self.directive_max_tokens,
            "directive_overflow": self.directive_overflow,
            "retract_cosine": self.retract_cosine,
            "retract_max": self.retract_max,
            "collection_episodes": self.collection_episodes,
            "episodes_enabled": self.episodes_enabled,
            "episode_max_turns": self.episode_max_turns,
            "episode_max_chars": self.episode_max_chars,
            "episode_min_chars": self.episode_min_chars,
            "episode_backfill_max_chats": self.episode_backfill_max_chats,
            "episode_recall_scan": self.episode_recall_scan,
            "qualifier_bound": self.qualifier_bound,
            "directive_once": self.directive_once,
            "predicate_family": self.predicate_family,
            "statement_user_words": self.statement_user_words,
            "directive_complete": self.directive_complete,
            "extraction_salvage": self.extraction_salvage,
            "recall_profile_pin": self.recall_profile_pin,
            "works_on_project": self.works_on_project,
            "recall_pet_pin": self.recall_pet_pin,
            "works_at_workspace": self.works_at_workspace,
            "directive_model": self.directive_model,
            "carried_fact": self.carried_fact,
            "storable_check": self.storable_check,
            "faithful_check": self.faithful_check,
            "reported_speech_guard": self.reported_speech_guard,
        }


def write_env_value(name: str, value: str, path: Path = ENV_FILE, comment: str = "") -> str:
    """Persist one KEY=value into box2/.env **preserving every other byte**.

    The file holds the gateway master key, the WebUI secret and the admin
    credentials; a rewrite that reformats it is a rewrite that can lose one. So:
    read the raw text, replace the single line if the key is already there, append
    otherwise, keep the file's own newline convention, and swap it in with
    os.replace so a crash mid-write cannot truncate it.

    Returns 'replaced' or 'appended'. Never logs `value`.
    """
    import re
    import tempfile

    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    nl = "\r\n" if "\r\n" in text else "\n"
    pattern = re.compile(rf"^{re.escape(name)}=.*$", re.MULTILINE)
    if pattern.search(text):
        new_text = pattern.sub(f"{name}={value}", text, count=1)
        action = "replaced"
    else:
        block = ""
        if text and not text.endswith(("\n", "\r")):
            block += nl
        block += nl
        if comment:
            for line in comment.strip().splitlines():
                block += f"# {line.strip()}{nl}"
        block += f"{name}={value}{nl}"
        new_text = text + block
        action = "appended"

    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".env.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(new_text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return action
