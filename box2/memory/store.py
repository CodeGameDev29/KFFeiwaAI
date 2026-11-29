"""Qdrant access for the memory engine: the two real collections and the one
filter shape the whole temporal design rests on.

Two collections, both 1024-dim cosine (Qwen3-Embedding-0.6B, `EMBEDDING_DIM`):


**"What was true at time t" is one filter** (the design review):

    must   = [ scope, valid_from <= t ]
    should = [ valid_to IS NULL, valid_to > t ]     # exactly one can match

and the trap the design review flags is real: Qdrant distinguishes a payload key
whose value is explicitly `null` from a key that is *absent*. `is_null` matches
the first; an omitted key needs `is_empty`. Every writer in this module therefore
writes `valid_to: null` and `user_id: null` **explicitly** — never by omission —
and `filters.py`-style helpers below emit `is_null` **and** `is_empty` in the same
`should`, so a point written by some future writer that forgets the rule is still
found. test_40_memory_read.py::test_temporal_query asserts both spellings.

"""
from __future__ import annotations

import httpx


class QdrantError(RuntimeError):
    pass


# Payload indexes per collection: (field, schema). `keyword` for exact-match
# scoping, `datetime` for the validity interval, `bool` for the retraction flag.
DOC_INDEXES = (
    ("doc_id", "keyword"),
    ("user_id", "keyword"),
    ("source", "keyword"),
    ("valid_from", "datetime"),
    ("valid_to", "datetime"),
)
MEMORY_INDEXES = (
    ("user_id", "keyword"),
    ("subject", "keyword"),
    ("predicate", "keyword"),
    ("valid_from", "datetime"),
    ("valid_to", "datetime"),
    ("retracted", "bool"),
    ("kind", "keyword"),
    ("chat_id", "keyword"),
    ("fact_ids", "keyword"),
)

# A verbatim user sentence, stored beside the facts it produced. It is a QUOTE and
# not a claim: it never supersedes anything, it is never adjudicated, and nothing
# keys supersession on it (it carries no subject and no predicate at all).
UTTERANCE_KIND = "utterance"

EPISODE_KIND = "episode"
EPISODE_INDEXES = (
    ("user_id", "keyword"),
    ("chat_id", "keyword"),
    ("kind", "keyword"),
    ("valid_from", "datetime"),
    ("valid_to", "datetime"),
    ("ended", "datetime"),
)


class Store:
    def __init__(self, cfg, client: httpx.AsyncClient):
        self.cfg = cfg
        self.http = client

    # ------------------------------------------------------------------ REST

    async def _call(self, method: str, path: str, payload=None, timeout=None):
        r = await self.http.request(
            method,
            f"{self.cfg.qdrant_url}{path}",
            json=payload,
            timeout=timeout or self.cfg.qdrant_timeout_s,
        )
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text}
        if r.status_code >= 400:
            raise QdrantError(f"{method} {path} -> HTTP {r.status_code}: {body}")
        return body

    async def ready(self) -> bool:
        try:
            r = await self.http.get(f"{self.cfg.qdrant_url}/readyz", timeout=5)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def collections(self) -> list[str]:
        body = await self._call("GET", "/collections")
        return [c["name"] for c in body["result"]["collections"]]

    async def collection_info(self, name: str) -> dict | None:
        try:
            body = await self._call("GET", f"/collections/{name}")
        except QdrantError:
            return None
        res = body.get("result", {})
        vectors = (
            res.get("config", {}).get("params", {}).get("vectors", {}) or {}
        )
        return {
            "name": name,
            "points_count": res.get("points_count"),
            "vector_size": vectors.get("size"),
            "distance": vectors.get("distance"),
            "indexed_fields": sorted((res.get("payload_schema") or {}).keys()),
        }

    async def ensure_collection(self, name: str, indexes) -> str:
        """Create the collection and its payload indexes if absent. Idempotent —
        an existing collection is left exactly as it is (this runs at every
        startup, and the collections hold the one thing on this box that cannot
        be rebuilt from source)."""
        existing = await self.collections()
        created = False
        if name not in existing:
            await self._call(
                "PUT",
                f"/collections/{name}",
                {"vectors": {"size": self.cfg.embedding_dim, "distance": "Cosine"}},
            )
            created = True
        for field_name, schema in indexes:
            try:
                await self._call(
                    "PUT",
                    f"/collections/{name}/index?wait=true",
                    {"field_name": field_name, "field_schema": schema},
                )
            except QdrantError:
                # Already indexed with the same schema is a no-op for us; a
                # conflicting schema surfaces at query time with a clear message.
                pass
        return "created" if created else "present"

    async def upsert(self, name: str, points: list[dict]):
        return await self._call(
            "PUT", f"/collections/{name}/points?wait=true", {"points": points}
        )

    async def set_payload(self, name: str, point_ids: list, payload: dict):
        return await self._call(
            "POST",
            f"/collections/{name}/points/payload?wait=true",
            {"payload": payload, "points": point_ids},
        )

    async def delete_by_filter(self, name: str, flt: dict):
        return await self._call(
            "POST", f"/collections/{name}/points/delete?wait=true", {"filter": flt}
        )

    async def search(self, name: str, vector, limit: int, flt: dict | None = None):
        payload = {"query": vector, "limit": limit, "with_payload": True}
        if flt:
            payload["filter"] = flt
        body = await self._call("POST", f"/collections/{name}/points/query", payload)
        return body["result"]["points"]

    async def scroll(self, name: str, flt: dict | None = None, limit: int = 256,
                     offset=None):
        payload = {"limit": limit, "with_payload": True, "with_vector": False}
        if flt:
            payload["filter"] = flt
        if offset is not None:
            payload["offset"] = offset
        body = await self._call("POST", f"/collections/{name}/points/scroll", payload)
        return body["result"]["points"]

    async def scroll_page(self, name: str, flt: dict | None = None,
                          limit: int = 256, offset=None) -> tuple[list, object]:
        """One page AND the cursor to the next — `(points, next_page_offset)`.

        """
        payload = {"limit": limit, "with_payload": True, "with_vector": False}
        if flt:
            payload["filter"] = flt
        if offset is not None:
            payload["offset"] = offset
        body = await self._call("POST", f"/collections/{name}/points/scroll", payload)
        result = body["result"]
        return result["points"], result.get("next_page_offset")

    async def scroll_all(self, name: str, flt: dict | None = None,
                         limit: int = 256, max_points: int = 8192) -> list:
        """Every point matching the filter, following `next_page_offset`.

        Bounded twice — `max_points` and a page ceiling — because an unbounded
        scroll on the read path is how one user's query stalls the engine. When the
        ceiling is hit the caller gets what there was; that is the same answer the
        single-page version gave, only with more of it."""
        points: list = []
        offset = None
        for _ in range(max(1, (max_points + limit - 1) // limit)):
            page, offset = await self.scroll_page(name, flt, limit=limit,
                                                  offset=offset)
            points.extend(page)
            if offset is None or len(points) >= max_points:
                break
        return points[:max_points]

    async def get(self, name: str, point_id):
        try:
            body = await self._call("GET", f"/collections/{name}/points/{point_id}")
        except QdrantError:
            return None
        return body.get("result")


# ---------------------------------------------------------------- filters


def _null_or(field_name: str, *conditions) -> dict:
    """`field IS NULL` (both spellings) OR any of `conditions`.

    `is_null` is the documented match for a key present with a null value and
    `is_empty` for an absent key; emitting both costs nothing and removes a whole
    class of silent disappearance — a current fact whose writer omitted
    `valid_to` would otherwise vanish from every temporal query."""
    return {
        "should": [
            {"is_null": {"key": field_name}},
            {"is_empty": {"key": field_name}},
            *conditions,
        ]
    }


def valid_at(t: str) -> list[dict]:
    """The validity-interval clauses of the design review, as a list of
    conditions to splice into a `must`: valid_from <= t AND (valid_to IS NULL OR
    valid_to > t)."""
    return [
        {"key": "valid_from", "range": {"lte": t}},
        _null_or("valid_to", {"key": "valid_to", "range": {"gt": t}}),
    ]


def docs_filter(user_id: str, t: str) -> dict:
    return {
        "must": [
            _null_or("user_id", {"key": "user_id", "match": {"value": user_id}}),
            *valid_at(t),
        ]
    }


def _not_utterance() -> dict:
    """The clause that leaves verbatim utterances out of a query.

    `match` does NOT match an absent key, which is what makes this safe on a
    store written before the `kind` split: every fact committed before `kind` existed has
    no such key, so it can never satisfy this condition and is never excluded.
    (The inverse spelling — `must: kind == "fact"` — would have hidden every
    point in the collection. Same trap as `is_null` vs `is_empty` above.)"""
    return {"key": "kind", "match": {"value": UTTERANCE_KIND}}


def memory_filter(user_id: str, t: str, subject: str | None = None,
                  predicate: str | None = None, *, utterances: bool = True) -> dict:
    """Per-user scoping for facts: **only** the user's own. There is no shared
    memory — a fact about user A is not evidence for user B's question.

    `utterances=False` excludes the verbatim quotes. The default INCLUDES them,
    because the two callers that read this filter for retrieval — `kb`
    (`graph.retrieve`) and the near-match dedup — differ: `kb` must be able to
    answer from the user's own sentence, while anything that treats a
    point as a CLAIM must not see one. Each caller says which it is."""
    must = [{"key": "user_id", "match": {"value": user_id}}, *valid_at(t)]
    if subject:
        must.append({"key": "subject", "match": {"value": subject}})
    if predicate:
        must.append({"key": "predicate", "match": {"value": predicate}})
    flt: dict = {"must": must}
    if not utterances:
        flt["must_not"] = [_not_utterance()]
    return flt


def current_facts_filter(user_id: str, t: str, *, utterances: bool = True) -> dict:
    """Everything CURRENTLY true for one user: the open interval, already started.

    This is `memory_filter` minus the `valid_to > t` branch, and the difference is
    deliberate. `memory_filter` answers "what was true at t" and must therefore
    return closed intervals that contained t; **recall** (`recall.py`) injects
    facts into a live chat, where a closed interval is by definition something the
    user has since corrected. So: `valid_to IS NULL` only.

    That also excludes retractions for free — `retract_fact` closes `valid_to` at
    the moment of the retraction, so a retracted fact can never satisfy this
    filter and no explicit `retracted: false` clause is needed (one would be
    worse: `match` does not match an absent key, so it would hide every point
    written before that flag existed).

    `valid_from <= t` is kept: a back-dated or future-dated correction is real
    (facts.py writes both), and a fact that has not started yet is not something
    to tell the model about.

    """
    flt: dict = {
        "must": [
            {"key": "user_id", "match": {"value": user_id}},
            {"key": "valid_from", "range": {"lte": t}},
            _null_or("valid_to"),
        ]
    }
    if not utterances:
        flt["must_not"] = [_not_utterance()]
    return flt


def episodes_filter(user_id: str, *, chat_id: str | None = None,
                    exclude_chat_id: str | None = None, current: bool = True) -> dict:
    """This user's CURRENT episodes: `valid_to` open, one chat's
    when `chat_id` is given, every chat but `exclude_chat_id` otherwise - the
    chat a turn is being answered in is never recalled into itself.

    `current=False` is every episode the chat ever had, closed ones too:
    the backfill's "has this chat been written?" - a chat whose episode a FORGET
    closed has been, and must never be written again from the queue."""
    flt: dict = {
        "must": [
            {"key": "user_id", "match": {"value": user_id}},
            {"key": "kind", "match": {"value": EPISODE_KIND}},
        ]
    }
    if current:
        flt["must"].append(_null_or("valid_to"))
    if chat_id:
        flt["must"].append({"key": "chat_id", "match": {"value": chat_id}})
    if exclude_chat_id:
        flt["must_not"] = [{"key": "chat_id", "match": {"value": exclude_chat_id}}]
    return flt


def utterance_filter(user_id: str, chat_id: str,
                     source_turn_id: str | None = None) -> dict:
    """Every utterance stored for one chat of one user — the dedup pool.

    Deliberately NOT restricted to open intervals: a quote that was closed
    because the user deleted the fact it produced must still be FOUND here, or
    the next extraction of the same turn would write it again and silently undo
    the deletion (the same reasoning as `writer._was_retracted`).


    `source_turn_id` is still accepted so an older caller does not break; it
    narrows nothing, because the point of this filter is to look wider.

    """
    must = [
        {"key": "user_id", "match": {"value": user_id}},
        {"key": "kind", "match": {"value": UTTERANCE_KIND}},
    ]
    if not str(chat_id or "").startswith("unsaved:"):
        must.insert(1, {"key": "chat_id", "match": {"value": chat_id}})
    return {"must": must}


def utterances_of_fact_filter(user_id: str, fact_id: str) -> dict:
    """Every utterance that lists this fact in its `fact_ids`. Qdrant's keyword
    `match` on an array payload matches when ANY element equals the value, which
    is what the retraction cascade needs (main.py::retract_fact)."""
    return {
        "must": [
            {"key": "user_id", "match": {"value": user_id}},
            {"key": "kind", "match": {"value": UTTERANCE_KIND}},
            {"key": "fact_ids", "match": {"value": str(fact_id)}},
        ]
    }


def open_facts_filter(user_id: str, subject: str, predicate: str) -> dict:
    """Every currently-open fact for one (user, subject, predicate) — the set a
    new assertion supersedes.

    No utterance can satisfy this: a quote carries neither key, and `match` does
    not match an absent one. That is by design — a quote is not a claim and
    cannot be superseded by one."""
    return {
        "must": [
            {"key": "user_id", "match": {"value": user_id}},
            {"key": "subject", "match": {"value": subject}},
            {"key": "predicate", "match": {"value": predicate}},
            _null_or("valid_to"),
        ]
    }
