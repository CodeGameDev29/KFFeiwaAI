"""The read path, as a LangGraph StateGraph.

    parse_query -> retrieve -> rerank -> decide_hop --(hop)--> retrieve
                                              |
                                              +--(enough)--> synthesize -> respond

Six nodes, and the shape is the architecture's, not an invention:


**Every generation call goes through the gateway on the dedicated virtual key and
is counted** (`clients.QueryBudget`, ceiling `MEMORY_MAX_GENERATION_CALLS` = 15).
The architecture sizes a memory query at 5-15 calls and the design review
does the arithmetic: fifteen calls at ~300 output tokens would hold Box 1's decode, on its own,
for a long time. The budget is the difference between a slow
query and an outage for everyone else on the box.
"""
from __future__ import annotations

import calendar
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

try:  # started as `uvicorn memory.main:app --app-dir box2` (run_memory.ps1)
    from memory import store as store_mod
    from memory.clients import GenerationBudgetExceeded, QueryBudget
except ImportError:  # started from inside box2/memory
    import store as store_mod
    from clients import GenerationBudgetExceeded, QueryBudget

log = logging.getLogger("feiwa.memory.graph")

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})

_ISO = re.compile(
    r"\b(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?\s*Z?\b"
)
_MONTH_DAY_YEAR = re.compile(
    r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b"
)
_DAY_MONTH_YEAR = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b"
)
_MONTH_YEAR = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{4})\b")
_CUED_YEAR = re.compile(r"\b(?:in|during|of|for|back in)\s+(\d{4})\b", re.IGNORECASE)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso(y, mo, d, h=23, mi=59, s=59) -> str:
    return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}Z"


def parse_as_of(text: str) -> tuple[str | None, str | None]:
    """Find an explicit temporal clause and return (RFC3339 instant, the phrase).

    A named *period* resolves to its **last instant** — "in August 2026" means the
    state of the world at the end of August, and a bare date means the end of that
    day. That choice matters because `valid_from <= t`: resolving to the first
    instant would miss a fact that became true during the period the user named.
    A full timestamp is taken literally.
    """
    m = _ISO.search(text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m.group(4) is not None:
            return (
                _iso(y, mo, d, int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)),
                m.group(0).strip(),
            )
        return _iso(y, mo, d), m.group(0).strip()

    for rx, order in ((_MONTH_DAY_YEAR, "mdy"), (_DAY_MONTH_YEAR, "dmy")):
        for m in rx.finditer(text):
            name = (m.group(1) if order == "mdy" else m.group(2)).lower().rstrip(".")
            day = int(m.group(2) if order == "mdy" else m.group(1))
            year = int(m.group(3))
            if name in MONTHS and 1 <= day <= 31:
                return _iso(year, MONTHS[name], day), m.group(0).strip()

    for m in _MONTH_YEAR.finditer(text):
        name = m.group(1).lower().rstrip(".")
        if name in MONTHS:
            year, mo = int(m.group(2)), MONTHS[name]
            return _iso(year, mo, calendar.monthrange(year, mo)[1]), m.group(0).strip()

    m = _CUED_YEAR.search(text)
    if m:
        return _iso(int(m.group(1)), 12, 31), m.group(0).strip()
    return None, None


class State(TypedDict, total=False):
    query: str
    user_id: str
    as_of: str
    as_of_phrase: str | None
    as_of_explicit: bool
    sub_query: str
    sub_queries: list[str]
    hops: int
    candidates: list[dict]
    evidence: list[dict]
    answer: str
    citations: list[dict]
    generation_model: str | None
    budget: Any
    trace: list[dict]
    timings: dict
    error: str | None


class MemoryGraph:
    def __init__(self, cfg, store, encoders, gateway):
        self.cfg = cfg
        self.store = store
        self.encoders = encoders
        self.gateway = gateway
        self.app = self._build()

    # ------------------------------------------------------------------ nodes

    async def parse_query(self, state: State) -> State:
        t0 = time.time()
        as_of, phrase = parse_as_of(state["query"])
        explicit = as_of is not None
        as_of = state.get("as_of") or as_of or now_iso()
        trace = {
            "node": "parse_query",
            "ms": round((time.time() - t0) * 1000, 1),
            "as_of": as_of,
            "temporal_clause": phrase,
            "explicit": explicit,
        }
        return {
            "as_of": as_of,
            "as_of_phrase": phrase,
            "as_of_explicit": explicit,
            "sub_query": state["query"],
            "sub_queries": [state["query"]],
            "hops": 0,
            "candidates": [],
            "trace": [*state.get("trace", []), trace],
        }

    async def retrieve(self, state: State) -> State:
        t0 = time.time()
        cfg = self.cfg
        query = state.get("sub_query") or state["query"]
        user_id, as_of = state["user_id"], state["as_of"]

        (vector,) = await self.encoders.embed([query], input_type="query")
        t_embed = time.time()

        docs = await self.store.search(
            cfg.collection_docs, vector, cfg.retrieve_top_k,
            store_mod.docs_filter(user_id, as_of),
        )
        facts = await self.store.search(
            cfg.collection_memory, vector, cfg.retrieve_top_k,
            store_mod.memory_filter(user_id, as_of),
        )
        t_search = time.time()

        candidates = list(state.get("candidates", []))
        seen = {(c["collection"], c["id"]) for c in candidates}
        for kind, rows in (("document", docs), ("fact", facts)):
            coll = cfg.collection_docs if kind == "document" else cfg.collection_memory
            for row in rows:
                key = (coll, row["id"])
                if key in seen:
                    continue
                seen.add(key)
                p = row.get("payload") or {}
                text = p.get("text") or p.get("statement") or ""
                candidates.append(
                    {
                        "collection": coll,
                        "kind": kind,
                        "id": row["id"],
                        "vector_score": round(row.get("score", 0.0), 6),
                        "text": text,
                        "title": p.get("title")
                        or (f"{p.get('subject','')} {p.get('predicate','')}".strip() or None),
                        "doc_id": p.get("doc_id"),
                        "chunk_index": p.get("chunk_index"),
                        "source": p.get("source"),
                        "memory_kind": p.get("kind"),
                        "user_id": p.get("user_id"),
                        "valid_from": p.get("valid_from"),
                        "valid_to": p.get("valid_to"),
                        "hop": state.get("hops", 0),
                    }
                )

        timings = dict(state.get("timings", {}))
        timings["embed_ms"] = round(
            timings.get("embed_ms", 0) + (t_embed - t0) * 1000, 1
        )
        timings["search_ms"] = round(
            timings.get("search_ms", 0) + (t_search - t_embed) * 1000, 1
        )
        trace = {
            "node": "retrieve",
            "ms": round((time.time() - t0) * 1000, 1),
            "query": query,
            "hop": state.get("hops", 0),
            "docs": len(docs),
            "facts": len(facts),
            "candidates": len(candidates),
            "as_of": as_of,
        }
        return {
            "candidates": candidates,
            "timings": timings,
            "trace": [*state.get("trace", []), trace],
        }

    async def rerank(self, state: State) -> State:
        t0 = time.time()
        candidates = state.get("candidates", [])
        if not candidates:
            trace = {"node": "rerank", "ms": 0.0, "kept": 0, "top_score": None,
                     "note": "no candidates — the store has nothing in scope for this user"}
            return {"evidence": [], "trace": [*state.get("trace", []), trace]}

        results = await self.encoders.rerank(
            state["query"], [c["text"] for c in candidates], top_n=self.cfg.rerank_top_n
        )
        evidence = []
        for row in results[: self.cfg.rerank_top_n]:
            item = dict(candidates[row["index"]])
            item["rerank_score"] = round(row["relevance_score"], 6)
            evidence.append(item)

        timings = dict(state.get("timings", {}))
        timings["rerank_ms"] = round(
            timings.get("rerank_ms", 0) + (time.time() - t0) * 1000, 1
        )
        trace = {
            "node": "rerank",
            "ms": round((time.time() - t0) * 1000, 1),
            "scored": len(candidates),
            "kept": len(evidence),
            "top_score": evidence[0]["rerank_score"] if evidence else None,
        }
        return {
            "evidence": evidence,
            "timings": timings,
            "trace": [*state.get("trace", []), trace],
        }

    async def decide_hop(self, state: State) -> State:
        """Bounded, and it pays for itself or it does not happen."""
        t0 = time.time()
        evidence = state.get("evidence", [])
        budget: QueryBudget = state["budget"]
        hops = state.get("hops", 0)
        top = evidence[0]["rerank_score"] if evidence else 0.0

        reason = None
        if not evidence:
            reason = "no evidence in scope — a hop cannot conjure any"
        elif top >= self.cfg.hop_score_threshold:
            reason = f"top evidence scores {top:.4f} >= {self.cfg.hop_score_threshold}"
        elif hops >= self.cfg.max_hops:
            reason = f"hop ceiling reached ({hops}/{self.cfg.max_hops})"
        elif budget.used + 2 > budget.limit:
            # +2: the hop itself plus the synthesis call that must still fit.
            reason = (
                f"generation budget nearly spent ({budget.used}/{budget.limit}) — "
                "synthesis is reserved"
            )
        if reason:
            trace = {"node": "decide_hop", "ms": round((time.time() - t0) * 1000, 1),
                     "hop": False, "hops_so_far": hops, "top_score": top, "why": reason}
            return {"trace": [*state.get("trace", []), trace]}

        seen = "\n".join(
            f"- {e.get('title') or e['kind']}: {e['text'][:160]}" for e in evidence[:5]
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You expand a knowledge-base search. The retrieved evidence does "
                    "not answer the question yet. Reply with ONE short search query "
                    "(under 15 words) for the missing piece, and nothing else: no "
                    "explanation, no quotes, no prefix."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {state['query']}\n\nEvidence retrieved so far:\n{seen}\n\n"
                    "Next search query:"
                ),
            },
        ]
        try:
            out = await self.gateway.chat(
                messages, max_tokens=self.cfg.hop_max_tokens, user=state["user_id"],
                node="decide_hop", budget=budget,
            )
        except GenerationBudgetExceeded as exc:
            trace = {"node": "decide_hop", "ms": round((time.time() - t0) * 1000, 1),
                     "hop": False, "why": str(exc)}
            return {"trace": [*state.get("trace", []), trace]}
        except Exception as exc:  # a dead backend must not lose the retrieval
            log.warning("hop generation failed, answering from what we have: %s", exc)
            trace = {"node": "decide_hop", "ms": round((time.time() - t0) * 1000, 1),
                     "hop": False, "why": f"hop call failed: {type(exc).__name__}"}
            return {"trace": [*state.get("trace", []), trace]}

        sub = (out["content"] or "").strip().strip('"').splitlines()[0][:200]
        if not sub:
            trace = {"node": "decide_hop", "ms": round((time.time() - t0) * 1000, 1),
                     "hop": False, "why": "model returned an empty sub-query"}
            return {"trace": [*state.get("trace", []), trace]}
        if sub.lower() in {q.lower() for q in state.get("sub_queries", [])}:
            trace = {"node": "decide_hop", "ms": round((time.time() - t0) * 1000, 1),
                     "hop": False, "sub_query": sub, "model": out["model"],
                     "why": "sub-query repeats one already searched"}
            return {"trace": [*state.get("trace", []), trace]}

        timings = dict(state.get("timings", {}))
        timings["generate_ms"] = round(
            timings.get("generate_ms", 0) + out["took_s"] * 1000, 1
        )
        trace = {
            "node": "decide_hop",
            "ms": round((time.time() - t0) * 1000, 1),
            "hop": True,
            "hops_so_far": hops + 1,
            "top_score": top,
            "sub_query": sub,
            "model": out["model"],
            "why": f"top evidence scores {top:.4f} < {self.cfg.hop_score_threshold}",
        }
        return {
            "hops": hops + 1,
            "sub_query": sub,
            "sub_queries": [*state.get("sub_queries", []), sub],
            "generation_model": out["model"],
            "timings": timings,
            "trace": [*state.get("trace", []), trace],
        }

    async def synthesize(self, state: State) -> State:
        t0 = time.time()
        evidence = state.get("evidence", [])
        budget: QueryBudget = state["budget"]
        blocks = []
        for n, e in enumerate(evidence, start=1):
            head = e.get("title") or (e.get("doc_id") or e["kind"])
            when = e.get("valid_from") or ""
            blocks.append(f"[{n}] {head}{(' (since ' + when + ')') if when else ''}\n{e['text']}")
        corpus = "\n\n".join(blocks) if blocks else "(no evidence retrieved)"

        system = (
            "You answer strictly from the numbered evidence below. Rules:\n"
            "1. Cite every claim with the bracketed number of the evidence it came "
            "from, like [1] or [2][3].\n"
            "2. If the evidence does not contain the answer, reply exactly: "
            "not in the knowledge base.\n"
            "3. Never use knowledge from outside the evidence and never guess.\n"
            f"4. The question is being asked as of {state['as_of']}; the evidence has "
            "already been filtered to what was true at that instant, so answer in "
            "those terms.\n"
            "5. Answer in at most three sentences."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Evidence:\n{corpus}\n\nQuestion: {state['query']}"},
        ]
        try:
            out = await self.gateway.chat(
                messages, max_tokens=self.cfg.synth_max_tokens, user=state["user_id"],
                node="synthesize", budget=budget,
            )
        except Exception as exc:
            detail = getattr(getattr(exc, "response", None), "text", "") or str(exc)
            log.error("synthesis generation failed: %s", detail[:500])
            trace = {"node": "synthesize", "ms": round((time.time() - t0) * 1000, 1),
                     "error": f"{type(exc).__name__}: {detail[:300]}"}
            return {
                "answer": "",
                "error": f"generation failed at the gateway: {type(exc).__name__}: {detail[:300]}",
                "trace": [*state.get("trace", []), trace],
            }

        timings = dict(state.get("timings", {}))
        timings["generate_ms"] = round(
            timings.get("generate_ms", 0) + out["took_s"] * 1000, 1
        )
        trace = {
            "node": "synthesize",
            "ms": round((time.time() - t0) * 1000, 1),
            "model": out["model"],
            "evidence": len(evidence),
            "finish_reason": out["finish_reason"],
            "max_tokens": self.cfg.synth_max_tokens,
        }
        return {
            "answer": out["content"],
            "generation_model": out["model"],
            "timings": timings,
            "trace": [*state.get("trace", []), trace],
        }

    async def respond(self, state: State) -> State:
        t0 = time.time()
        answer = state.get("answer", "")
        cited = {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)}
        citations = []
        for n, e in enumerate(state.get("evidence", []), start=1):
            citations.append(
                {
                    "n": n,
                    "cited": n in cited,
                    "kind": e["kind"],
                    "id": e["id"],
                    "doc_id": e.get("doc_id"),
                    "chunk_index": e.get("chunk_index"),
                    "title": e.get("title"),
                    "source": e.get("source"),
                    # "utterance" when this citation is the user's own sentence
                    # rather than the engine's reading of it. `kind`
                    # stays "document"/"fact" — the collection it came from.
                    "memory_kind": e.get("memory_kind"),
                    "user_id": e.get("user_id"),
                    "valid_from": e.get("valid_from"),
                    "valid_to": e.get("valid_to"),
                    "rerank_score": e.get("rerank_score"),
                    "vector_score": e.get("vector_score"),
                    "text": e["text"][:400],
                }
            )
        trace = {"node": "respond", "ms": round((time.time() - t0) * 1000, 1),
                 "citations": len(citations), "cited": len(cited)}
        return {"citations": citations, "trace": [*state.get("trace", []), trace]}

    # ------------------------------------------------------------------ wiring

    def _route(self, state: State) -> str:
        last = (state.get("trace") or [{}])[-1]
        return "retrieve" if last.get("hop") else "synthesize"

    def _build(self):
        g = StateGraph(State)
        g.add_node("parse_query", self.parse_query)
        g.add_node("retrieve", self.retrieve)
        g.add_node("rerank", self.rerank)
        g.add_node("decide_hop", self.decide_hop)
        g.add_node("synthesize", self.synthesize)
        g.add_node("respond", self.respond)
        g.set_entry_point("parse_query")
        g.add_edge("parse_query", "retrieve")
        g.add_edge("retrieve", "rerank")
        g.add_edge("rerank", "decide_hop")
        g.add_conditional_edges(
            "decide_hop", self._route,
            {"retrieve": "retrieve", "synthesize": "synthesize"},
        )
        g.add_edge("synthesize", "respond")
        g.add_edge("respond", END)
        return g.compile()

    # ------------------------------------------------------------------ run

    async def run(self, query: str, user_id: str, as_of: str | None = None) -> dict:
        budget = QueryBudget(self.cfg.max_generation_calls)
        t0 = time.time()
        state: State = {
            "query": query,
            "user_id": user_id,
            "budget": budget,
            "trace": [],
            "timings": {},
        }
        if as_of:
            state["as_of"] = as_of
        # Ceiling on graph steps as well as on generation calls: 4 nodes per hop
        # round plus parse/synthesize/respond, with slack.
        final = await self.app.ainvoke(
            state, config={"recursion_limit": 4 * (self.cfg.max_hops + 1) + 8}
        )
        total_ms = round((time.time() - t0) * 1000, 1)
        timings = dict(final.get("timings", {}))
        timings["total_ms"] = total_ms
        timings.setdefault("embed_ms", 0.0)
        timings.setdefault("search_ms", 0.0)
        timings.setdefault("rerank_ms", 0.0)
        timings.setdefault("generate_ms", 0.0)
        return {
            "answer": final.get("answer", ""),
            "citations": final.get("citations", []),
            "evidence": final.get("evidence", []),
            "trace": final.get("trace", []),
            "timings": timings,
            "as_of": final.get("as_of"),
            "as_of_phrase": final.get("as_of_phrase"),
            "as_of_explicit": final.get("as_of_explicit", False),
            "hops": final.get("hops", 0),
            "sub_queries": final.get("sub_queries", [query]),
            "generation_model": final.get("generation_model"),
            "generation_calls": budget.used,
            "generation_call_budget": budget.limit,
            "generation_call_detail": budget.calls,
            "usage": budget.usage(),
            "error": final.get("error"),
        }
