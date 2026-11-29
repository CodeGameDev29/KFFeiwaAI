"""Adjudication: the `primary` half of the hybrid write path.

The design review argues the split. *Proposal* — spotting that a sentence
contains a durable first-person fact — is shallow, and the 4B on 8100 does it
adequately. *Reconciliation* — deciding that "I moved to Westvale" supersedes a
stored "lives in Riverton" rather than contradicting it, and getting the direction
right — is the deep half and the one a 4B is weakest at. So only collisions and
low-confidence proposals escalate, and they escalate **batched**: one call, tight
`max_tokens`, a verdict and an id per item, tens of tokens rather than prose. Box
1's load is therefore proportional to *conflicts*, not to turns.

Three guards, all load-bearing, all from the design review:


       no bound on `why`, max_tokens 256   256 completion tokens, finish "length",
                                           26.4 s, 0 reasoning tokens, the JSON cut
                                           mid-string inside item 1's `why` — BOTH
                                           verdicts lost, although the first was
                                           complete and correct
       the bounded-`why` clause below      75 completion tokens, 7-8 s, both
                                           verdicts, parses with no repair

   Thinking was already off in both runs (`reasoning_content` empty): with nowhere
   to deliberate, the model deliberated *inside the `why` string* — 200 words of
   weighing alternatives — and ran out of budget before item 2. The fix is to say
   what `why` is for; guard 3 stays exactly as it was.

   A schema `maxLength` on `why` was measured too (100 chars) and is deliberately
   NOT used: vLLM does enforce it through the gateway, but the model, cut off
   mid-clause by the grammar, closed the array after the first item and never ruled
   on the second (46 completion tokens, finish "stop", one verdict for a two-item
   batch). A hard cap that silently costs verdicts is worse than a soft one that
   does not, and it would put adjudication at the mercy of the serving backend's
   JSON-schema support. What guarantees progress is client-side instead:
   `read_verdicts` repairs an unterminated answer and returns every verdict whose
   `id` and `verdict` are complete, `budget_for` sizes the completion budget by the
   number of items, and the writer settles what was ruled on and leaves the rest
   waiting. **A correct verdict is never discarded because its explanation was cut
   off** — but an item with no verdict is still never committed (guard 1).



It took when `/health` shows `config.adjudication_max_tokens_per_item: 64` and
`memory.log` stops repeating `adjudication answer unusable`.
`tests/test_51_adjudication.py` proves the code itself with no engine at all.
"""
from __future__ import annotations

import json

try:  # started as `uvicorn memory.main:app --app-dir box2` (run_memory.ps1)
    from memory.localtime import local_date
except ImportError:  # imported from inside box2/memory, or by path in a test
    try:
        from localtime import local_date
    except ImportError:  # pragma: no cover - neither layout is importable
        def local_date(iso, timezone=None, now=None):
            return str(iso or "")[:10]


VERDICTS = ("commit_new", "keep_old", "commit_both", "discard")

# The bound the prompt asks for, and the length the audit row keeps. `why` is never
# read by code — it is what `adjudications.last_error` shows a human — so a long one
# buys nothing and costs verdicts (guard 4).
MAX_WHY_WORDS = 12
WHY_CHARS_STORED = 200

VERDICT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "why": {"type": "string"},
                },
                "required": ["id", "verdict", "why"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You settle conflicts in a personal long-term memory store. Each item gives you what \
is already stored about a user and a newly proposed fact, with the user's own words \
it came from. Choose exactly one verdict per item:

  commit_new   the new fact REPLACES the stored one — the world changed, or the \
user corrected themselves. The stored fact stays as history with a closed interval.
  keep_old     the stored fact stands. The new one is wrong, vaguer, or already \
covered.
  commit_both  both are true at the same time — different facets, not a conflict \
(two employers, two languages, two children).
  discard      the new fact is not a durable fact about this user at all: a \
hypothetical, a question, something the assistant said, or noise.

When the item has no stored fact, you are only deciding whether the proposal is a \
durable fact the user asserted: commit_new to keep it, discard to drop it.

Prefer discard over a guess. A store of confidently wrong memories is worse than an \
empty one.

`why` is a LABEL for the audit log, not your reasoning: ONE clause, at most 12 \
words, no deliberation, no weighing of alternatives. Decide first, then write the \
short reason. Every item must get its verdict — an answer that runs long is CUT \
OFF and the verdicts in it are lost.

Answer with JSON only, no commentary:
{"verdicts":[{"id":1,"verdict":"commit_new","why":"user says they moved"}]}\
"""


def render_item(n: int, item: dict) -> str:
    cand = item["candidate"]
    existing = item.get("existing") or []
    lines = [f"ITEM {n}"]
    if existing:
        for e in existing:
            since = local_date(e.get("valid_from") or "")
            lines.append(
                f"  stored:   {e.get('subject')} {e.get('predicate')} {e.get('object')}"
                + (f" (since {since})" if since else "")
            )
    else:
        lines.append("  stored:   nothing about this")
    lines.append(
        f"  proposed: {cand['subject']} {cand['predicate']} {cand['object']} "
        f"(the proposer's confidence: {cand['confidence']:.2f})"
    )
    lines.append(f'  the user said: "{cand["quote"]}"')
    lines.append(f"  why this needs you: {item.get('reason')}")
    return "\n".join(lines)


def build_messages(items: list[dict]) -> list[dict]:
    body = "\n\n".join(render_item(i + 1, it) for i, it in enumerate(items))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{body}\n\nReturn one verdict for each of the {len(items)} items, "
                "by item number."
            ),
        },
    ]


def budget_for(n_items: int, floor: int, per_item: int) -> int:
    """Completion budget for a batch of `n_items`.

    """
    return max(int(floor), 64 + int(per_item) * max(1, int(n_items)))


def _loads(text: str):
    """`json.loads` or None. `strict=False` because a cut-off answer can leave a raw
    newline inside the string the repair just closed."""
    try:
        return json.loads(text, strict=False)
    except ValueError:
        return None


def repair_json(text: str) -> tuple[str, str | None]:
    """An answer that stops in mid-air -> (parsable JSON, what was repaired).

    Two repairs, tried in order, and neither of them invents anything:

    1. **Close what is open.** The answer was cut inside a string or inside a
       container, so the string is closed and then every container still open. This
       is the measured failure (guard 4): the cut lands inside item 1's `why` and
       the `id` and `verdict` above it are complete and correct, so closing gives
       back a real verdict with a shortened explanation.
    2. **Drop the unfinished item.** If (1) still does not parse — the cut landed on
       a key, a comma or a bare number, where closing a container would produce
       nonsense — everything up to the last COMPLETE object inside the verdicts
       array is kept and the array and object are closed. Zero complete objects
       means nothing is returned, not a guess.

    The verdict rows themselves are validated by `read_verdicts`; this function only
    makes the text parsable. Raises ValueError when there is nothing to repair."""
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON in the adjudication answer: {text[:200]!r}")
    stack: list[str] = []
    in_string = escaped = False
    last_item_end: int | None = None
    for i, ch in enumerate(text[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                return text[start:i + 1], None  # complete JSON: nothing to repair
            # An object that closed directly inside the verdicts array — the last
            # point the answer was known to be whole.
            if ch == "}" and len(stack) == 2:
                last_item_end = i + 1

    closed = ('"' if in_string else "") + "".join(
        "}" if opener == "{" else "]" for opener in reversed(stack)
    )
    candidate = text[start:] + closed
    if _loads(candidate) is not None:
        return candidate, (
            ("closed an open string and " if in_string else "closed ")
            + f"{len(stack)} open container(s)"
        )
    if last_item_end is not None:
        # The shape is fixed by VERDICT_JSON_SCHEMA: an object holding one array.
        candidate = text[start:last_item_end] + "]}"
        if _loads(candidate) is not None:
            return candidate, "dropped the verdict the answer stopped inside"
    raise ValueError(f"unterminated JSON in the adjudication answer: {text[:200]!r}")


def read_verdicts(content: str, expected: int) -> dict:
    """Read the answer LENIENTLY — the reader the write path uses.

    Returns `{"verdicts": {item number -> {verdict, why, truncated}}, "repaired":
    what was repaired or None, "missing": [item numbers with no usable verdict],
    "ignored": [(item number, what was wrong)]}`.

    """
    text = (content or "").strip()
    if not text:
        raise ValueError("the adjudicator returned an empty answer")
    body, repaired = _loads(text), None
    if not isinstance(body, dict):
        fixed, repaired = repair_json(text)
        body = _loads(fixed)
    if not isinstance(body, dict):
        raise ValueError(f"adjudication answer is not an object: {text[:200]!r}")
    rows = body.get("verdicts")
    if not isinstance(rows, list):
        raise ValueError(
            f"adjudication answer is not {{'verdicts': [...]}}: {text[:200]!r}"
        )

    out: dict[int, dict] = {}
    ignored: list[tuple] = []
    for position, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            ignored.append((position, "not an object"))
            continue
        try:
            n = int(row.get("id"))
        except (TypeError, ValueError):
            ignored.append((position, f"unusable id {row.get('id')!r}"))
            continue
        verdict = row.get("verdict")
        if verdict not in VERDICTS:
            # NOT fatal any more: one unrecognised verdict used to discard the whole
            # batch, including the verdicts that were fine. This item simply has no
            # ruling, so it waits.
            ignored.append((n, f"unknown verdict {verdict!r}"))
            continue
        # When the repair closed an open STRING, the last row is the one the cut
        # landed in, so its `why` is a fragment. The verdict above it is whole —
        # that is the point.
        cut = bool(repaired) and repaired.startswith("closed an open string") \
            and position == len(rows)
        out[n] = {
            "verdict": verdict,
            "why": (row.get("why") or "")[:WHY_CHARS_STORED],
            "truncated": cut,
        }
    return {
        "verdicts": out,
        "repaired": repaired,
        "missing": [i for i in range(1, expected + 1) if i not in out],
        "ignored": ignored,
    }


def parse_verdicts(content: str, expected: int) -> dict[int, dict]:
    """{item number -> {verdict, why}}, ALL-OR-NOTHING.

    The strict reading: every item must have a verdict or this raises, which leaves
    the batch `awaiting_adjudication` rather than committing on a guess. A repaired
    answer that still ruled on everything is a success — the repair recovers
    verdicts, it does not invent them. The write path uses `read_verdicts` so that a
    partly-answered batch settles what it can; this stays for callers and tests that
    want the whole batch or nothing."""
    read = read_verdicts(content, expected)
    if read["missing"]:
        detail = "".join(f"; item {n}: {why}" for n, why in read["ignored"])
        raise ValueError(
            f"the adjudicator ruled on {len(read['verdicts'])} of {expected} items; "
            f"missing {read['missing']}{detail}"
        )
    return {n: {"verdict": v["verdict"], "why": v["why"]}
            for n, v in read["verdicts"].items()}
