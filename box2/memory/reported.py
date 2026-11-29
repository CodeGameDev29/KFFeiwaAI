"""



WHAT THIS MODULE DECIDES, AND ONLY THIS. Pure functions over ONE user turn's text, used by the writer
(`writer.WritePath`) on a turn that did NOT ask to be remembered:

  * `reported_spans(text)` - the stretches of the turn that REPORT what the assistant said: the complement of a
    second-person SAYING frame ("you told me: '...'", "you said X", "you wrote that X", "according to you, X"), to
    the end of its quotation when it opens one (a quotation can run over two sentences), else to the
    end of its clause. A fact whose quote lies inside one is the assistant's statement held up for checking.
  * `premise_check(text)` - the turn holds the assistant's own output up: a SAYING frame that opens a report, or a
    second-person reference to what it produced ("the zip you cited", "your stocktake").
  * `challenge(text)` - the turn QUESTIONS that output ("is that what X says?", "does that still hold?", "which is
    it", "stand by it or correct it", "I want checked"). A fixed list of challenge phrases.
  * `refers_back(unit)` - a unit that only makes sense against the assistant's output: it cites the output itself
    ("the zip you cited", "your 'newer than the SOW' point"), or its verb takes a bare demonstrative pointing back
    into the conversation ("I'm going to put THAT in the memo's unknowns").


  1. "as/like you said|suggested|noted ..." followed by the USER's own clause ("As you suggested, I started ...") is
     agreement: it opens no report and does not make the turn a premise check. ("As you said, the build is broken"
     - a non-first-person clause - is still read as a report.)
  2. An unquoted report ends where the user's own clause begins: ", I ...", "and I ...", "so my ...", ";".
  3. A unit (or a candidate's quote) with ANY clause in the user's own voice ("I ...", "my ...", "we ...") that
     neither points back nor cites the assistant's output is never refused by a back-reference or an output
     reference ("Your estimate is off: I earn 85k a year" keeps "I earn 85k a year").
  4. A back-reference or an output reference refuses ONLY on a turn that CHALLENGES the assistant's output
     (`challenge`), never on a turn that merely mentions or thanks it ("Your list was perfect - I'm going to use it
     for my trip to Japan in May" is the user's plan; one turn's "I'm going to put that in the memo's unknowns as a
     blocker; is that what the Q3 plan.docx says?" is a plan floated on a premise under challenge).
  5. A unit whose every clause is the assistant's quoted words plus the frame ("Earlier you told me 'I'm Feiwa, an
     assistant running in Lakemont'") is the report itself, refused as `reported` on any turn.

"""
from __future__ import annotations

import re

VERSION = "REPORTED.v2"

# Verbs of SAYING whose complement is what was said. Deliberately NOT the object verbs ("cited", "called", "listed",
# "put") - "the zip you cited has ..." is a relative clause whose next words are the USER's own claim about the zip,
# which is why those live in `_OUTPUT_REF` (a reference to the assistant's output) and never open a span.
_SAYING = (r"told\s+(?:me|us)|said|wrote|claimed|stated|asserted|insisted|concluded|suggested|mentioned|noted|"
           r"reported|answered|replied|explained|argued|confirmed|promised|assured\s+me")

#: A REQUEST is not a report: "Can you write me a summary", "could you put that in the memo", "will you list them".
#: Only past forms open a report (above); the ambiguous object verbs of `_OUTPUT_REF` (put, gave, listed, ...) are not
#: read after a modal, "please" or a do-question (fixed-width lookbehinds, one per word): a request
#: never opens a report span, so a decision quoted inside the request is committed.
_NOT_A_REQUEST = "".join(r"(?<!\b%s )" % w for w in (
    "can", "could", "would", "will", "should", "shall", "may", "might", "please", "must", "you'll", "won't",
    "cannot", "can't", "couldn't", "wouldn't", "did", "do", "does"))

#: A second-person SAYING frame: "you told me", "you said", "you've said", "you have written", "according to you".
SAYING_FRAME = re.compile(
    r"\b" + _NOT_A_REQUEST + r"(?:you(?:'ve|\u2019ve| have| had|'d|\u2019d)?\s+(?:just\s+|already\s+|also\s+|earlier\s+|first\s+)?"
    r"(?:" + _SAYING + r"|written|told\s+(?:me|us)))\b"
    r"|\baccording\s+to\s+you\b",
    re.I)

#: v2: "AS you said", "LIKE you suggested", "just as you noted" - an adjunct of agreement, not a frame with a
#: complement. Read on the text just before the frame.
_ADJUNCT_BEFORE = re.compile(r"\b(?:as|like)\s+\Z", re.I)

#: Adverbials that may sit between the frame and what was said ("you said EARLIER that ...", "you told me AT TURN 4: ").
_BETWEEN = re.compile(
    r"\A(?:\s*(?:,|:|-)?\s*(?:earlier|before|previously|above|again|also|just now|yesterday|today|at first|"
    r"in your (?:last |earlier |first )?(?:answer|reply|response|message)|"
    r"(?:at|in|on) turns? \d+(?:\s*(?:and|,)\s*\d+)*))*\s*(?:,|:|-)?\s*(?:that\s+)?",
    re.I)

#: A frame followed by one of these is a RELATIVE clause ("the thing you said IS wrong", "two things you said earlier
#: THAT I want checked" is handled by `that` being read as a complementiser, which only widens a refusal), not speech.
_GAP = re.compile(r"\A(?:is|was|are|were|has|had|have|does|did|do|doesn't|didn't|isn't|wasn't|can|could|will|would|"
                  r"should|might|must|still|seems?|sounds?|reads?|looks?)\b", re.I)

_OPENERS = {"'": ("'", "\u2019"), "\u2018": ("\u2019", "'"), '"': ('"', "\u201d"), "\u201c": ("\u201d", '"')}

#: The user's own voice at the start of a clause: "I ...", "I'm ...", "my ...", "we ...", "our ...", after an
#: optional connective ("and I", "so my", "actually we", "but now I").
_USER_SUBJECT = (r"(?:(?:and|but|so|then|now|also|actually|honestly|anyway|well|yes|yeah|no|ok|okay|plus|because|"
                 r"since|though|although|while|still|which\s+is\s+why|by\s+the\s+way)\b[\s,]*)*"
                 r"(?:i|my|we|our)\b")
_USER_CLAUSE_START = re.compile(r"\A[\s\"'\u2018\u2019\u201c\u201d(*-]*" + _USER_SUBJECT, re.I)

#: Where an unquoted report ends: a clause or sentence boundary, or (v2) the user turning to their own clause.
_CLAUSE_END = re.compile(
    r";|[.?!](?=\s|$)|\n|\s[-\u2013\u2014]\s|,?\s+but\s|,?\s+whereas\s|\s+-\s*so\b"
    r"|,?\s+(?:and|so|because|since|then|which\s+is\s+why)\s+(?=(?:i|my|we|our)\b)"
    r"|,\s+(?=(?:i|my|we|our)\b)", re.I)

#: A second-person reference to what the assistant PRODUCED ("the zip you cited", "your stocktake", "your
#: 'newer than the SOW' point"). Opens no span; marks a premise-check turn and refuses a unit that carries it.
_OUTPUT_REF = re.compile(
    r"\b" + _NOT_A_REQUEST + r"you(?:'ve|\u2019ve| have)?\s+(?:" + _SAYING + r"|cited|quoted|called|listed|filed|labell?ed|described|"
    r"gave|put|flagged|tagged|counted|dated|attributed|named)\b"
    r"|\byour\s+(?:own\s+|earlier\s+|last\s+|first\s+|previous\s+)?(?:answer|reply|replies|response|stocktake|"
    r"summary|synthesis|table|draft|claim|claims|statement|statements|point|points|list|analysis|conclusion|"
    r"figure|figures|number|numbers|reading|citation|citations|source|sources|account|version|label|wording|"
    r"timeline|estimate|calculation|correction)\b"
    r"|\byour\s+['\"\u2018\u201c][^'\"\u2019\u201d]{1,80}['\"\u2019\u201d]\s+(?:point|claim|line|label|reading)\b",
    re.I)

#: The user's verb taking a bare demonstrative that points back into the conversation: "put THAT in the memo's
#: unknowns", "flag it", "I'll use those". Not "note that" (a complementiser) and not "that is ..." (a subject).
_BACK_REF = re.compile(
    r"\b(?:put|putting|add|adding|use|using|flag|flagging|mark|marking|file|filing|list|listing|treat|treating|take|"
    r"taking|include|including|keep|keeping|move|moving|record|recording|log|logging|write|writing|leave|leaving|"
    r"count|counting|cite|citing|quote|quoting|drop|dropping|report|reporting|carry|carrying|enter|entering|"
    r"park|parking|raise|raising|state|stating|present|presenting)\s+(?:that|this|it|those|these|them)\b"
    r"(?!\s+(?:is|was|are|were|has|had)\b)",
    re.I)

#: v2: the turn QUESTIONS the assistant's output - a fixed list of challenge phrases. A back-reference or an output
#: reference refuses only on such a turn ("is that what the Q3 plan.docx says?", "Does that still
#: hold", "Which is it", "Stand by each statement or correct it", "two things ... I want checked").
_CHALLENGE = re.compile(
    r"\bis\s+(?:that|this|it)\s+(?:really\s+|actually\s+)?(?:what|right|true|correct|accurate|so|still)\b"
    r"|\b(?:does|do|did|would|will|can)\s+(?:that|this|it|they|those|these|either|each|both)\s+(?:still\s+|really\s+|"
    r"actually\s+|even\s+)?(?:hold|stand|apply|check\s+out|add\s+up)\b"
    r"|\bstill\s+holds?\b|\bwhich\s+(?:one\s+)?is\s+it\b|\bare\s+you\s+(?:sure|certain|confident)\b"
    r"|\b(?:was|were|is|are)\s+(?:that|this|it|they|those|these)\s+(?:really|actually|even|ever)\b"
    r"|\bstand\s+by\b|\bcorrect\s+(?:it|that|this|them|yourself|the\s+record)\b|\bsay\s+so\b"
    r"|\bhold\s+(?:\w+\s+){0,3}up\s+against\b|\bagainst\s+the\s+record\b|\bchecked\b|\bdouble[- ]check|\bverify\b"
    r"|\b(?:where|how)\s+(?:did|do)\s+you\s+(?:get|find|source)\b|\bcan\s+you\s+source\b|\bunless\s+you\s+can\b"
    r"|\b(?:wrong|incorrect|mistaken|contradicts?|contradicted|inconsistent|hallucinat\w*)\b"
    r"|\b(?:doesn't|does\s+not|don't|do\s+not)\s+match\b|\bmade\s+(?:that|it|this)\s+up\b"
    r"|\bthat\s+(?:can't|cannot)\s+be\s+right\b",
    re.I)

#: Where a unit splits into clauses for the user-voice test (rule 3).
_CLAUSE_SPLIT = re.compile(r"[;:,]|\s[-\u2013\u2014]\s|[.?!](?=\s|$)|\s(?=(?:and|but|so|because|since|whereas|while)\s)",
                           re.I)


def _close_quote(text: str, at: int) -> int:
    """The index just past the quotation that opens at `text[at]`, or -1. A straight apostrophe inside a word
    ("don't", "user's") never closes a single-quoted span: the closer must not have a letter on its right."""
    closers = _OPENERS.get(text[at])
    if not closers:
        return -1
    i = at + 1
    while i < len(text):
        ch = text[i]
        if ch in closers:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            prev = text[i - 1] if i > 0 else ""
            if ch in ("'", "\u2019") and nxt.isalpha() and prev.isalpha():
                i += 1
                continue
            return i + 1
        i += 1
    return -1


def _frames(text: str | None) -> list[tuple[int, int | None, int | None]]:
    """`[(frame_start, span_start, span_end)]` for every saying frame that is NOT an agreement adjunct before the
    user's own clause; the span is None when the frame opens no report (a relative clause, nothing after it)."""
    s = text or ""
    out: list[tuple[int, int | None, int | None]] = []
    for m in SAYING_FRAME.finditer(s):
        rest = s[m.end():]
        lead = _BETWEEN.match(rest)
        start = m.end() + (lead.end() if lead else 0)
        while start < len(s) and s[start] in " \t,":
            start += 1
        if _ADJUNCT_BEFORE.search(s[:m.start()]) and (start >= len(s) or _USER_CLAUSE_START.match(s[start:])
                                                      or s[start] in ".?!;"):
            continue                      # v2: "As you suggested, I started running" - agreement, not a report
        if start >= len(s):
            out.append((m.start(), None, None))
            continue
        if s[start] in _OPENERS:
            end = _close_quote(s, start)
            if end > start:
                out.append((m.start(), start, end))
                continue
        if _GAP.match(s[start:]):
            out.append((m.start(), None, None))   # "the thing you said is wrong" - a relative clause, no report
            continue
        cut = _CLAUSE_END.search(s, start)
        end = cut.start() if cut else len(s)
        out.append((m.start(), start, end) if end > start else (m.start(), None, None))
    return out


def reported_spans(text: str | None) -> list[tuple[int, int]]:
    """`[(start, end)]` character spans of `text` that report what the ASSISTANT said. Pure."""
    return [(a, b) for _, a, b in _frames(text) if a is not None and b is not None]


def _output_ref(text: str | None) -> bool:
    """A reference to the assistant's output that is not an agreement adjunct ("as you suggested", "like you
    said")."""
    s = text or ""
    return any(not _ADJUNCT_BEFORE.search(s[:m.start()]) for m in _OUTPUT_REF.finditer(s))


def premise_check(text: str | None) -> bool:
    """Does this turn hold the assistant's own output up? Pure. (v2: an agreement adjunct - "as you suggested, I
    ..." - does not.)"""
    s = text or ""
    return bool(_frames(s) or _output_ref(s))


def challenge(text: str | None) -> bool:
    """Does this turn QUESTION the assistant's output (a premise check with a challenge phrase)? Pure."""
    s = text or ""
    return premise_check(s) and bool(_CHALLENGE.search(s))


def _refs(clause: str) -> bool:
    return bool(_BACK_REF.search(clause) or _output_ref(clause) or _frames(clause))


def _user_clauses(unit: str) -> list[str]:
    """The clauses of `unit` in the user's own voice, with the assistant's reported words masked out."""
    u = unit or ""
    for a, b in sorted(reported_spans(u), reverse=True):
        u = u[:a] + " _ " + u[b:]
    return [c for c in _CLAUSE_SPLIT.split(u) if c and _USER_CLAUSE_START.match(c)]


def user_voice(unit: str | None) -> bool:
    """v2 rule 3: does `unit` carry a clause in the user's own voice that neither points back nor cites the
    assistant's output? Such a unit is never refused by a back-reference or an output reference. Pure."""
    return any(not _refs(c) for c in _user_clauses(unit or ""))


def refers_back(unit: str | None) -> str | None:
    """Why this unit only makes sense against the assistant's output (`"output_ref"` / `"back_ref"`), or None. Pure.
    Meant for a unit of a `challenge` turn; on any other turn the caller does not ask."""
    u = unit or ""
    if _output_ref(u) or _frames(u):
        return "output_ref"
    if _BACK_REF.search(u):
        return "back_ref"
    return None


def _norm(s: str) -> str:
    # the writer's own normaliser, so containment means what it means there (both import layouts `writer` supports)
    try:
        from memory import extract as ex
    except ImportError:  # started from inside box2/memory
        import extract as ex  # type: ignore[no-redef]
    return ex.norm_text(s)


def in_reported_span(quote: str | None, text: str | None) -> bool:
    """Does `quote` lie inside one of `text`'s reported spans (normalised containment)? Pure."""
    q = _norm(quote or "")
    if not q:
        return False
    s = text or ""
    return any(q in _norm(s[a:b]) for a, b in reported_spans(s))


def refusal(quote: str | None, unit: str | None, text: str | None) -> str | None:
    """The one question the writer asks, for a candidate's quote (or a verbatim unit) on a turn that did NOT ask to
    be remembered: `"reported"` (inside a report of the assistant's words, or a unit that is nothing but such a
    report), `"output_ref"` / `"back_ref"` (on a turn that CHALLENGES the assistant's output, a unit with no clause
    of the user's own that cites that output or points back into it), or None - in which case the writer stores the candidate as usual. Pure."""
    s = text or ""
    if not premise_check(s):
        return None
    if in_reported_span(quote, s) or (unit and in_reported_span(unit, s)):
        return "reported"
    target = unit or quote or ""
    if user_voice(target):
        return None                                   # v2 rule 3: the user's own clause is the user's
    if not _user_clauses(target) and reported_spans(target):
        return "reported"                             # v2 rule 5: the unit IS the report ("you told me 'I'm Feiwa'")
    if not challenge(s):
        return None                                   # v2 rule 4: a mention or a thank-you is not a challenge
    return refers_back(target)
