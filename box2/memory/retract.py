r"""The withdrawal path: "forget that" -> the stored memory stops being current.


WHAT IT REUSES, AND WHY NOTHING NEW WAS INVENTED. The retraction CONTRACT is
already in this codebase and is exercised by `test_40_memory_read.py`
(`kb_retraction_verified`): a point is withdrawn by CLOSING it, never by deleting
it -

    valid_to      = the moment of the retraction   (this is what hides it)
    retracted     = True
    retracted_at  = the same moment
    retracted_by  = the user who asked

`store.current_facts_filter` - the filter `recall.py` runs on every chat turn -
is `user_id` + `valid_from <= t` + `valid_to IS NULL`, so closing `valid_to` is
what takes a memory out of every future chat. `retracted` is the flag
`writer._was_retracted` reads, which is what stops the next extraction of the same
transcript from silently putting the fact back. The point itself stays, because
The platform design's whole defence against a confidently wrong memory is that
the store can still explain an answer it gave last week.

WHAT IS NEW IS ONLY THE LOOKUP: from the user's own sentence to the points they
meant. Two stages, cheapest first, and the second runs only when the first finds
nothing:

  LEXICAL   the distinctive words of the withdrawal, matched against the stored
            `statement`. A codename, a name, a quoted phrase - the words nobody
            could have written unless the user did. Free: one scroll.
  SEMANTIC  the withdrawal embedded and searched against the user's own current
            points, kept at or above `MEMORY_RETRACT_COSINE`. One encoder call,
            and it exists for "forget what I told you about my job", which carries
            no distinctive word at all.

BOTH ARE BOUNDED AND BOTH PREFER THE BEST MATCH. At most `MEMORY_RETRACT_MAX` (12)
points per call, and on the lexical path only the points tied at the TOP hit count
are taken: "forget the codename <X>" must not also close a second fact whose only
overlap with the sentence is the word "codename". A retraction that takes too much
is as much a data loss as one that takes too little, and this one is at least
visible - the platform says how many facts it forgot, in its own words, on the
turn itself.

"""
from __future__ import annotations

import logging
import re
import time

# THE MATCHER BELOW HAS TO BE IMPORTABLE ON A PLAIN INTERPRETER, and that is a
# property worth keeping rather than an accident: `box2/tests` runs on an
# interpreter with httpx and pytest and nothing else, while `memory.graph` pulls in
# langgraph, which lives only in the engine's own venv. `extract.py` already holds
# this line - "it imports nothing but json and re, which is what makes the rule
# testable here at all" - and the same applies to the rule that decides WHICH
# memories a withdrawal names. So: `extract` at module level, by whichever of the
# three routes is available; everything that talks to Qdrant is resolved inside
# `retract_core`, where the engine is by definition already running.
try:                                   # normal: `uvicorn memory.main:app`
    from memory import extract as ex
except ImportError:
    try:                               # started from inside box2/memory
        import extract as ex
    except ImportError:                # loaded by file path (the test suite)
        import importlib.util as _util
        import pathlib as _path

        _spec = _util.spec_from_file_location(
            "feiwa_extract_for_retract",
            str(_path.Path(__file__).with_name("extract.py")),
        )
        ex = _util.module_from_spec(_spec)
        _spec.loader.exec_module(ex)


def _engine():
    """`store` and `now_iso`, resolved at call time. See the note above."""
    try:
        from memory import store as store_mod
        from memory.graph import now_iso
    except ImportError:
        import store as store_mod
        from graph import now_iso
    return store_mod, now_iso


def _episodes():
    """`episodes.py`, resolved at call time: it imports THIS module, and the
    episode step of a withdrawal runs only inside the engine."""
    try:
        from memory import episodes as ep_mod
    except ImportError:
        import episodes as ep_mod
    return ep_mod


log = logging.getLogger("feiwa.memory.retract")

# Words that carry no evidence about WHICH memory the user meant. Two families:
# the vocabulary of asking to be forgotten (every one of these is in the sentence
# BECAUSE it is a retraction, so matching on it would match everything), and the
# commonest long English function words. The bar for adding one is "a stored
# statement containing this word tells me nothing about whether the user meant it".
#
# THE LIST IS PART OF THE CONTRACT WITH THE FILTER. `feiwa_memory_filter.py`
# carries the same set for the fallback it runs while the engine on 8400 predates
# this module, and `box2/tests/test_53_retract.py::test_filter_lexical_matcher_is_
# the_engines` compares the two on real sentences.
RETRACT_STOPWORDS = frozenset("""
about above after again against about already also although always among another
anymore anything because before being below beside between beyond cannot could
couldnt delete deleted deleting discard discarded does doesnt doing done drop
dropped during each either else enough erase erased erasing even every everything
except forget forgetting forgot forgotten from further getting given going have
havent having hers herself himself however inside instead into itself just keep
keeping kindly knew know knowing knowledge known knows later least leave less
like longer make many matter maybe mention mentioned might mine more most much
must myself need needed never nothing only other others ought ours ourselves
over please rather really record records remember remembered remembering remove
removed removing right same scratch said shall should shouldnt since some someone
something sometimes still stop stopped store stored storing such supposed take
tell telling than that theirs them themselves then there these they thing things
this those though through thus told unlearn until upon used using very want
wanted wants were what whatever when where whether which while whose will with
within without would wrote yours yourself
""".split())

# A quoted or backticked span is the user pointing at the exact words, so it is
# taken whole and at any length - `wg016tui` and "the Ombrelle project" alike.
_QUOTED = re.compile(
    "[\"'`‘’“”]([^\"'`‘’“”\r\n]{2,80})"
    "[\"'`‘’“”]"
)

# How long a bare word has to be before it is evidence of anything. Five is
# measured against this platform's own vocabulary rather than chosen: below it the
# matches are "name", "work", "live" and every sentence in the store.
MIN_TOKEN_CHARS = 5
# ...unless it mixes letters and digits, which is the shape of an invented label
# (`extract.names_in` uses the same mark). `k7` is two characters and is exactly
# the kind of word nobody could know unless the user said it.
MIN_MIXED_CHARS = 2


_CLAUSE_SPLIT = re.compile(r"\s*[,;]\s*|\s+[-–—]\s+|\s+but\s+", re.I)


# The two names the shared and-cut block below reads, bound to this module's engine
# (the filter binds its own copies of the same two).
def _cut_directive_kind(text):
    return ex.directive_kind(ex.directive_reason(text))


_CUT_SMART = ex._SMART


# >>> and-cut (the same text in box2/memory/retract.py and
# box2/webui/feiwa_memory_filter.py)
#
# THE CUT IS EXPLICIT OR NOTHING. The and-cut rule cut at `and` and
# any verb of `AND_REQUEST_VERBS` whatever stood before it, so "Forget that I
# smoke and check my blood sugar twice a day." lost its second clause - "check"
# is a coordinated predicate of "I", not an imperative - and the diabetic
# sentence stayed current while the line said "forgot 1 fact" (live closed
# both). A cut is now made ONLY at an explicit
# second request:
#   * a memory directive of its own ("and also forget my address", "and forget
#     ...") - two withdrawals, each reached by its own strong terms or own chat;
#   * "and then" + an imperative;  "and please ...";  "and let's" / "let us";
#   * "and can / could / would / will you";
#   * "and I want / need / would like / 'd like" followed by "you", a
#     determiner or "to know / ask / see / hear / find out" - a request for a
#     thing ("and I want to learn Portuguese" continues);
#   * an imperative addressed to the assistant - a request verb followed by
#     "me" or "us" ("tell me", "help me", "give me", "walk me through");
#   * a question: a "?" ending the clause, or a wh-word and an auxiliary ("and
#     how do I get to the airport");
#   * a closing phrase ("and that's all");
#   * a bare imperative followed by a determiner or a possessive ("and draft
#     the memo", "and summarise the article") ONLY when the withdrawal before
#     it has no first-person subject the verb could continue: "forget what I
#     just said and summarise the article" is cut, "forget that I smoke and
#     check my blood sugar" is not.
# A bare verb continuing a first-person withdrawal, a noun ("and book club
# details", "and list of medications"), a gerund and a relative clause ("and
# what I said about Priya") never cut.
AND_JOIN = re.compile(r"\s+and\s+", re.I)
AND_OPENERS = frozenset("also just now instead so".split())
AND_REQUEST_VERBS = frozenset("""
help draft plan summarise summarize write rewrite tell give show make find explain
list translate recommend suggest create generate compose review check fix focus
continue answer describe compare outline calculate estimate convert edit polish
prepare send search look book remind teach walk go
""".split())
AND_WH = frozenset("how what what's where where's when why who who's which".split())
AND_AUX = frozenset("""
is are was were do does did can could would will should shall may might has have
""".split())
AND_PRONOUNS = frozenset("i you we he she it they this that there".split())
AND_CLOSERS = (("that's", "all"), ("thats", "all"), ("that's", "it"), ("thats", "it"),
               ("nothing", "else"), ("that", "is", "all"))
AND_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")
AND_TO_ME = frozenset(("me", "us"))
AND_DETERMINERS = frozenset("""
the a an this that these those my our your his her their its some any it them
""".split())
AND_ASKING = frozenset(("know", "ask", "see", "hear", "find", "understand"))
AND_SUBJECT = re.compile(
    r"\b(?:forget|unlearn|delete|remove|erase|drop|scratch|discard|wipe)\s+"
    r"(?:about\s+)?(?:that\s+)?"
    r"(?:i|i'm|im|i've|ive|i'd|i'll|we|we're|we've|we'd|we'll)\b")


def and_opens_request(tail, head="") -> bool:
    """Does the text after an `and` open a NEW request (or close the withdrawal)?
    `head` is the withdrawal before the `and`. Pure. The and-cut and the
    never-stores-a-value rule both read this; the rules are stated above
    `AND_JOIN`."""
    text = str(tail or "").translate(_CUT_SMART).lower().strip()
    if not text:
        return False
    if _cut_directive_kind(text) is not None:
        return True                     # "and also forget my address"
    words = AND_WORD.findall(text)
    if words and words[0] == "please":
        return True                     # "and please ..."
    then = False
    while words and (words[0] in AND_OPENERS or words[0] == "then"):
        then = then or words[0] == "then"
        words = words[1:]
    if not words:
        return False
    first = words[0]
    second = words[1] if len(words) > 1 else ""
    asks = text.rstrip().endswith("?")
    carried = bool(AND_SUBJECT.search(
        str(head or "").translate(_CUT_SMART).lower()))
    if tuple(words[:2]) in AND_CLOSERS or tuple(words[:3]) in AND_CLOSERS:
        return True
    if first in ("let's", "lets") or (first == "let" and second == "us"):
        return True
    if first in ("can", "could", "would", "will") and second == "you":
        return True
    if first == "please":
        return True
    wanted = None
    if first == "i" and second in ("want", "need", "wanna"):
        wanted = words[2:]
    elif first == "i" and second == "would" and words[2:3] == ["like"]:
        wanted = words[3:]
    elif first == "i'd" and second == "like":
        wanted = words[2:]
    if wanted is not None:
        nxt = wanted[0] if wanted else ""
        if nxt == "you" or (nxt in AND_DETERMINERS and nxt not in ("it", "them", "my", "our")):
            return True                 # "and I want a packing list for Cape Cove"
        if nxt == "to" and wanted[1:2] and wanted[1] in AND_ASKING:
            return True                 # "and I want to know ..."
        return asks
    if first in AND_WH and second in AND_AUX:
        return True
    if first in AND_AUX and second in AND_PRONOUNS and (asks or not carried):
        return True
    if first in ("move", "start") and second in ("on", "fresh", "over", "again"):
        return True
    if first in AND_REQUEST_VERBS:
        if then or second in AND_TO_ME:
            return True                 # "and then help me", "and tell me"
        return second in AND_DETERMINERS and not carried
    return asks


def and_cut(part) -> list:
    """`part` cut at every `and` that opens a new request. Pure. The and-cut;
    the never-stores-a-value rule passes the withdrawal before each `and` as its head."""
    out, rest = [], str(part or "")
    while True:
        found = None
        for m in AND_JOIN.finditer(rest):
            if and_opens_request(rest[m.end():], rest[:m.start()]):
                found = m
                break
        if found is None:
            out.append(rest)
            break
        out.append(rest[:found.start()])
        rest = rest[found.end():]
    return [p.strip() for p in out if p.strip()]
# <<< and-cut


def retraction_clauses(sentence: str) -> list[str]:
    """The clauses of one asking sentence that ask on their own. Pure.

    Conservative: when the split leaves nothing that fires a rule - a rule that
    matched across a boundary, or a phrasing the splitter does not know - the
    whole sentence is returned, because forgetting nothing at all is worse than
    forgetting slightly too much from a sentence that really did ask.

    An `and` that opens a new request is a boundary too
    (`and_cut`)."""
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(sentence or "") if p and p.strip()]
    parts = [q for p in parts for q in and_cut(p)]
    if len(parts) < 2:
        return [sentence] if (sentence or "").strip() else []
    asking = [p for p in parts
              if ex.directive_kind(ex.directive_reason(p)) == "retract"]
    return asking or [sentence]


def asking_clauses(text: str) -> list[str]:
    """Every clause of `text` that asks for a withdrawal, as its own string.

    `retraction_text` is this joined with spaces, and joining is exactly what the
    SCOPE rule below must not read: two narrow withdrawals in one turn are not a
    request to erase everything, and a tail that runs past a clause boundary is
    not the tail of the scope word."""
    out: list[str] = []
    for sentence in ex.split_sentences(text or ""):
        if ex.directive_kind(ex.directive_reason(sentence)) != "retract":
            continue
        out.extend(retraction_clauses(sentence))
    return out


def retraction_text(text: str) -> str:
    """The sentences that ASK for the withdrawal, and only those.


    A sentence is part of the withdrawal when it fires a retraction rule on its
    own (`extract.directive_kind`). When none does - a caller passing a bare
    phrase, or a rule that matched across a sentence boundary - the whole text is
    used, because an empty token list would forget nothing at all.

    """
    asked = asking_clauses(text)
    return " ".join(asked) if asked else (text or "")


def retract_tokens(text: str) -> list[str]:
    """The distinctive words of a withdrawal, in the sentence's own order.

    Quoted spans first and whole; then every word that is long enough, or mixes
    letters with digits, and is not part of the vocabulary of asking. Normalised
    to letters, digits and single spaces by `extract.norm_text`, so the caller's
    punctuation and case never matter. Only the sentences that ask for the
    withdrawal are read - see `retraction_text`."""
    text = retraction_text(text)
    out: list[str] = []
    seen: set[str] = set()
    for phrase in _QUOTED.findall(text or ""):
        n = ex.norm_text(phrase)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    for word in ex.norm_text(text or "").split():
        if word in seen or word in RETRACT_STOPWORDS:
            continue
        mixed = any(c.isalpha() for c in word) and any(c.isdigit() for c in word)
        if len(word) >= MIN_TOKEN_CHARS or (mixed and len(word) >= MIN_MIXED_CHARS):
            seen.add(word)
            out.append(word)
    return out


def statement_hits(tokens: list[str], statement: str) -> list[str]:
    """Which of those tokens this stored statement actually contains.

    Whole words, not substrings: `codename` must not match `codenamed`, because a
    substring match is how one retraction takes a neighbouring memory with it. A
    quoted span of more than one word is matched as a phrase, which is the only
    case where a substring test is what the user asked for."""
    n = ex.norm_text(statement or "")
    if not n:
        return []
    words = set(n.split())
    hits = []
    for token in tokens:
        if " " in token:
            if token in n:
                hits.append(token)
        elif token in words:
            hits.append(token)
    return hits


def is_specific(token: str) -> bool:
    """Is this token a LABEL - something nobody could have written unless the user
    did - rather than an ordinary word?

    Two marks, both mechanical and both already used elsewhere in this codebase
    (`extract.names_in` has the same test): a token that mixes letters with digits
    is the shape of an invented name or codename, and a token containing a space
    can only have come from a quoted span, which is the user pointing at the exact
    words."""
    if " " in token:
        return True
    return any(c.isalpha() for c in token) and any(c.isdigit() for c in token)


def best_matches(points: list[dict], tokens: list[str], limit: int) -> list[dict]:
    """The points the user meant: everything carrying the RAREST word they used.

    NOT "everything that matched anything", and not "whatever matched the most
    words" either. Both were tried on this platform's own store shape and both are
    wrong in a way that costs the user something:


    So the discriminator is DOCUMENT FREQUENCY. Of the tokens that matched
    anything at all, the rarest are the ones that can only be there because the
    user put them there - a codename matches one or two points, a category word
    matches every point in its family - and every point carrying one of those is
    withdrawn. "forget my address" keeps all three of its equally-rare matches;
    "forget the codename <X>" takes the two points that carry <X> and leaves the
    other project's codename alone.

    AND A LABEL, WHEN THE USER GIVES ONE, IS THE ONLY THING THAT MAY SELECT. Third
    measurement, and the third way of getting this wrong: "forget the codename
    <X>" against a store that holds somebody else's codename and NOT <X> matched
    on the word `codename` and closed the wrong memory. When the withdrawal names
    a label (`is_specific`), only that label may choose the points - so a
    withdrawal naming something the store does not hold retracts NOTHING, which is
    the honest answer and the one the caller puts on the message. Ordinary words
    still select on their own when the user gave no label at all ("forget my
    address"), which is the case they are right for.

    Bounded twice over: `limit` points at most, newest first, and the caller states
    every statement it closed on the turn itself, so an over-broad match is visible
    to the person who asked for it rather than silent."""
    labels = [t for t in tokens if is_specific(t)]
    pool = labels or list(tokens)
    matched: list[tuple[dict, list[str]]] = []
    frequency: dict[str, int] = {}
    for point in points:
        payload = point.get("payload") or {}
        hits = statement_hits(pool, payload.get("statement") or payload.get("text") or "")
        if not hits:
            continue
        matched.append((point, hits))
        for token in set(hits):
            frequency[token] = frequency.get(token, 0) + 1
    if not matched:
        return []
    floor = min(frequency.values())
    rarest = {token for token, n in frequency.items() if n == floor}
    keep = [(p, h) for p, h in matched if rarest.intersection(h)]
    keep.sort(key=lambda ph: (len(ph[1]),
                              (ph[0].get("payload") or {}).get("valid_from") or ""),
              reverse=True)
    return [{"point": p, "hits": h} for p, h in keep[:limit]]


# --------------------------------------------- "forget EVERYTHING you know"
#
# So `all` is not a scope on its own. It has to be followed by a MEMORY-WIDE
# OBJECT (`all of it`, `all my memories`, `all about me`, `my whole memory`), and
# then whatever FOLLOWS that object, up to the next conjunction or the end of the
# clause, has to be contentless too: *"everything you know about me"* is bulk,
# *"everything I said about the Zephyr project"* names a thing and is not.
_BULK_HEAD = re.compile(
    r"\b(?:everything|anything"
    r"|all\s+(?:of\s+)?(?:it|that|this)"
    r"|all\s+about\s+(?:me|myself)"
    r"|all\s+(?:of\s+)?(?:my|the|your)\s+"
    r"(?:memory|memories|data|facts|notes|records|information|info|history)"
    r"|(?:my|your)\s+(?:whole\s+|entire\s+|complete\s+)?"
    r"(?:memory|memories|history|profile)"
    r"|the\s+(?:whole|entire)\s+(?:memory|memories|history|lot))\b",
    re.I)
# A word that may FOLLOW the scope word while the sentence still means "all of
# it". Anything outside this list - `address`, `medication`, `zephyr` - NARROWS
# the request, and a narrowed withdrawal is an ordinary one.
_BULK_WIDE = frozenset("""
about all any anything anywhere been before completely concerning conversation
conversations currently data detail details did do does entirely ever every
everything fact facts far for forever from had has have hear heard held her here
him his history i im immediately in info information is it its ive keep kept knew
know knowing known learn learned learnt me memories memory mine my myself never
new no nothing now of ok okay on our ours past permanently person personal
platform previous prior profile read really record records regarding remember
remembered right said say saying says session sessions so some stated still
stored stores storing stuff system tell telling that the their them then there
these they thing things this those thus to told totally us was we were what
whatever which whole with you your yours yourself
""".split())
# Where the tail stops. A clause can go on to ask for something else - *"forget
# everything about me and start fresh"* - and the words after the conjunction are
# not the scope word's object.
_BULK_STOP = re.compile(
    r"\b(?:and|then|so|but|because|instead|also|plus|while|after|except|"
    r"unless|however)\b", re.I)
#: What a user types to carry out a bulk withdrawal. Stated to them in full, in
#: the platform's own words, so there is nothing to guess.
BULK_CONFIRMATION = "forget everything about me, confirmed"


def is_bulk_withdrawal(text: str) -> bool:
    """Does this withdrawal ask for ALL of it? Pure.

    Read CLAUSE BY CLAUSE, so *"Forget it. What is the status of my Zephyr
    project"* is not a bulk withdrawal - `forget it` names one thing and `it` is
    not a scope - and so that two narrow withdrawals in one turn are not one wide
    one. See `_BULK_HEAD` for the measurement.

    When nothing in the text fires a retraction rule the whole of it is read as
    one clause, which is what `retraction_text` does with the same case: a caller
    passing a bare phrase has already decided this is a withdrawal."""
    clauses = asking_clauses(text or "") or (
        [text] if (text or "").strip() else [])
    for clause in clauses:
        found = _BULK_HEAD.search(clause)
        if not found:
            continue
        tail = clause[found.end():]
        stop = _BULK_STOP.search(tail)
        if stop:
            tail = tail[:stop.start()]
        if all(word in _BULK_WIDE for word in ex.norm_text(tail).split()):
            return True
    return False


def is_bulk_confirmed(text: str) -> bool:
    """Has the user typed the exact phrase the platform asked for?

    Both sides through `norm_text`, so the punctuation and the capitalisation of
    what they typed cannot be the reason a confirmation is not recognised."""
    return ex.norm_text(BULK_CONFIRMATION) in ex.norm_text(text or "")


def ambiguous_selection(chosen: list[dict], tokens: list[str]) -> list[dict]:
    """The candidates a withdrawal on ORDINARY WORDS would take, when it should
    not take them. Pure. Returns [] when the selection is safe to carry out.

    """
    if not chosen:
        return []
    if any(is_specific(t) for t in (tokens or [])):
        return []
    facts = [c for c in chosen
             if ((c.get("point") or {}).get("payload") or {}).get("kind") != "utterance"]
    return chosen if len(facts) > 1 else []


# The words the user reaches for when they mean a value this platform has ALREADY
# superseded. `retract_core` searches `current_facts_filter`, which returns open
# intervals only, so the superseded value is not in the candidate set at all and
# the only point carrying `address` is the CURRENT one - one fact, one match, not
# ambiguous by any rule here. The withdrawal therefore closed the address the user
# lives at because they asked about the one they left.
#
# It is answered by REFUSING, never by widening. Letting a withdrawal reach closed
# points would change what a withdrawal is - the old value is already invisible to
# every chat, so there is nothing there to take away - and closing the current one
# is the data loss. So the platform says what it holds and how to close that
# instead, and nothing is written.
_STALE_QUALIFIER = re.compile(
    r"\b(?:old|older|previous|prior|former|earlier|outdated|ex)\b"
    r"((?:\s+\w+){1,3})", re.I)


def stale_qualified(text: str, tokens: list | tuple) -> list[str]:
    """The withdrawal's own tokens that the user called OLD. Pure.

    A token only counts when a staleness word stands within three words in front
    of it in a clause that ASKS - so *"forget my old address"* qualifies
    `address`, and *"forget what I said in the previous chat"* qualifies nothing
    (`chat` is four characters and is not a token in the first place). Quoted
    spans never qualify: a span the user typed out is them pointing at the exact
    words, which is the opposite of a vague reference to an earlier value."""
    wanted = {ex.norm_text(str(t)) for t in (tokens or [])
              if t and " " not in str(t)}
    if not wanted:
        return []
    out: list[str] = []
    clauses = asking_clauses(text or "") or (
        [text] if (text or "").strip() else [])
    for clause in clauses:
        for found in _STALE_QUALIFIER.finditer(clause):
            for word in ex.norm_text(found.group(1)).split():
                if word in wanted and word not in out:
                    out.append(word)
    return out


def split_stale(chosen: list[dict], stale: list[str]) -> tuple[list[dict], list[dict]]:
    """(carry out, hold back). Pure.

    A candidate is held back when EVERY word that put it in the selection is one
    the user called old. A candidate that also matched something they did not -
    *"forget my old address and the codename k7z"* - is carried out on that
    other word, so one vague half of a sentence cannot veto the precise half."""
    if not stale:
        return list(chosen or []), []
    keep, held = [], []
    for item in (chosen or []):
        hits = [ex.norm_text(str(h)) for h in (item.get("hits") or [])]
        if hits and all(h in stale for h in hits):
            held.append(item)
        else:
            keep.append(item)
    return keep, held


# ------------------------------------------------------- what a withdrawal TAKES
#
# and the next chat's recall handed the codename back. Nothing was wrong with the
# withdrawal; it simply has no way of reaching a turn that has already been
# accepted and is waiting its turn to be extracted. `writer._was_retracted` is the
# guard that was supposed to cover this and cannot: it compares a candidate FACT
# against retracted points, and what came back was an UTTERANCE, which has no
# subject, no predicate and no object to compare.
#
# So a withdrawal now writes down what it took - the LABELS, the words nobody
# could have written unless the user did - and two things read that list: the
# queue, which drops anything still pending that carries one, and the writer,
# which refuses to store a fact or an utterance carrying one until a LATER
# directive re-asserts it. "Later" is by the clock: the turn that caused this bug
# is itself a `remember that ...` directive, so a rule that let any directive
# re-assert would re-assert from the very row it has to stop.


def label_fingerprints(statements: list | tuple = (),
                       tokens: list | tuple = ()) -> list[str]:
    """The labels this withdrawal takes with it, normalised. Pure.

    TWO SOURCES, and both are needed. The withdrawal's own SPECIFIC tokens
    (`is_specific` - a word mixing letters and digits, or a span the user
    quoted), because that is what they pointed at; and every mixed
    letter-and-digit word in the STATEMENTS that were actually closed, because a
    withdrawal can be semantic ("forget what I told you about my programme") and
    still close a point whose text carries the codename.

    Ordinary words are never labels. `codename`, `programme` and `address` match
    half the store, and a guard built on them would refuse to write anything
    about a subject the user once mentioned - which is a bigger data loss than
    the bug it would fix."""
    out: list[str] = []
    seen: set[str] = set()
    for token in (tokens or []):
        n = ex.norm_text(str(token or ""))
        if n and n not in seen and is_specific(n):
            seen.add(n)
            out.append(n)
    for statement in (statements or []):
        for word in ex.norm_text(str(statement or "")).split():
            if word in seen or word in RETRACT_STOPWORDS:
                continue
            if (len(word) >= MIN_MIXED_CHARS
                    and any(c.isalpha() for c in word)
                    and any(c.isdigit() for c in word)):
                seen.add(word)
                out.append(word)
    return out


def text_carries_label(text: str, labels: list | tuple) -> bool:
    """Does this text carry one of those labels? Pure.

    Whole words, exactly as `statement_hits` matches - `73aug7mc` must not be
    found inside a longer token - and a quoted span of several words is matched
    as a phrase, which is the one case where a substring test is what the user
    asked for."""
    n = ex.norm_text(text or "")
    if not n:
        return False
    words = set(n.split())
    for label in (labels or []):
        item = ex.norm_text(str(label or ""))
        if not item:
            continue
        if " " in item:
            if item in n:
                return True
        elif item in words:
            return True
    return False


#: the answers that closed nothing and asked
#: the user something (or read the sentence as no withdrawal at all) - they leave
#: NO record: no labels, no watermark
NO_RECORD_ANSWERS = ("editing_instruction", "ambiguous", "superseded_only",
                     "needs_confirmation")


def record_retraction(queue, user_id: str, outcome: dict) -> dict:
    """Write down what a withdrawal took, and clear the queue of what still
    carries it.

    `queue` is the write path's `TurnQueue` (or None when the write path is off,
    which is a correct state and not a failure - there is then nothing queued to
    undo the withdrawal). Never raises: a withdrawal that has already closed its
    points must not come back as a 500 because the bookkeeping behind it failed.

    Returns `{"labels": [...], "dropped": [row ids], "at": stamp}`, which the
    endpoint puts on its answer so a caller can SEE that the queue was cleared -
    the same reason `observe` echoes the rule that made a turn a withdrawal.

    """
    result = {"labels": [], "dropped": [], "adjudications_dropped": [], "at": None,
              "at_row": None}
    if queue is None:
        return result
    if (outcome or {}).get("how") in NO_RECORD_ANSWERS:
        return result
    try:
        mark = queue.record_retraction_mark(user_id)
        result["at"], result["at_row"] = mark.get("at"), mark.get("at_row")
        # THE CLEAR-ALL: every turn accepted before
        # "forget everything about me, confirmed" is left out of any episode a
        # chat's next boundary writes.
        if (outcome or {}).get("how") == "everything" and hasattr(
                queue, "record_episode_withdrawals"):
            queue.record_episode_withdrawals(user_id, ["*"])
            result["episode_terms"] = ["*"]
        statements = [r.get("statement") for r in (outcome or {}).get("retracted") or []]
        labels = label_fingerprints(statements, (outcome or {}).get("tokens") or [])
        if not labels:
            return result
        result["labels"] = labels
        result["at"] = queue.record_retracted_labels(user_id, labels, statements)
        result["dropped"] = queue.drop_pending_with_label(
            user_id, labels, text_carries_label)
        result["adjudications_dropped"] = queue.drop_awaiting_with_label(
            user_id, labels, text_carries_label)
        if result["dropped"] or result["adjudications_dropped"]:
            log.info("retraction user=%s dropped %d queued turn(s) and %d waiting "
                     "adjudication(s) carrying %s", user_id, len(result["dropped"]),
                     len(result["adjudications_dropped"]), ",".join(labels[:4]))
    except Exception as exc:  # noqa: BLE001 - the points ARE closed
        log.warning("retract: could not record the labels for %s: %s: %s",
                    user_id, type(exc).__name__, exc)
    return result


def _out(point: dict, hits: list[str] | None = None) -> dict:
    payload = point.get("payload") or {}
    return {
        "id": str(point.get("id")),
        "statement": payload.get("statement") or payload.get("text") or "",
        "kind": payload.get("kind") or "fact",
        "subject": payload.get("subject"),
        "predicate": payload.get("predicate"),
        "object": payload.get("object"),
        "valid_from": payload.get("valid_from"),
        "matched": hits or [],
    }


EPISODE_TERM_STOP = frozenset("""
called named user users their theirs there being which about thing things
yes true false none unknown
""".split())
# A proper noun the withdrawal names, of any length ("Acme", "Ines"): a
# capitalised word that does not open its sentence.
_CAPITALISED = re.compile(r"\b([A-Z][a-zA-Z]{2,})\b")
_NAME_OPENS = re.compile(r"(?<=[.!?:])\s+|\s+[-–—]+\s+|\n+")
# ...and a weekday or a month is capitalised without being a name: "next
# Saturday" names no conversation.
_NOT_A_NAME = frozenset("""
monday tuesday wednesday thursday friday saturday sunday january february march
april may june july august september october november december
""".split())


def proper_nouns(text: str) -> list[str]:
    """The capitalised words of `text` that do not open a sentence (or the text
    after a colon or a spaced dash), normalised, weekdays and months left out.
    Pure. The openers and the calendar words stay left out."""
    out: list[str] = []
    for sentence in _NAME_OPENS.split(str(text or "")):
        sentence = sentence.strip().lstrip("\"'([*-_ ")
        for m in _CAPITALISED.finditer(sentence):
            if m.start() == 0:
                continue
            n = ex.norm_text(m.group(1))
            if (n and n not in out and n not in RETRACT_STOPWORDS
                    and n not in EPISODE_TERM_STOP and n not in _NOT_A_NAME):
                out.append(n)
    return out


_WITHDRAW_VERB = re.compile(
    r"\b(?:forget|unlearn|delete|remove|erase|drop|scratch|discard|wipe"
    r"|scrub|purge|clear|stop\s+(?:keeping|storing|saving|holding|recording)"
    r"|stop\s+remembering|do\s*n(?:ot|'t|\s*t)\s+remember)\b")


def editing_instruction(text: str) -> bool:
    """Is this turn an EDITING INSTRUCTION - a `forget` sentence steering the
    conversation (`extract.editing_forget`) and no sentence that asks for a
    withdrawal? Pure. A question-final one ("Forget the wine
    pairing, what should I cook instead?") is never a directive at all, and is
    one of these too when it reaches this module directly."""
    if ex.directive_kind(ex.directive_reason(text or "")) == "retract":
        return False
    pieces = ex.split_sentences(text or "")
    return any(ex.editing_forget(p, pieces[i + 1] if i + 1 < len(pieces) else "",
                                 first=(i == 0))
               for i, p in enumerate(pieces))


# A REFERENCE TO THIS CONVERSATION. "My last message", "what
# I just said", "the above", "the last thing", and a bare "it" / "that" / "this"
# point at THIS chat, not at anything remembered about the user: their words
# select no stored fact ("message" is a reference, not content). A "what I said
# ABOUT ..." names content and is not one of these. (The and-cut also withdrew
# that chat's last turn from its episode; that reach is deleted.)
_THIS_CONVERSATION = re.compile(
    r"^\s*(?:"
    r"(?:my|the|that|this)\s+(?:very\s+)?(?:last|previous|latest|earlier|above|prior)\s+"
    r"(?:message|messages|question|questions|reply|answer|prompt|request|comment"
    r"|sentence|point|paragraph|turn|post|text|bit|line|one|thing)"
    r"(?:\s+i\s+(?:said|wrote|typed|asked|sent))?"
    r"|what\s+i\s+(?:just|last)\s+(?:said|wrote|typed|asked|told\s+you|mentioned|sent)"
    r"|the\s+(?:above|last\s+thing|last\s+one|previous\s+one)"
    r"|(?:it|that|this|all\s+that|the\s+above)"
    r")\s*(?:[.!]\s*)?$")


def conversation_reference(clause: str) -> bool:
    """Does this asking clause withdraw a part of THIS conversation ("my last
    message", "what I just said", a bare "that") rather than something
    remembered about the user? Pure."""
    low = str(clause or "").translate(ex._SMART).lower().strip()
    verb = _WITHDRAW_VERB.search(low)
    if not verb:
        return False
    obj = re.sub(r"^\s*about\s+", "", low[verb.end():]).strip()
    return bool(_THIS_CONVERSATION.match(obj))


def conversation_scoped(text: str) -> bool:
    """Does every asking clause of this withdrawal point at THIS conversation (the
    "conversation" scope, kept for the fact side)? Then its words select no stored
    fact. Pure."""
    if not (text or "").strip() or editing_instruction(text):
        return False
    clauses = asking_clauses(text) or [forget_clause(text)]
    return all(conversation_reference(c) for c in clauses)


# A FORGET NEVER STORES A VALUE. The replacement reader
# and the supersession are REMOVED from this path. What is left is the SHAPE -
# does this forget come with an update ("use / save / keep / put / make it /
# change it to / switch to / set it to / call me / it's ... instead | from now
# on | now | going forward", "start fresh with", "it's now", "the new one is",
# "my new <attribute>", "as my <attribute> from now on")? - and the shape
# decides one thing only: the forget's matched CURRENT value is closed even
# when the user called it "old" (they are changing it now, so the current one
# IS the old one), and the answer is `updated_pending` with the attribute. The
# new value is stored when the user states it on a turn of its own - a
# withdrawal turn is never extracted (`writer._process_chat`) - and the
# supersession cascade closes any older value then. "use the new one (I gave
# you)" is not an update to come: the current value IS the new one.
_UPDATE_FORMS = (
    re.compile(r"\b(?:use|using|save|store|keep|put|make\s+it|change\s+it\s+to"
               r"|switch(?:\s+it)?\s+to|set\s+it\s+to|replace\s+it\s+with|call\s+me|it'?s|it\s+is)"
               r"\s+\S.*?\b(?:instead|from\s+now\s+on|now|going\s+forward|from\s+here\s+on)\b",
               re.I),
    re.compile(r"\bstart\s+(?:fresh|over|again)\s+with\s+\S", re.I),
    re.compile(r"\b(?:it'?s|it\s+is)\s+now\s+\S", re.I),
    re.compile(r"\bthe\s+new\s+one\s+is\s+\S", re.I),
    re.compile(r"\b(?:my|our)\s+new\s+[a-z]", re.I),
)
_REPLACEMENT_GIVEN = re.compile(r"\b(?:use|with|take|keep)\s+the\s+(?:new|newer|latest)\s+one\b",
                                re.I)
# "Use k9z as my codename from now on and forget the old one." / "My new
# codename is k9z, so forget the old one." - the attribute is named outside the
# forget clause, whose object is only "the old one"
_NAMED_ATTRIBUTE = re.compile(
    r"\b(?:my|our)\s+(?:new\s+|current\s+|latest\s+)?"
    r"([a-z][a-z-]*(?:\s+(?!is\b|was\b|as\b|from\b|now\b|instead\b|and\b|so\b|to\b|going\b)"
    r"[a-z][a-z-]*)?)", re.I)
_BARE_OLD_ONE = frozenset(("one", "ones", "it", "that", "them"))


def forget_clause(text: str) -> str:
    """The clause of `text` that holds its withdraw verb - the withdrawal proper,
    cut by the clause boundary and the and-cut, the editing rule NOT applied
    (it is what that rule's decision is made about). Pure."""
    for sentence in ex.split_sentences(text or ""):
        if not _WITHDRAW_VERB.search(sentence.translate(ex._SMART).lower()):
            continue
        parts = [p.strip() for p in _CLAUSE_SPLIT.split(sentence) if p and p.strip()]
        parts = [q for p in parts for q in and_cut(p)]
        for part in parts:
            if _WITHDRAW_VERB.search(part.translate(ex._SMART).lower()):
                return part
        return sentence
    return text or ""


def update_shape(text: str) -> dict | None:
    """Does this forget come with an UPDATE (the new value given now, before or
    after it, or on the next sentence)? `{"clause": <the forget's own clause>,
    "words": <the attribute's words>}` or None. Pure - it reads NO
    value: the shape only decides that the current value closes
    (`updated_pending`), never what is stored (nothing is)."""
    t = str(text or "").translate(ex._SMART)
    if not _WITHDRAW_VERB.search(t.lower()) or _REPLACEMENT_GIVEN.search(t):
        return None
    if not any(form.search(t) for form in _UPDATE_FORMS):
        return None
    clause = forget_clause(t)
    low = clause.lower()
    m = _OBJECT_START.search(low)
    if not m or _CLAUSE_OBJECT.match(low[m.end():]):
        return None                     # "forget that I use Signal now" names no attribute
    words = forget_object_words(clause)
    if not words or all(w in _BARE_OLD_ONE for w in words):
        words = []
        for m in _NAMED_ATTRIBUTE.finditer(t.lower()):
            got = [w for w in m.group(1).split() if w not in _OBJECT_SKIP]
            if got:
                words = got
                break
    return {"clause": clause, "words": words}


def _value_restated(payload: dict, text: str, clause: str) -> bool:
    """Does the turn state this stored fact's value OUTSIDE the forget clause -
    "Use k9z as my codename from now on and forget the old one." with k9z
    already stored? Then it is the NEW value and is never closed. Pure."""
    value = ex.norm_text(str((payload or {}).get("object") or ""))
    if not value:
        return False
    rest = ex.norm_text(str(text or "").replace(str(clause or ""), " "))
    return f" {value} " in f" {rest} "


# What the forget's OBJECT is ("the old codename" -> codename, "my previous diet
# notes" -> diet, "my old phone number" -> phone number): its content words less
# determiners, possessives, the staleness words and the generic nouns. A stored
# FACT matches when it carries every one of them (`fact_matches_object`) - which
# is what "the forget's object matches a remembered attribute" means.
_OBJECT_START = re.compile(
    r"\b(?:forget|unlearn|delete|remove|erase|drop|scratch|discard|wipe|scrub)\s+(?:about\s+)?")
_OBJECT_END = re.compile(r"\s*[,;:.!?(]|\s+-+\s+|\s+(?:and|then|but|so|from|in|on|at|for|"
                         r"because|since|as)\s+")
_OBJECT_SKIP = frozenset("""
the a an my our your this that these those it them old older previous prior former
earlier outdated ex current existing whole entire stuff thing things bit bits part
parts notes note info information details detail entry entries one
""".split())
_CLAUSE_OBJECT = re.compile(
    r"^\s*(?:(?:that|what|whatever|how|when|where|why|who|whether|if)\s+"
    r"(?:i|i'm|im|i've|i'd|i'll|we|we're|we've|my|our|me|you|he|she|they|it|it's|the|a|an|"
    r"there|this|his|her|their)\b"
    r"|(?:i|i'm|im|i've|i'd|i'll|we|we're|we've)\b)")
# (the attribute lexicon of `attribute_words` is deleted with it.)


def forget_object_words(clause: str) -> list[str]:
    """The content words of a forget clause's object. Pure."""
    low = str(clause or "").translate(ex._SMART).lower()
    m = _OBJECT_START.search(low)
    if not m:
        return []
    rest = low[m.end():]
    end = _OBJECT_END.search(rest)
    obj = rest[:end.start()] if end else rest
    out: list[str] = []
    for word in re.findall(r"[a-z0-9][a-z0-9'-]*", obj):
        word = word.split("'")[0]
        if word and word not in _OBJECT_SKIP and word not in out:
            out.append(word)
    return out


# (`attribute_words` - the forget's attribute words, made
# STRONG terms for reaching episodes - is deleted with the reach.)


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def fact_matches_object(payload: dict, words: list | tuple) -> bool:
    """Does this stored FACT carry every word of the forget's object (plural
    folded), in its statement, subject or predicate? Pure."""
    if not words:
        return False
    text = " ".join(str(payload.get(k) or "") for k in ("statement", "subject", "predicate"))
    have = {_stem(w) for w in ex.norm_text(text.replace("_", " ")).split()}
    return all(_stem(ex.norm_text(w)) in have for w in words if ex.norm_text(w))


def fact_key(point: dict) -> tuple:
    """(subject, predicate) of a stored fact, normalised - the key the supersession
    closes by. Pure."""
    payload = (point or {}).get("payload") or {}
    return (ex.norm_text(str(payload.get("subject") or "")),
            ex.norm_text(str(payload.get("predicate") or "").replace("_", " ")))


_POSSESSIVE_OBJECT = re.compile(
    r"\b(?:forget|unlearn)\s+(?:about\s+)?(?:my|our)\s+\S", re.I)


def possessive_named(clause: str) -> bool:
    """Is this forget clause's object the user's OWN thing ("my ...", "our ...")
    carrying a proper noun ("my address in Kesterton")? Such a forget withdraws what
    it names even when a new request follows it and nothing stored matches -
    the editing reading ("Forget my memory limit, just use the default.") is
    for an object that names nothing. Pure."""
    text = str(clause or "").translate(ex._SMART)
    return bool(_POSSESSIVE_OBJECT.search(text) and proper_nouns(text))


# (`updated_object` and `updated_statement`, which built the stored
# replacement for the and-cut's supersession, are removed with it.)


_KEPT_REFERENCE = re.compile(
    r"\b(?:the|my|our)\s+(?:new|newer|latest|current)\s+one\b"
    r"|\bthe\s+one\s+(?:i|we)\s+(?:use|have|am\s+using|are\s+using)\s+now\b", re.I)


def stale_update(text: str, clause: str) -> bool:
    """Does this update-shaped forget call its object OLD (in the forget's own
    clause), or name the value it keeps as the new / current one? Pure."""
    low = str(clause or "").translate(ex._SMART)
    return bool(_STALE_QUALIFIER.search(low)
                or _KEPT_REFERENCE.search(str(text or "").translate(ex._SMART)))


def supersedes_earlier(point: dict) -> bool:
    """Did this CURRENT fact supersede an earlier value of its attribute (the write path's
    supersession: `supersedes` / `supersedes_ids` on the point that replaced it)?
    Then it is the NEW value, and an old-qualified forget keeps it. Pure."""
    payload = (point or {}).get("payload") or {}
    return bool(payload.get("supersedes_ids") or payload.get("supersedes"))




async def retract_core(
    cfg,
    store,
    encoders,
    counters: dict | None = None,
    *,
    user_id: str,
    text: str,
    limit: int | None = None,
    threshold: float | None = None,
    cascade=None,
    chat_id: str | None = None,
) -> dict:
    """Close every current point of this user's that the withdrawal names.

    Returns the shape the Open WebUI filter puts on the message:
    `{"retracted": [{"id", "statement", ...}], "count": N, "how": ...}` - `how` is
    `lexical`, `semantic` or `none`, so a reader can tell "I found it by its name"
    from "I found something that reads like it" from "there was nothing to forget".

    Never raises for a miss. A withdrawal that matches nothing is a 200 with
    `count: 0`, because the honest answer to "forget X" when X was never stored is
    "there is nothing here to forget" and not an error.

    NOTHING HERE STORES ANYTHING. The and-cut's `supersede` (a
    forget's replacement stored through the write path's supersession) is
    REMOVED: an update-shaped forget closes the matched old value and answers
    `updated_pending` with `attribute`.

    """
    store_mod, now_iso = _engine()
    t0 = time.time()
    limit = int(limit or getattr(cfg, "retract_max", 12))
    threshold = float(threshold if threshold is not None
                      else getattr(cfg, "retract_cosine", 0.80))
    now = now_iso()

    # The user's own CURRENT points - facts and verbatim sentences alike. This is
    # the same filter recall runs, so anything this cannot see is already invisible
    # to every future chat and there is nothing to withdraw.
    flt = store_mod.current_facts_filter(user_id, now)
    scroll_all = getattr(store, "scroll_all", None)
    if scroll_all is not None:
        points = await scroll_all(cfg.collection_memory, flt, limit=512)
    else:
        points = await store.scroll(cfg.collection_memory, flt, limit=512)

    # AN EDITING INSTRUCTION IS NOT A WITHDRAWAL. The and-cut: THE ENGINE
    # DECIDES, AGAINST THE STORE.
    # Since every `forget` reaches this function (live 1.9.5 routed
    # them too), so the shape alone no longer decides: "Forget the email, just
    # write the LinkedIn post." is an editing instruction only when its object
    # ("email") matches no current FACT of the user (`fact_matches_object`) -
    # then it closes nothing, touches no episode, records nothing and the filter
    # says nothing. When the object IS a remembered attribute it is a withdrawal
    # of that attribute.
    # an UPDATE-SHAPED forget (`update_shape`: "Forget the
    # old codename, use k9z instead.") closes the matched CURRENT value - "old" is
    # not a refusal when the user is changing it now - and answers
    # `updated_pending`; the new value is never read and never stored here.
    wtext = text
    update = None
    editing = editing_instruction(text)
    shape = update_shape(text)
    if editing or shape:
        clause = forget_clause(text)
        words = ((shape or {}).get("words") if shape else None) or forget_object_words(clause)
        matched = [p for p in points
                   if ((p.get("payload") or {}).get("kind") or "fact") != "utterance"
                   and not (p.get("payload") or {}).get("retracted")
                   and fact_matches_object(p.get("payload") or {}, words)
                   and not (shape and _value_restated(p.get("payload") or {}, text, clause))]
        if matched:
            wtext = clause
            if shape:
                update = {"words": words, "facts": matched}
        elif editing and possessive_named(clause):
            # "Forget my address in Kesterton and then give me the weather for
            # Westvale." - the user's OWN thing, named: a withdrawal of it, cut
            # where the new request begins, even with nothing stored to match
            wtext = clause
        elif editing:
            if counters is not None:
                counters["episodes_forget_editing_instructions_ignored"] = counters.get(
                    "episodes_forget_editing_instructions_ignored", 0) + 1
            log.info("retraction user=%s is an EDITING INSTRUCTION, not a withdrawal: "
                     "its object matches nothing stored - nothing closed, no episode "
                     "touched", user_id)
            return {
                "user_id": user_id, "text": (text or "")[:300], "withdrawal_text": "",
                "how": "editing_instruction", "count": 0, "facts": 0, "quotes": 0,
                "retracted": [], "already_retracted": [], "tokens": [],
                "scanned": len(points), "object": words,
                "why": ("this sentence steers the conversation (a 'forget the X' "
                        "followed by something else to do), nothing stored matches "
                        "its X, and it asks for nothing to be forgotten, so nothing "
                        "was closed"),
                "utterances_updated": [], "utterances_retracted": [],
                "episodes": None,
                "as_of": now, "threshold": threshold, "max": limit,
                "latency_ms": round((time.time() - t0) * 1000, 1),
            }
    # "my last message", "what I just said" name no content - their
    # words select no stored fact (and reach nothing else either)
    conversation = conversation_scoped(wtext)
    tokens = [] if conversation else retract_tokens(wtext)

    how = "none"
    chosen: list[dict] = []
    ambiguous: list[dict] = []
    updated: list[dict] = []

    # AN UPDATE-SHAPED FORGET CLOSES THE OLD VALUE AND STORES NOTHING.
    # Every matching fact is closed as WITHDRAWN - named as withdrawn, its label
    # recorded - exactly as a forget; the new value is the
    # user's to state on a turn of its own (before the value rule, the engine stored it here, through a reader
    # that also stored "Python" as an address).
    if update is not None and len({fact_key(p) for p in update["facts"]}) > 1:
        # the object fits facts of more than one attribute ("my old address" and
        # a home and a work address): nothing is closed and the user is asked,
        # exactly as an ambiguous forget is
        ambiguous = [{"point": p, "hits": list(update["words"])} for p in update["facts"]]
        update = None
        tokens = list(forget_object_words(wtext))
    if (update is not None and stale_update(text, wtext)
            and any(supersedes_earlier(p) for p in update["facts"])):
        named = " ".join(update["words"]) or "value"
        if counters is not None:
            counters["retract_stale_refusals"] = counters.get("retract_stale_refusals", 0) + 1
        log.info("retraction user=%s: an OLD-qualified update forget of %s - the current "
                 "value already superseded an earlier one, nothing closed", user_id, named)
        return {
            "user_id": user_id, "text": (text or "")[:300], "how": "superseded_only",
            "count": 0, "facts": 0, "quotes": 0, "retracted": [], "already_retracted": [],
            "tokens": list(update["words"]), "stale": [named], "kept_current": True,
            "scanned": len(points),
            "candidates": [_out(p, list(update["words"])) for p in update["facts"]],
            "why": (f"this asks to forget an EARLIER {named} and keep the one in use; the "
                    f"earlier one was superseded when the user gave the current one and "
                    f"is recalled into no chat, so nothing was closed"),
            "utterances_updated": [], "utterances_retracted": [], "episodes": None,
            "withdrawal_text": (retraction_text(wtext or "") if wtext else "")[:300],
            "as_of": now, "threshold": threshold, "max": limit,
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }
    if update is not None:
        facts = sorted(update["facts"],
                       key=lambda p: (p.get("payload") or {}).get("valid_from") or "",
                       reverse=True)
        chosen = [{"point": p, "hits": list(update["words"])} for p in facts]
        how = "updated_pending"
        if counters is not None:
            counters["retract_updates"] = counters.get("retract_updates", 0) + 1

    # ALL OF IT. Answered before the lexical stage, because every word in
    # "forget everything you know about me" is a stopword and the lexical stage can
    # only ever answer it with "nothing to forget".
    if update is None and is_bulk_withdrawal(wtext):
        open_points = [p for p in points
                       if not ((p.get("payload") or {}).get("retracted"))]
        if not is_bulk_confirmed(text):
            log.info("retraction user=%s asked for EVERYTHING (%d points) and has "
                     "not confirmed it", user_id, len(open_points))
            if counters is not None:
                counters["retract_bulk_asked"] = counters.get("retract_bulk_asked", 0) + 1
            return {
                "user_id": user_id, "text": (text or "")[:300],
                "how": "needs_confirmation", "count": 0, "retracted": [],
                "already_retracted": [], "tokens": tokens,
                "scanned": len(points), "candidates": len(open_points),
                "confirm_with": BULK_CONFIRMATION,
                "why": (f"this would close all {len(open_points)} memories this "
                        f"platform holds about the user, which cannot be undone "
                        f"from a chat - so it is carried out when they type "
                        f"“{BULK_CONFIRMATION}”"),
                "utterances_updated": [], "utterances_retracted": [],
                "as_of": now, "threshold": threshold, "max": limit,
                "latency_ms": round((time.time() - t0) * 1000, 1),
            }
        how = "everything"
        chosen = [{"point": p, "hits": ["everything"]} for p in open_points]
        limit = max(limit, len(chosen))

    if update is None and not chosen and not ambiguous and tokens:
        chosen = best_matches(points, tokens, limit)
        if chosen:
            ambiguous = ambiguous_selection(chosen, tokens)
            if ambiguous:
                chosen = []
            else:
                how = "lexical"
    if (update is None and not conversation and not chosen and not ambiguous
            and encoders is not None and (wtext or "").strip()):
        # SEMANTIC, and only now. One embedding call, the same filtered search
        # recall uses, and a floor: a withdrawal must never close a memory merely
        # because it is the nearest thing in a store of three.
        try:
            (vector,) = await encoders.embed([wtext], input_type="query")
            hits = await store.search(cfg.collection_memory, vector,
                                      max(limit * 2, 16), flt)
        except Exception as exc:  # noqa: BLE001 - a miss is better than a 500
            log.warning("retract: semantic stage failed (%s); lexical only", exc)
            hits = []
        near = [h for h in hits if float(h.get("score") or 0.0) >= threshold]
        if near:
            candidates = [{"point": h, "hits": [f"cosine {float(h['score']):.4f}"]}
                          for h in near[:limit]]
            # The same rule as the lexical stage: a match on MEANING alone names
            # no label, so it may close one memory and not a handful.
            ambiguous = ambiguous_selection(candidates, [])
            if not ambiguous:
                how = "semantic"
                chosen = candidates

    if chosen and how == "lexical" and update is None:
        stale = stale_qualified(wtext, tokens)
        if stale:
            chosen, held_back = split_stale(chosen, stale)
            if held_back and not chosen:
                if counters is not None:
                    counters["retract_stale_refusals"] = counters.get(
                        "retract_stale_refusals", 0) + 1
                log.info("retraction user=%s named an EARLIER value (%s): the "
                         "matching memories are the CURRENT ones, nothing closed",
                         user_id, ",".join(stale[:4]))
                named = ", ".join(sorted(stale))
                return {
                    "user_id": user_id, "text": (text or "")[:300],
                    "how": "superseded_only", "count": 0, "facts": 0, "quotes": 0,
                    "retracted": [], "already_retracted": [], "tokens": tokens,
                    "stale": stale, "scanned": len(points),
                    "candidates": [_out(c["point"], c.get("hits"))
                                   for c in held_back],
                    "why": (f"this asks for an EARLIER {named}, and the only "
                            f"matching memories that are still current are the "
                            f"ones in use now - an earlier value was superseded "
                            f"when it was replaced and is already recalled into "
                            f"no chat. Nothing was closed. Closing the current "
                            f"one is a different request and is made without the "
                            f"word 'old'"),
                    "utterances_updated": [], "utterances_retracted": [],
                    "as_of": now, "threshold": threshold, "max": limit,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                }
            if held_back:
                log.info("retraction user=%s: %d candidate(s) held back as an "
                         "EARLIER value (%s); %d carried out on other words",
                         user_id, len(held_back), ",".join(stale[:4]), len(chosen))

    if ambiguous:
        # NOTHING IS CLOSED AND THE USER IS ASKED. `how: "ambiguous"` is a 200 with
        # `count: 0` and the candidates, so the caller can put "do you want me to
        # forget: ...?" on the turn - which is the only honest answer when the
        # words the user gave fit more than one memory.
        if counters is not None:
            counters["retract_ambiguous"] = counters.get("retract_ambiguous", 0) + 1
        log.info("retraction user=%s is AMBIGUOUS on ordinary words %s: %d "
                 "candidates, nothing closed", user_id, ",".join(tokens[:6]) or "-",
                 len(ambiguous))
        return {
            "user_id": user_id, "text": (text or "")[:300], "how": "ambiguous",
            "count": 0, "retracted": [], "already_retracted": [],
            "tokens": tokens, "scanned": len(points),
            "candidates": [_out(c["point"], c.get("hits")) for c in ambiguous],
            "why": ("the words in this withdrawal fit more than one stored fact "
                    "and name none of them, so nothing was closed - ask the user "
                    "which one they mean"),
            "utterances_updated": [], "utterances_retracted": [],
            "as_of": now, "threshold": threshold, "max": limit,
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }

    retracted, already, cascaded = [], [], {"updated": [], "retracted": []}
    for item in chosen:
        point = item["point"]
        payload = point.get("payload") or {}
        point_id = str(point.get("id"))
        if payload.get("retracted"):
            already.append(point_id)
            continue
        await store.set_payload(
            cfg.collection_memory, [point_id],
            {"valid_to": now, "retracted": True, "retracted_at": now,
             "retracted_by": user_id},
        )
        retracted.append(_out(point, item.get("hits")))
        if counters is not None:
            counters["facts_retracted"] = counters.get("facts_retracted", 0) + 1
        # The quotes that existed only to explain this fact go with it - the same
        # rule `DELETE /v1/memory/facts/{id}` has had.
        if cascade is not None and (payload.get("kind") != store_mod.UTTERANCE_KIND):
            try:
                out = await cascade(cfg, user_id, point_id, now)
            except Exception as exc:  # noqa: BLE001 - the fact IS retracted
                log.warning("retract: utterance cascade failed for %s: %s",
                            point_id, exc)
                out = {}
            cascaded["updated"].extend(out.get("utterances_updated") or [])
            cascaded["retracted"].extend(out.get("utterances_retracted") or [])

    if counters is not None:
        counters["retract_calls"] = counters.get("retract_calls", 0) + 1
        counters["retract_hits"] = counters.get("retract_hits", 0) + len(retracted)
        if retracted:
            counters[f"retract_{how}"] = counters.get(f"retract_{how}", 0) + 1
        else:
            counters["retract_misses"] = counters.get("retract_misses", 0) + 1

    everything = how == "everything"
    episodes_out = None
    if everything:
        try:
            episodes_out = await _episodes().close_user_episodes(
                cfg, store, counters, user_id=user_id, now=now)
        except Exception as exc:  # noqa: BLE001 - the points ARE closed
            log.warning("retract: the episodes of %s were not closed on 'forget "
                        "everything': %s: %s", user_id, type(exc).__name__, exc)
            episodes_out = {"error": f"{type(exc).__name__}: {exc}"}
    # a forget that closed nothing says so - `nothing_matched` (the
    # filter's `memory: nothing stored matched`); `none` was the same answer.
    if not retracted and how in ("none", "lexical", "semantic"):
        how = "nothing_matched"

    took = round((time.time() - t0) * 1000, 1)
    log.info(
        "retraction user=%s how=%s tokens=%s scanned=%d retracted=%d already=%d "
        "cascade=%d episodes=%s ms=%s", user_id, how, ",".join(tokens[:8]) or "-",
        len(points), len(retracted), len(already), len(cascaded["retracted"]),
        (f"{len(episodes_out.get('closed') or [])} closed (everything)"
         if isinstance(episodes_out, dict) else "-"), took,
    )
    return {
        "user_id": user_id,
        "text": (text or "")[:300],
        "how": how,
        "count": len(retracted),
        "facts": len([r for r in retracted if r.get("kind") != "utterance"]),
        "quotes": len([r for r in retracted if r.get("kind") == "utterance"]),
        "retracted": retracted,
        "already_retracted": already,
        "tokens": tokens,
        "scanned": len(points),
        "utterances_updated": cascaded["updated"],
        "utterances_retracted": cascaded["retracted"],
        # the episodes "forget everything ... confirmed" closed; None for
        # every other forget, which touches no episode
        "episodes": episodes_out,
        # the words that ASKED - never a new request after "and"
        "withdrawal_text": (retraction_text(wtext or "") if wtext else "")[:300],
        # nothing is ever stored by a forget - `updated` is always
        # empty; an update-shaped forget answers `updated_pending` and names
        # the `attribute` it closed
        "updated": updated,
        "attribute": (" ".join(update["words"]) if update is not None else None),
        "as_of": now,
        "threshold": threshold,
        "max": limit,
        "latency_ms": took,
    }
