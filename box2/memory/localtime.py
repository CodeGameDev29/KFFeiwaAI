"""

Every instant this engine writes is UTC and must stay that way: an interval store
whose timestamps mean different things at different times of year cannot be
reasoned about at all, and `valid_from`/`valid_to` are compared as strings by
Qdrant filters that would break the moment an offset appeared in them.

The case it exists for. In a zone whose local evening is already the next UTC
date - `Pacific/Rimrock`, an invented zone with exactly that property - a fact
written late in the local day stamped itself with the next day, and it reached
the prompt as `valid from` the day after the platform's own date line. The
model's visible reasoning concluded the memory was not yet valid, and it
answered the user the single word `unknown` - with the correct answer already
drafted in the same panel. Whether a person got their own fact back was a coin
toss; rendering the stamp in the same zone as the date line is what makes the
reading deterministic.

So STORAGE stays UTC and RENDERING is local, in the same zone and with the same
fallback as `feiwa_router_pipe.platform_now`, which is what writes the date line
those stamps are read beside.

WHY IT IS ITS OWN MODULE. Four places render a stored instant into text a model
reads - `recall.render_line` (the recall block), `extract.render_facts` (the
"stored already" list in the extraction prompt), `adjudicate.render_item` (the
same for the adjudicator) and the Open WebUI filter's fallback block - and they
must agree, because the model sees two of them in one call. `extract.py` and
`adjudicate.py` are pure by design (`json` and `re` between them, importable on
their own by the tests), so the shared helper has to be importable without
dragging in the store, the encoders or langgraph. This module imports nothing
outside the standard library and nothing from this package.

The Open WebUI filter is a fifth renderer and is a single file pasted into a
database row: it carries a COPY of `DEFAULT_TIMEZONE`, `local_date`,
`local_moment` and `stamp`, kept in step by the engine's test suite.
"""
from __future__ import annotations

import datetime

try:  # stdlib since 3.9; the zone DATA can still be missing on Windows
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover - only reachable on a very old build
    ZoneInfo = None

#: The platform's own zone. An empty name means the HOST's own local zone -
#: the existing fallback, not UTC. Spelled here, in `recall.py`'s re-export, in
#: `MemoryConfig.timezone` (`MEMORY_TIMEZONE`) and in the filter, because the
#: date line the model reads these stamps beside is written from the router's
#: copy of the same name.
DEFAULT_TIMEZONE = ""

#: A stamp inside this window of "now" is rendered as today/yesterday rather
#: than as a date: what a person means by "I told you that today".
RECENT_SECONDS = 24 * 60 * 60


def zone(timezone=DEFAULT_TIMEZONE):
    """A tzinfo for an IANA name, a tzinfo passed straight through, or None.

    The zone DATA is not shipped with Python on every build, so a name that
    cannot be resolved returns None and the rendering falls back to the host's
    own local zone - never UTC: rendering UTC is the bug this module is here
    to fix."""
    if isinstance(timezone, datetime.tzinfo):
        return timezone
    name = str(timezone or "").strip()
    if not name or ZoneInfo is None:
        return None
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001 - a missing zone is not a broken prompt
        return None


def _convert(moment, timezone):
    """One aware instant in the platform's zone, or in the host's own.

    """
    here = zone(timezone)
    try:
        return moment.astimezone(here) if here is not None else moment.astimezone()
    except Exception:  # noqa: BLE001 - never fail a prompt over a clock
        return moment


def parse(iso: str):
    """One stored RFC3339/ISO instant as an aware datetime, or None.

    `Z` is not accepted by `fromisoformat` before 3.11 and this engine's venv is
    3.12, but the tests run under the box python: spell it out rather than
    depend on which one is reading the file. A naive value is UTC, because that
    is what everything in this store is."""
    raw = str(iso or "").strip()
    if not raw:
        return None
    text = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        moment = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    return moment


def _now(now=None):
    if isinstance(now, datetime.datetime):
        return (now.replace(tzinfo=datetime.timezone.utc)
                if now.tzinfo is None else now)
    return datetime.datetime.now(datetime.timezone.utc)


def local_date(iso: str, timezone=DEFAULT_TIMEZONE, now=None) -> str:
    """A stored UTC instant as the DATE it was on in the platform's own zone.

    """
    raw = str(iso or "")
    if not raw:
        return ""
    moment = parse(raw)
    if moment is None:
        return raw[:10]
    moment, today = _convert(moment, timezone), _convert(_now(now), timezone)
    return min(moment.date(), today.date()).isoformat()


def local_moment(iso: str, timezone=DEFAULT_TIMEZONE, now=None) -> tuple:
    """`(kind, text)` for one stored instant, in the platform's zone.


    Today and yesterday are BOTH tests: inside 24 hours AND on the local
    calendar day. 25 hours ago is a date, and so is a stamp from "yesterday" that
    is really three days old because a clock jumped."""
    raw = str(iso or "")
    if not raw:
        return ("date", "")
    moment = parse(raw)
    if moment is None:
        return ("date", raw[:10])
    moment, today = _convert(moment, timezone), _convert(_now(now), timezone)
    delta = (today - moment).total_seconds()
    if delta < 0:
        return ("today", "")
    if delta < RECENT_SECONDS:
        if moment.date() == today.date():
            return ("today", moment.strftime("%H:%M"))
        if moment.date() == today.date() - datetime.timedelta(days=1):
            return ("yesterday", "")
    return ("date", min(moment.date(), today.date()).isoformat())


def stamp(iso: str, timezone=DEFAULT_TIMEZONE, now=None,
          verb: str = "valid from", recent: str = "stored") -> str:
    """The parenthetical a model reads, without its brackets.


    The two verbs are separate because the recent form is about the WRITE ("you
    told me this today") and the dated form is about the interval ("this has
    been true since"). A withdrawal passes the same word for both."""
    kind, text = local_moment(iso, timezone, now)
    if kind == "today":
        return f"{recent} today {text}".strip()
    if kind == "yesterday":
        return f"{recent} yesterday"
    return f"{verb} {text}" if text else ""
