"""Credential shapes, masked before anything is written into `feiwa_memory`.


WHAT IS MASKED, AND WHAT DELIBERATELY IS NOT. Credential shapes only — the
vendor-prefixed keys, `KEY=value` assignments and the prose form
*"my … password is …"*. The knowledge base's scan also masks e-mail addresses,
telephone numbers and any run of nine or more digits, and those are RIGHT for a
corpus being quoted back to somebody and WRONG here: "my number is 123-555-0123"
is a fact about the user that they may perfectly well want remembered, and
memory is per-user — the person the memory is about is the only person who can
ever read it. A credential is different in kind: it is not a fact about the user,
it is an access token that happens to have been typed in a chat.

WHERE IT RUNS. `WritePath.observe`, before the turn reaches the durable queue —
so the secret is never written to the queue database either — and again at commit
as a belt, over the statement, object and source span, because a directive pass
may lift a sentence out of an attached document that the turn itself never
carried.

ONE SOURCE OF TRUTH FOR THE SHAPES. The patterns are `box2/rag/box2_redact.py`'s,
imported by path when that file is present (it is stdlib-only and importable from
anywhere), so a shape added for the knowledge base is a shape memory gains too.
The fallback list below is the same credential subset, kept so the engine still
refuses a secret on a box where `box2/rag` has not been set up.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

MARK = "[REDACTED]"

# The knowledge base's classes that are CREDENTIALS. `long numeric run` is
# deliberately excluded (see the module docstring), as are the e-mail, phone and
# vault-reference classes.
NOT_A_CREDENTIAL = frozenset({
    "long numeric run", "e-mail address", "phone number",
    "password manager reference", "password-manager CLI/file",
})


def _borrowed_patterns() -> list[tuple]:
    """`box2/rag/box2_redact.py`'s credential patterns, or [] when it is absent."""
    path = Path(__file__).resolve().parents[1] / "rag" / "box2_redact.py"
    if not path.exists():
        return []
    try:
        spec = importlib.util.spec_from_file_location("feiwa_box2_redact", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        mark = getattr(module, "MARK_SECRET", MARK)
        return [
            (name, pat, repl)
            for name, pat, repl in getattr(module, "PASSAGE_REDACTORS", [])
            if repl == mark and name not in NOT_A_CREDENTIAL
        ]
    except Exception:  # noqa: BLE001 - a redactor that cannot load must not stop
        return []      # the engine; the fallback list below covers it

# The same shapes, for a box where box2/rag has not been set up. Vendor-published
# prefixes only, so none of them can fire on prose.
FALLBACK_PATTERNS: list[tuple] = [
    ("sk-ant key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}"), MARK),
    ("sk/pk/rk key", re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}"), MARK),
    ("github token", re.compile(
        r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"), MARK),
    ("slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"), MARK),
    ("AWS AKIA", re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"), MARK),
    ("JWT/Discord 3-part", re.compile(
        r"\b[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{20,}\b"), MARK),
    ("stripe-style key", re.compile(
        r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{8,}|\bwhsec_[A-Za-z0-9]{16,}"),
     MARK),
    ("google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), MARK),
    ("huggingface token", re.compile(r"\bhf_[A-Za-z0-9]{30,}"), MARK),
    ("KEY=value assignment", re.compile(
        r"(?i)\b[a-z0-9_.\-]*"
        r"(?:password|passwd|pwd|passphrase|secret|token|api[_-]?key|apikey"
        r"|access[_-]?key|private[_-]?key|client[_-]?secret|credentials?)"
        r"\b[ \t]*[:=][ \t]*(?!\[)[\"'`]?[^\s\"',;]{6,}"), MARK),
]

# ...and the shape the knowledge base has no reason to carry and memory does: a
# person TELLING the platform a credential, in prose.
#
#   "my wifi password is hunter2"        -> the value is masked
#   "the api key is sk-live-…"           -> masked by the vendor rules above too
#   'my passphrase is "correct horse"'   -> a quoted value is always masked
#
# The bar for masking an UNQUOTED value is deliberately high, because a false
# positive damages a real memory: the value must carry a digit or a symbol, or be
# a long mixed-case run. "my password is stored in 1Password" therefore keeps
# every word — `stored` is prose — while "hunter2" does not.
_PROSE_KEYWORD = (
    r"(?:pass(?:word|phrase|code)|api[ _-]?key|access[ _-]?key|secret[ _-]?key"
    r"|secret|token|pin(?:[ _-]?code)?|licence key|license key|master key"
    r"|recovery code|seed phrase)"
)
_PROSE_QUOTED = re.compile(
    r"(?i)\b" + _PROSE_KEYWORD + r"\b(?:\s+\w+){0,2}?\s+(?:is|was|=)\s+"
    r"[\"'`](?P<value>[^\"'`\r\n]{3,80})[\"'`]"
)
_PROSE_BARE = re.compile(
    r"(?i)\b" + _PROSE_KEYWORD + r"\b(?:\s+\w+){0,2}?\s+(?:is|was|=)\s+"
    r"(?P<value>(?=\S*(?:[0-9]|[!@#$%^&*_+=./\\|~-]))[^\s\"',;]{4,80}"
    r"|[A-Za-z]{10,80}(?=[\s.,;]|$))"
)


# ------------------------------------------------ the NEVER list's NUMBERS
#
# Each shape is masked with its CLASS, so a candidate the model builds from the
# masked turn still says what it was, and `never_shape` can refuse it at the
# writer's claim site whether it arrives raw (a number lifted from an attached
# document, which observe never masks) or masked. A shape needs a CUE WORD or a
# checksum - phone numbers, e-mail addresses and bare digit runs stay unmasked, for
# the reason the module docstring gives. Their own list, applied in `redact()`, and
# NOT in `FALLBACK_PATTERNS` (which is inert on Box 2, because `patterns()` returns
# the borrowed list OR the fallback).
NEVER_MARKS = {"government_id": "[REDACTED:government_id]",
               "financial_account": "[REDACTED:financial_account]"}
NEVER_CLASSES = {  # found-class -> never category
    "government ID number": "government_id",
    "payment card number": "financial_account",
    "IBAN": "financial_account",
    "bank account number": "financial_account",
}
_ID_GROUP = r"[A-Za-z]{0,3}\d[A-Za-z0-9]*"
_ID_VALUE = r"(?P<value>" + _ID_GROUP + r"(?:[ -]" + _ID_GROUP + r")*)"
_CONNECT = r"(?:\s*(?:number|num|no\.|no|is|was|reads)\b|\s*[:#=])*\s*"
_GOV_CUE = (r"\b(?:S\.?I\.?N\.?|social\s+insurance(?:\s+number)?|SSN|social\s+security"
            r"(?:\s+number)?|passport|driver'?s?\s+licen[cs]e|driving\s+licen[cs]e"
            r"|health\s+card)(?![A-Za-z])")
_GOV_ID = re.compile(_GOV_CUE + _CONNECT + _ID_VALUE, re.I)
_BANK_CUE = (r"\b(?:(?:bank|chequing|checking|savings|current|deposit)\s+(?:account\s*)?"
             r"(?:number|num|no\.?|#)?|(?:account|acct|transit|routing|institution)\s*"
             r"(?:number|num|no\.?|#))")
_BANK_VALUE = r"(?P<value>\d[\d -]{3,}\d)"
_BANK_ACCOUNT = re.compile(_BANK_CUE + _CONNECT + _BANK_VALUE, re.I)
_CARD = re.compile(r"(?<![\w-])(?P<value>\d(?:[ -]?\d){12,18})(?![\w-])")
_IBAN = re.compile(r"(?<![A-Za-z0-9])(?P<value>[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30})"
                   r"(?![A-Za-z0-9])")
_MASKED = re.compile(r"redacted[:\s_-]*(government[\s_-]*id|financial[\s_-]*account)", re.I)


def _digits(value: str) -> int:
    return sum(c.isdigit() for c in value)


def _luhn(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _iban_ok(value: str) -> bool:
    s = value.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    moved = s[4:] + s[:4]
    try:
        n = int("".join(str(int(c, 36)) for c in moved))
    except ValueError:
        return False
    return n % 97 == 1


# (class, pattern, accept(value) -> bool, category)
NEVER_PATTERNS: list[tuple] = [
    ("government ID number", _GOV_ID, lambda v: _digits(v) >= 5, "government_id"),
    ("bank account number", _BANK_ACCOUNT, lambda v: _digits(v) >= 5, "financial_account"),
    ("IBAN", _IBAN, _iban_ok, "financial_account"),
    ("payment card number", _CARD, _luhn, "financial_account"),
]


def _mask_never(text: str) -> tuple[str, dict]:
    found: dict = {}
    out = text
    for name, pattern, accept, category in NEVER_PATTERNS:
        hits = 0

        def repl(m, accept=accept, category=category):
            nonlocal hits
            value = m.group("value")
            if "REDACTED" in value.upper() or not accept(value):
                return m.group(0)
            hits += 1
            whole, base = m.group(0), m.start(0)
            head = whole[: m.start("value") - base]
            tail = whole[m.end("value") - base:]
            return head + NEVER_MARKS[category] + tail

        out = pattern.sub(repl, out)
        if hits:
            found[name] = found.get(name, 0) + hits
    return out, found


def never_shape(text: str | None) -> str | None:
    """The never-list category a text carries as a NUMBER, raw or already masked -
    `government_id` | `financial_account` - or None. Pure; never raises."""
    if not text:
        return None
    try:
        m = _MASKED.search(text)
        if m:
            return ("government_id" if m.group(1).lower().startswith("government")
                    else "financial_account")
        _, found = _mask_never(text)
        for name in found:
            return NEVER_CLASSES.get(name)
    except Exception:  # noqa: BLE001 - a scan that fails must not stop a write
        return None
    return None


def never_categories(found: dict | None) -> list[str]:
    """The never-list categories among `redact()`'s found classes, sorted."""
    return sorted({NEVER_CLASSES[k] for k in (found or {}) if k in NEVER_CLASSES})


def credential_count(found: dict | None) -> int:
    """`count()` without the never-list numbers - a SIN is not a secret redacted."""
    return int(sum(v for k, v in (found or {}).items() if k not in NEVER_CLASSES))


def _mask_group(pattern: re.Pattern, text: str) -> tuple[str, int]:
    """Replace only the `value` group, so the sentence still reads as a sentence:
    "my wifi password is [REDACTED]" tells the user exactly what happened."""
    hits = 0

    def repl(m):
        nonlocal hits
        if MARK in m.group("value"):
            return m.group(0)       # already masked by an earlier pass
        hits += 1
        whole, base = m.group(0), m.start(0)
        head = whole[: m.start("value") - base]
        tail = whole[m.end("value") - base:]   # the closing quote, if there was one
        return head + MARK + tail

    return pattern.sub(repl, text), hits


def patterns() -> list[tuple]:
    borrowed = _borrowed_patterns()
    return borrowed or list(FALLBACK_PATTERNS)


def redact(text: str) -> tuple[str, dict]:
    """`(text with every credential shape masked, {class: count})`.

    Never raises and never returns None: a scan that fails must not stop a write,
    and a write that is not scanned must not happen either — so the failure mode
    is "the text is returned unchanged and the counts are empty", which is what
    the caller already handles."""
    if not text:
        return text, {}
    out = text
    found: dict = {}
    try:
        for name, pat, mark in patterns():
            new = pat.sub(mark, out)
            if new != out:
                found[name] = found.get(name, 0) + 1
                out = new
        for name, pat in (("credential stated in prose", _PROSE_QUOTED),
                          ("credential stated in prose", _PROSE_BARE)):
            new, hits = _mask_group(pat, out)
            if hits:
                found[name] = found.get(name, 0) + hits
                out = new
        # the never list's numbers, each masked with its class
        out, never = _mask_never(out)
        for name, n in never.items():
            found[name] = found.get(name, 0) + n
    except Exception:  # noqa: BLE001 - see the docstring
        return text, {}
    return out, found


def has_secret(text: str) -> bool:
    return bool(credential_count(redact(text)[1]))


def count(found: dict | None) -> int:
    return int(sum((found or {}).values()))
