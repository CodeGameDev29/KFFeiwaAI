"""
WHAT, per surface, and only when the request's `model` is one of the role names (ROLE_NAMES, exact match):
  leading run   every system/developer message BEFORE the first other message is merged into ONE leading
                system message (/v1/chat/completions: one `system` message; /v1/messages: the top-level
                `system` field; /v1/responses: the `instructions` string), in order, content kept.
  later ones    each system/developer message AFTER that becomes a USER message IN PLACE, its content kept and
                prefixed by an operator note - LiteLLM's own wording for the same conversion on Anthropic
                upstreams (messages/transformation.py `_CONVERTED_SYSTEM_NOTE`, :163-165):
                "Operator note (not from the user): the following was originally a mid-conversation
                system-role reminder." In place keeps the order of the conversation and keeps every byte
                before it unchanged (the prompt prefix the backend may cache). A note that would land between
                a tool call and its result is placed right after the result(s) instead, so a call is never
                split from its result.
  tool_choice   per the role's backend (ROLE_BACKEND, see the section below): NInfer roles - a forced choice ->
                `auto` (named: + `tools` narrowed to that name; unchanged when the name is not offered) + one
                operator note as the last user turn, and `parallel_tool_calls: false` dropped; the other roles -
                tool fields untouched.
  nothing else  a request with no such message - and EVERY request on any other model name (`feiwa`,
                `primary`, the image lanes, ...) - is returned as the very same object,
                untouched. If the hook itself fails, it logs and returns the request untouched (fail open:
                the backend then answers as it does without the hook).
Why the user-note rather than folding a late message into the leading one: Box 1's template accepts both, but
folding would move the text to the top of the conversation (order lost) and change the cached prefix of every
later turn; the in-place note keeps both. Measured offline (box2/scripts/verify_w5_messages_offline.py, rows Y,
Y2, Y3, Y4 on the pinned image) and pinned by box2/tests/test_13_w5_client_compat.py.

WIRING. box2/gateway/config.yaml `litellm_settings.callbacks: ["w5_client_compat.handler"]`; LiteLLM loads the
module from the config file's directory (proxy/types_utils/utils.py get_instance_fn :39-50), so the
container deployment mounts this file at /app/w5_client_compat.py next to /app/config.yaml. A new bind mount
needs `up -d --force-recreate --no-deps litellm`; `docker restart` does not add a mount. The proxy calls
`async_pre_call_hook` once per request, before routing, with call_type = the route type:
"acompletion" (/v1/chat/completions), "anthropic_messages" (/v1/messages), "aresponses" (/v1/responses) -
proxy/common_request_processing.py :1973-1977, proxy_server.py :10573,
anthropic_endpoints/endpoints.py :102, response_api_endpoints/endpoints.py :291/:353/:616.
`data["model"]` is still the requested name there.

Rollback: remove the `callbacks` line (the mount may stay - an unreferenced file is inert) and recreate. The
third fix alone: W5_SPLIT_STREAMED_TOOL_CALLS=0 in the litellm container's environment, then recreate. The sixth: W5_TEXT_TOOL_CALLS=0 (or `offered` for its narrow form). The eighth: XHIGH_27B=0 (its cap allowance alone: XHIGH_REASONING_ALLOWANCE=0). Each then recreate.
"""
from __future__ import annotations

import contextvars
import copy
import importlib
import json
import logging
import os
import re
import uuid
from collections import deque
from typing import Any

try:  # inside the gateway container
    from litellm.integrations.custom_logger import CustomLogger
except ImportError:  # offline tests on the host have no litellm; the logic below needs none of it
    class CustomLogger:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

ROLE_NAMES = frozenset({"feiwa-exec", "feiwa-judge", "feiwa-fast", "feiwa-plan-q", "feiwa-judge-b3"})
SYSTEM_ROLES = ("system", "developer")
NOTE = "Operator note (not from the user): the following was originally a mid-conversation {role}-role reminder."
SEP = "\n\n"
CHAT_CALLS = frozenset({"acompletion", "completion"})
MESSAGES_CALLS = frozenset({"anthropic_messages"})
RESPONSES_CALLS = frozenset({"aresponses", "responses"})
TEXT_PART_TYPES = ("text", "input_text", "output_text")

log = logging.getLogger("w5_client_compat")


def _note(role: Any) -> str:
    return NOTE.format(role=role if role in SYSTEM_ROLES else "system")


def _is_sys(m: Any) -> bool:
    return isinstance(m, dict) and m.get("role") in SYSTEM_ROLES


def _has_sys(items: Any) -> bool:
    return isinstance(items, list) and any(_is_sys(m) for m in items)


def _merge_contents(contents: list, text_type: str = "text") -> Any:
    """Several contents -> one, in order. All strings -> one string joined by a blank line; otherwise a parts
    list (a string becomes one text part) with a blank-line text part between sources. Empty sources drop."""
    contents = [c for c in contents if c not in (None, "", [])]
    if not contents:
        return ""
    if all(isinstance(c, str) for c in contents):
        return SEP.join(contents)
    parts: list = []
    for c in contents:
        if parts:
            parts.append({"type": text_type, "text": SEP})
        parts.extend(list(c) if isinstance(c, list) else [{"type": text_type, "text": str(c)}])
    return parts


def _as_note(content: Any, role: Any, text_type: str = "text") -> Any:
    """A system/developer content -> the content of the user message that replaces it: the note first, then
    the original content unchanged (a string stays a string, a parts list stays a parts list)."""
    note = _note(role)
    if isinstance(content, list):
        return [{"type": text_type, "text": note}] + list(content)
    if content in (None, ""):
        return note
    if isinstance(content, str):
        return note + SEP + content
    return [{"type": text_type, "text": note}, content]


def _never(_m: Any) -> bool:
    return False


def _rebuild(rest: list, convert, holds_note, flush_before=_never, flush_after=_never, is_sys=_is_sys) -> list:
    """Walk the messages after the leading run. A system/developer message becomes a converted note in place,
    unless the next non-system message `holds_note` (a tool result that must follow its call): then the note
    waits and is written before the first message `flush_before` names (chat and Responses: the first one after
    the run of results) or right after the one `flush_after` names (Anthropic: the tool_result turn itself)."""
    out: list = []
    pending: list = []
    for i, m in enumerate(rest):
        if is_sys(m):
            nxt = next((x for x in rest[i + 1:] if not is_sys(x)), None)
            if nxt is not None and holds_note(nxt):
                pending.append(convert(m))
            else:
                out.extend(pending)
                pending = []
                out.append(convert(m))
            continue
        if pending and flush_before(m):
            out.extend(pending)
            pending = []
        out.append(m)
        if pending and flush_after(m):
            out.extend(pending)
            pending = []
    out.extend(pending)
    return out


# ------------------------------------------------------------------------- /v1/chat/completions (OpenAI shape)


def _is_tool(m: Any) -> bool:
    return isinstance(m, dict) and m.get("role") == "tool"


def normalize_chat(data: dict) -> bool:
    msgs = data.get("messages")
    if not _has_sys(msgs):
        return False
    lead = 0
    while lead < len(msgs) and _is_sys(msgs[lead]):
        lead += 1
    head = msgs[:lead]
    if not head:
        new_head: list = []
    elif len(head) == 1 and head[0].get("role") == "system":
        new_head = [head[0]]  # the one shape the template takes as it is: the same object
    else:  # several, or a `developer` (the template knows no such role): one `system` message
        new_head = [{**head[0], "role": "system", "content": _merge_contents([m.get("content") for m in head])}]

    def convert(m: dict) -> dict:
        return {"role": "user", "content": _as_note(m.get("content"), m.get("role"))}

    # a call's results are `tool` messages right after the assistant's tool_calls: a note waits behind them
    new = new_head + _rebuild(msgs[lead:], convert, holds_note=_is_tool, flush_before=lambda m: not _is_tool(m))
    if len(new) == len(msgs) and all(x is y for x, y in zip(new, msgs)):
        return False
    data["messages"] = new
    return True


# ------------------------------------------------------------------------------ /v1/messages (Anthropic shape)


def _opens_with_tool_result(m: Any) -> bool:
    c = m.get("content") if isinstance(m, dict) and m.get("role") == "user" else None
    return isinstance(c, list) and bool(c) and isinstance(c[0], dict) and c[0].get("type") == "tool_result"


def _blocks(content: Any) -> list:
    if content in (None, "", []):
        return []
    if isinstance(content, list):
        return list(content)
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [content]


def normalize_messages(data: dict) -> bool:
    msgs = data.get("messages")
    if not _has_sys(msgs):
        return False
    lead = 0
    while lead < len(msgs) and _is_sys(msgs[lead]):
        lead += 1
    head = msgs[:lead]
    system = data.get("system")
    if head:  # a leading run joins the top-level `system`, after what it already holds
        sources = [s for s in [system] + [m.get("content") for m in head] if s not in (None, "", [])]
        if all(isinstance(s, str) for s in sources):
            system = SEP.join(sources)
        else:
            system = []
            for s in sources:
                if system:
                    system.append({"type": "text", "text": SEP})
                system.extend(_blocks(s))

    def convert(m: dict) -> dict:
        return {"role": "user", "content": [{"type": "text", "text": _note(m.get("role"))}] + _blocks(m.get("content"))}

    # Anthropic carries a call's results in ONE user turn that opens with tool_result blocks: a note wedged
    # between the tool_use turn and that turn goes right after it (LiteLLM's own rule, transformation.py :180-213).
    new = _rebuild(msgs[lead:], convert, holds_note=_opens_with_tool_result, flush_after=lambda m: True)
    if head:
        if system in (None, "", []):
            data.pop("system", None)
        else:
            data["system"] = system
    data["messages"] = new
    return True


# ------------------------------------------------------------------------------ /v1/responses (Responses shape)


def _is_sys_item(i: Any) -> bool:
    return _is_sys(i) and i.get("type", "message") == "message"


def _is_call_output(i: Any) -> bool:
    return isinstance(i, dict) and i.get("type") == "function_call_output"


def _text_only(content: Any) -> str | None:
    """The text of a content that is only text; None when it carries anything else (it is then not folded into
    the `instructions` string, which would lose it, but converted to a user note like a later message)."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") in TEXT_PART_TYPES for p in content):
        return "".join(str(p.get("text", "")) for p in content)
    return None


def normalize_responses(data: dict) -> bool:
    items = data.get("input")
    if not isinstance(items, list) or not any(_is_sys_item(i) for i in items):
        return False
    lead = 0
    folded: list = []
    while lead < len(items) and _is_sys_item(items[lead]):
        t = _text_only(items[lead].get("content"))
        if t is None:
            break
        folded.append(t)
        lead += 1

    def convert(i: dict) -> dict:
        return {"type": "message", "role": "user", "content": _as_note(i.get("content"), i.get("role"), "input_text")}

    # the bridge turns a function_call_output into a `tool` message after the call: a note waits behind them
    new = _rebuild(items[lead:], convert, holds_note=_is_call_output, flush_before=lambda i: not _is_call_output(i),
                   is_sys=_is_sys_item)
    folded = [t for t in folded if t]
    if folded:
        base = data.get("instructions")
        data["instructions"] = SEP.join(([base] if isinstance(base, str) and base else []) + folded)
    data["input"] = new
    return True



ROLE_BACKEND = {  # = box2/gateway/config.yaml: the api_base each role deployment / alias resolves to
    "feiwa-exec": "ninfer",          # http://box1:8000/v1 (`primary` on Box 1)
    "feiwa-judge": "ninfer",         # http://box1:8000/v1
    "feiwa-plan-q": "ninfer",        # http://box1:8000/v1 - the feiwa-judge deployment, reused as the planner
    "feiwa-fast": "vllm",            # http://127.0.0.1:8100/v1 (`fallback`)
    "feiwa-judge-b3": "mlx",         # http://box3:8003/v1 (`primary-box3`'s backend, Box 3's warm 27B)
}
BACKEND_API_BASE = {"ninfer": "http://box1:8000/v1",
                    "vllm": "http://127.0.0.1:8100/v1",
                    "mlx": "http://box3:8003/v1"}  # pinned against config.yaml by test_13_w5_client_compat.py
FORCE_TO_AUTO = frozenset({"ninfer"})       # backends that take only `auto`: a forced choice is mapped to it
DROP_PARALLEL_FALSE = frozenset({"ninfer"})  # backends that refuse parallel_tool_calls=false
TOOL_NOTE_NAMED = "Operator note (not from the user): you must call the tool {name} now."
TOOL_NOTE_ANY = "Operator note (not from the user): you must call one of the offered tools now."
RESPONSES_NAMELESS_FORCED = ("required", "any", "tool", "function", "custom")


def _tool_name(tool: Any, kind: str) -> Any:
    if not isinstance(tool, dict):
        return None
    if kind == "anthropic":  # {"name": X, "input_schema": ...} (server tools carry a name too)
        return tool.get("name")
    fn = tool.get("function")  # chat: {"type": "function", "function": {"name": X}}; Responses: flat {"name": X}
    return fn.get("name") if isinstance(fn, dict) and fn.get("name") else tool.get("name")


def _forced_name(choice: Any, kind: str) -> Any:
    if not isinstance(choice, dict):
        return None
    if kind == "anthropic":
        return choice.get("name") if choice.get("type") == "tool" else None
    if choice.get("type") not in ("function", "custom"):
        return None
    for holder in (choice.get("function"), choice.get("custom")):
        if isinstance(holder, dict) and holder.get("name"):
            return holder["name"]
    return choice.get("name")


def _forced_any(choice: Any, kind: str) -> bool:
    """A forced choice that names no tool ("call one of them")."""
    if kind == "anthropic":
        return isinstance(choice, dict) and choice.get("type") == "any"
    if choice == "required":
        return True
    return (kind == "responses" and isinstance(choice, dict) and choice.get("type") in RESPONSES_NAMELESS_FORCED
            and not _forced_name(choice, kind))


def _note_message(text: str, kind: str) -> dict:
    if kind == "anthropic":
        return {"role": "user", "content": [{"type": "text", "text": text}]}
    if kind == "responses":
        return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
    return {"role": "user", "content": text}


def _add_note(data: dict, text: str, kind: str) -> None:
    key = "input" if kind == "responses" else "messages"
    items = data.get(key)
    if kind == "responses" and isinstance(items, str):  # a bare string input is one user turn
        items = [_note_message(items, kind)]
    elif not isinstance(items, list):
        items = []
    else:
        items = list(items)
    note = _note_message(text, kind)
    last = items[-1] if items else None
    if isinstance(last, dict) and last.get("role") == "assistant" and last.get("type", "message") == "message":
        items.insert(len(items) - 1, note)  # an assistant prefill stays last
    else:
        items.append(note)
    data[key] = items


def map_forced_tool_choice(data: dict, kind: str) -> list:
    """`kind` = "anthropic" (/v1/messages), "chat" or "responses". Applies the role's backend policy (above) in
    place; returns what changed: [] or a subset of ["forced tool_choice", "parallel_tool_calls"]."""
    backend = ROLE_BACKEND.get(data.get("model"))
    done = []
    if backend in DROP_PARALLEL_FALSE and kind != "anthropic" and data.get("parallel_tool_calls") is False:
        del data["parallel_tool_calls"]
        done.append("parallel_tool_calls")
    if backend not in FORCE_TO_AUTO:
        return done
    choice = data.get("tool_choice")
    tools = data.get("tools")
    if not isinstance(tools, list) or not tools:
        return done
    name = _forced_name(choice, kind)
    if isinstance(name, str) and name:
        kept = [t for t in tools if _tool_name(t, kind) == name]
        if not kept:
            return done  # the forced tool is not offered: leave it, the backend answers the client's own error
        data["tools"] = kept
        note = TOOL_NOTE_NAMED.format(name=name)
    elif _forced_any(choice, kind):
        note = TOOL_NOTE_ANY
    else:
        return done
    if kind == "anthropic":
        new_choice: Any = {k: v for k, v in choice.items() if k != "name"}
        new_choice["type"] = "auto"
    else:
        new_choice = "auto"
    data["tool_choice"] = new_choice
    _add_note(data, note, kind)
    done.append("forced tool_choice")
    return done


INPUT_CAP_ENV = "W5_B3_INPUT_CAP"
INPUT_CAP_DEFAULT = 45056
INPUT_CAP_MODELS = frozenset({"feiwa-judge-b3"})
CL100K_PER_TRUE_FLOOR_PCT = 88   # cl100k tokens per true token, x100: measured min 0.883
CHARS_PER_TRUE_FLOOR_PCT = 278   # characters per true token, x100: measured min 2.789
IMAGE_TOKENS_EST = 1537        # ceil(1.10 x 1,397), the largest per-image cost measured on box3:8003
IMAGE_PLACEHOLDER = "<image>"  # an image part's data in the estimate copy (the request itself is never mutated)
_ENCODER: Any = None


class InputCapExceeded(Exception):
    """Raised from the pre-call hook; LiteLLM's proxy answers with `status_code` and this message."""
    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def input_cap() -> int | None:
    raw = os.environ.get(INPUT_CAP_ENV, str(INPUT_CAP_DEFAULT)).strip().lower()
    if raw in ("0", "off", "false", "no"):
        return None
    try:
        value = int(raw)
    except ValueError:
        return INPUT_CAP_DEFAULT
    return value if value > 0 else None


def _cl100k() -> Any:
    global _ENCODER
    if _ENCODER is None:
        try:
            try:  # LiteLLM points TIKTOKEN_CACHE_DIR at its bundled cl100k file (no network needed)
                from litellm.litellm_core_utils import default_encoding  # noqa: F401
            except ImportError:
                pass
            import tiktoken
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:  # no tiktoken / no encoding file: the character estimate below
            _ENCODER = False
    return _ENCODER or None


def _fold_image_parts(node: Any) -> int:
    """Count the image parts of a request structure and replace their DATA with IMAGE_PLACEHOLDER, in the shapes
    the clients send: chat {"type": "image_url", "image_url": {"url": "data:..."}} and its bare-string
    image_url form, anthropic {"type": "image", "source": {"type": "base64", "data": ...}} (a url source too),
    responses {"type": "input_image", "image_url": "data:..."}. A data: and an http URL count the same; a part
    whose shape declares an image but carries no data still counts (upper-side: a declared image costs at least
    the encoder's minimum). Mutates the structure it is given (the caller passes a copy) and walks every nesting
    (a tool_result content list included). Strings are left alone: a string content cannot carry an image part."""
    if isinstance(node, dict):
        kind = node.get("type")
        if kind in ("image_url", "input_image"):
            inner = node.get("image_url")
            if isinstance(inner, dict):
                inner["url"] = IMAGE_PLACEHOLDER
            elif "image_url" in node:
                node["image_url"] = IMAGE_PLACEHOLDER
            images = 1
        elif kind == "image":
            images = 1
            source = node.get("source")
            if isinstance(source, dict):
                for key in ("data", "url"):
                    if key in source:
                        source[key] = IMAGE_PLACEHOLDER
        else:
            images = 0
        for value in node.values():
            images += _fold_image_parts(value)
        return images
    if isinstance(node, list):
        return sum(_fold_image_parts(v) for v in node)
    return 0


def estimate_prompt_tokens(data: dict, kind: str, encoder: Any = "default") -> int:
    """An upper-side estimate of the request prompt's Qwen token count (see WHY/WHAT above). `encoder`: "default" =
    cl100k when available; None = the character estimate; anything with .encode() = that encoder. The image parts'
    data (base64 / data URLs) is folded to IMAGE_PLACEHOLDER in a deep copy of the request and counted
    IMAGE_TOKENS_EST per image - never the base64 text, and never a mutation of `data` itself."""
    if kind == "responses":
        parts = [data.get("instructions"), data.get("input"), data.get("tools")]
    else:
        parts = [data.get("system"), data.get("messages"), data.get("tools")]
    parts = copy.deepcopy(parts)            # the fold mutates this copy only (the request is never mutated)
    n_images = _fold_image_parts(parts)
    text = json.dumps(parts, ensure_ascii=False, default=str)
    enc = _cl100k() if encoder == "default" else encoder
    if enc is not None:
        return -(-len(enc.encode(text, disallowed_special=())) * 100 // CL100K_PER_TRUE_FLOOR_PCT) \
            + n_images * IMAGE_TOKENS_EST
    return -(-len(text) * 100 // CHARS_PER_TRUE_FLOOR_PCT) + n_images * IMAGE_TOKENS_EST


def check_input_cap(data: Any, call_type: Any, encoder: Any = "default") -> int | None:
    """Raise InputCapExceeded when a capped model's estimated prompt is above the cap; return the estimate (None when
    the model is not capped, the cap is off, or the request cannot be read)."""
    if not isinstance(data, dict) or data.get("model") not in INPUT_CAP_MODELS:
        return None
    cap = input_cap()
    if cap is None:
        return None
    k = str(getattr(call_type, "value", call_type))
    if k in CHAT_CALLS:
        kind = "chat"
    elif k in MESSAGES_CALLS:
        kind = "anthropic"
    elif k in RESPONSES_CALLS:
        kind = "responses"
    else:
        return None
    try:
        estimate = estimate_prompt_tokens(data, kind, encoder)
    except Exception:  # fail open: the backend's own ceiling still stands
        log.exception("w5_client_compat: input-cap estimate failed; request let through")
        return None
    if estimate > cap:
        raise InputCapExceeded(
            f"prompt is too long: about {estimate} tokens > {cap} maximum for {data.get('model')} (Box 3's 27B: the engine's context is 49,152 tokens, "
            f"but the gateway policy caps this deployment at {cap}; its estimate errs high). Send a shorter prompt (fewer or bounded file "
            f"reads), or use feiwa-judge (Box 1, 262,144 tokens).")
    return estimate



SPLIT_ENV = "W5_SPLIT_STREAMED_TOOL_CALLS"
SPLIT_MARK = "_w5_bl42_split"
_SPLITTER_PATH = "litellm.llms.anthropic.experimental_pass_through.adapters.streaming_iterator"


def _tool_call_name(tc: Any) -> Any:
    fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
    return fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)


def split_tool_call_chunk(chunk: Any, make_delta, copy_fn=copy.deepcopy, clear_usage=None) -> list:
    """One streamed chunk -> [chunk] unchanged, or one chunk per tool call when its single choice's delta carries
    two or more tool calls and one AFTER the first starts a new call (has a function name). Only a pure tool-call
    delta is split (no text / reasoning beside it, no finish_reason - the adapter's own splitter has peeled those
    off already); anything else is returned as it is."""
    choices = getattr(chunk, "choices", None) or ()
    if len(choices) != 1:
        return [chunk]
    choice = choices[0]
    if getattr(choice, "finish_reason", None) is not None:
        return [chunk]
    delta = getattr(choice, "delta", None)
    tool_calls = list(getattr(delta, "tool_calls", None) or ())
    if len(tool_calls) < 2 or not any(_tool_call_name(tc) for tc in tool_calls[1:]):
        return [chunk]
    if any(getattr(delta, f, None) for f in ("content", "reasoning_content", "thinking_blocks", "function_call")):
        return [chunk]
    role = getattr(delta, "role", None)
    pieces = []
    for i, tc in enumerate(tool_calls):
        piece = copy_fn(chunk)
        piece.choices[0].delta = make_delta(role=role if i == 0 else None, tool_calls=[copy_fn(tc)])
        if clear_usage is not None and i < len(tool_calls) - 1:
            clear_usage(piece)  # usage, if the chunk carries any, is counted once: on the last piece
        pieces.append(piece)
    return pieces


def install_stream_tool_call_split(splitter_cls: Any = None, delta_cls: Any = None) -> str:
    """Wrap `_CombinedChunkSplitter._split_by_payload_kind` (see above). Returns "installed", "already",
    "disabled" (kill switch), "unavailable" (no litellm: the host tests) or "failed" (unexpected layout; nothing
    patched, fail open)."""
    if os.environ.get(SPLIT_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return "disabled"
    try:
        if splitter_cls is None or delta_cls is None:
            try:
                si = importlib.import_module(_SPLITTER_PATH)
                from litellm.types.utils import Delta
            except ImportError:
                return "unavailable"
            splitter_cls = splitter_cls or getattr(si, "_CombinedChunkSplitter")
            delta_cls = delta_cls or Delta
        original = splitter_cls.__dict__["_split_by_payload_kind"]
        original = getattr(original, "__func__", original)
        if getattr(original, SPLIT_MARK, False):
            return "already"
        clear_usage = getattr(splitter_cls, "_clear_usage", None)

        def _split_by_payload_kind(chunk: Any) -> tuple:
            out: list = []
            for piece in original(chunk):
                try:
                    out.extend(split_tool_call_chunk(piece, delta_cls, clear_usage=clear_usage))
                except Exception:  # fail open per chunk: the adapter's own behaviour
                    log.exception("w5_client_compat: tool-call split failed; chunk left as it was")
                    out.append(piece)
            return tuple(out)

        setattr(_split_by_payload_kind, SPLIT_MARK, True)
        _split_by_payload_kind.__wrapped__ = original  # type: ignore[attr-defined]
        splitter_cls._split_by_payload_kind = staticmethod(_split_by_payload_kind)
        return "installed"
    except Exception:
        log.exception("w5_client_compat: streamed tool-call split NOT installed (unexpected LiteLLM layout)")
        return "failed"


# ---------------------------------- a tool call written as text (class tool-call-emitted-as-text-ends-the-subagent)

TEXT_CALLS_ENV = "W5_TEXT_TOOL_CALLS"
TEXT_CALLS_MARK = "_w5_text_tool_calls"
TOOL_CALL_OPEN = "<tool_call>"
_CALL_RE = re.compile(r"\s*<tool_call>\s*<function=([^<>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM_RE = re.compile(r"\s*<parameter=([^<>\s]+)>(.*?)</parameter>", re.S)
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_INT_RE = re.compile(r"^-?\d+$")
_ADAPTER_PATH = "litellm.llms.anthropic.experimental_pass_through.adapters.transformation"
_HANDLER_PATH = "litellm.llms.anthropic.experimental_pass_through.adapters.handler"
_OFFERED_TOOLS: contextvars.ContextVar = contextvars.ContextVar("w5_offered_tools", default=None)


def text_calls_mode() -> str | None:
    """"all" (default), "offered", or None (switched off)."""
    raw = os.environ.get(TEXT_CALLS_ENV, "all").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return None
    return "offered" if raw == "offered" else "all"


def _schemas(tools: Any) -> dict:
    """{tool name: its JSON schema} of an Anthropic (`input_schema`) or chat (`function.parameters`) tools list."""
    out = {}
    for tool in tools if isinstance(tools, list) else ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else None
        name = (fn or tool).get("name")
        if isinstance(name, str) and name:
            schema = (fn or {}).get("parameters") if fn else tool.get("input_schema")
            out[name] = schema if isinstance(schema, dict) else {}
    return out


def _typed(raw: str, prop: Any) -> Any:
    kind = prop.get("type") if isinstance(prop, dict) else None
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    text = raw.strip()
    if kind == "integer" and _INT_RE.match(text):
        return int(text)
    if kind == "number":
        try:
            return int(text) if _INT_RE.match(text) else float(text)
        except ValueError:
            return raw
    if kind == "boolean" and text.lower() in ("true", "false"):
        return text.lower() == "true"
    if kind in ("object", "array"):
        try:
            value = json.loads(text)
        except ValueError:
            return raw
        return value if isinstance(value, dict if kind == "object" else list) else raw
    return raw


def _parse_params(body: str, schema: Any) -> dict | None:
    props = schema.get("properties") if isinstance(schema, dict) else None
    props = props if isinstance(props, dict) else {}
    args: dict = {}
    pos = 0
    while body[pos:].strip():
        m = _PARAM_RE.match(body, pos)
        if not m or m.group(1) in args or "<parameter=" in m.group(2):  # an unclosed one swallowing the next
            return None
        raw = m.group(2)
        if raw.startswith("\n"):
            raw = raw[1:]
        if raw.endswith("\n"):
            raw = raw[:-1]
        args[m.group(1)] = _typed(raw, props.get(m.group(1)))
        pos = m.end()
    return args


def parse_text_tool_calls(text: Any, tools: Any, mode: str = "all") -> list | None:
    """`text` from its first `<tool_call>` to the end -> [{"name", "arguments" (a JSON string)}] when it is ONLY
    complete calls (whitespace around them allowed) and, in mode `offered`, every name is offered; else None."""
    if not isinstance(text, str) or not text.lstrip().startswith(TOOL_CALL_OPEN):
        return None
    schemas = _schemas(tools)
    calls, pos = [], 0
    while text[pos:].strip():
        m = _CALL_RE.match(text, pos)
        if not m:
            return None
        name = m.group(1)
        if not _TOOL_NAME_RE.match(name) or (mode == "offered" and name not in schemas):
            return None
        args = _parse_params(m.group(2), schemas.get(name))
        if args is None:
            return None
        calls.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
        pos = m.end()
    return calls or None


def _call_id() -> str:
    return "call_" + uuid.uuid4().hex[:16]


def _held_suffix(text: str) -> int:
    """Length of the longest end of `text` that could still become `<tool_call>` (held back one more delta)."""
    for k in range(min(len(text), len(TOOL_CALL_OPEN) - 1), 0, -1):
        if TOOL_CALL_OPEN.startswith(text[-k:]):
            return k
    return 0


def _log_recovered(calls: list, tools: Any, where: str) -> None:
    offered = _schemas(tools)
    log.warning("w5_client_compat: %s text tool call(s) -> tool_use on /v1/messages (%s): %s", len(calls), where,
                ", ".join("%s%s" % (c["name"], "" if c["name"] in offered else " (not offered)") for c in calls))


class TextToolCallStream:
    """The chat-completion chunk stream the /v1/messages adapter reads, with a text tool call (above) turned into
    tool-call chunks at the finish. Iterates sync or async, as its source does. `feed`/`close` are the logic."""

    def __init__(self, source: Any, tools: Any, mode: str, make_delta, make_id=_call_id, copy_fn=copy.deepcopy,
                 clear_usage=None):
        self._source, self.tools, self.mode = source, tools, mode
        self._make_delta, self._make_id, self._copy, self._clear_usage = make_delta, make_id, copy_fn, clear_usage
        self._sync = self._async = None
        self._out: deque = deque()
        self._pending = ""      # streamed text held back: it may be the start of `<tool_call>`
        self._capture = None    # the text from `<tool_call>` on, held until the finish chunk
        self._structured = False
        self._last = None
        self._broken = False
        self._ended = False
        self.recovered: list = []

    # ---- logic
    def _piece(self, chunk: Any, **delta) -> Any:
        piece = self._copy(chunk)
        piece.choices[0].finish_reason = None
        piece.choices[0].delta = self._make_delta(**delta)
        if self._clear_usage is not None:
            self._clear_usage(piece)
        elif hasattr(piece, "usage"):
            piece.usage = None
        return piece

    def _release(self, chunk: Any) -> list:
        held = (self._capture or "") + self._pending
        self._capture, self._pending = None, ""
        return [self._piece(chunk, content=held)] if held else []

    def feed(self, chunk: Any) -> list:
        if self._broken:
            return [chunk]
        choices = getattr(chunk, "choices", None) or ()
        if len(choices) != 1 or getattr(choices[0], "delta", None) is None:
            return [chunk]
        self._last = chunk
        choice = choices[0]
        delta = choice.delta
        finish = getattr(choice, "finish_reason", None)
        if getattr(delta, "tool_calls", None):
            self._structured = True
            return self._release(chunk) + [chunk]
        text = getattr(delta, "content", None)
        if not text and finish is None:
            return [chunk]
        emit = ""
        if text:
            if self._capture is not None:
                self._capture += text
            else:
                buf = self._pending + text
                at = buf.find(TOOL_CALL_OPEN)
                if at >= 0:
                    emit, self._capture, self._pending = buf[:at], buf[at:], ""
                else:
                    keep = _held_suffix(buf)
                    emit, self._pending = buf[:len(buf) - keep], buf[len(buf) - keep:]
        if finish is None:
            if emit == text:
                return [chunk]  # nothing held: the very same chunk
            if not emit and getattr(chunk, "usage", None) is None and not any(
                    getattr(delta, f, None) for f in ("role", "reasoning_content", "thinking_blocks", "function_call")):
                return []  # all of it held, nothing else on it: no blank chunk for the adapter to open a block on
            piece = self._copy(chunk)
            piece.choices[0].delta.content = emit or None
            return [piece]
        out = [self._piece(chunk, content=emit)] if emit else []
        calls = None
        if self._capture is not None and finish == "stop" and not self._structured:
            calls = parse_text_tool_calls(self._capture, self.tools, self.mode)
        if calls:
            self._capture = None
            for index, call in enumerate(calls):
                out.append(self._piece(chunk, tool_calls=[{"index": index, "id": self._make_id(), "type": "function",
                                                           "function": dict(call)}]))
            self.recovered = calls
            _log_recovered(calls, self.tools, "stream")
        else:
            out += self._release(chunk)
        end = self._copy(chunk)
        end.choices[0].delta.content = None
        if calls:
            end.choices[0].finish_reason = "tool_calls"
        return out + [end]

    def close(self) -> list:
        """The source ended without a finish chunk: whatever is held goes out as text."""
        return self._release(self._last) if self._last is not None and not self._broken else []

    def _safe_feed(self, chunk: Any) -> list:
        try:
            return self.feed(chunk)
        except Exception:  # fail open: the rest of this stream passes through as it came, held text first
            log.exception("w5_client_compat: text tool-call recovery failed; stream passed through")
            self._broken = True
            held = (self._capture or "") + self._pending
            self._capture, self._pending = None, ""
            if held:
                try:
                    return [self._piece(chunk, content=held), chunk]
                except Exception:
                    log.exception("w5_client_compat: held text lost")
            return [chunk]

    # ---- iteration
    def __iter__(self):
        return self

    def __next__(self):
        while not self._out:
            if self._ended:
                raise StopIteration
            if self._sync is None:
                self._sync = iter(self._source)
            try:
                chunk = next(self._sync)
            except StopIteration:
                self._ended = True
                self._out.extend(self.close())
                continue
            self._out.extend(self._safe_feed(chunk))
        return self._out.popleft()

    def __aiter__(self):
        return self

    async def __anext__(self):
        while not self._out:
            if self._ended:
                raise StopAsyncIteration
            if self._async is None:
                self._async = self._source.__aiter__()
            try:
                chunk = await self._async.__anext__()
            except StopAsyncIteration:
                self._ended = True
                self._out.extend(self.close())
                continue
            self._out.extend(self._safe_feed(chunk))
        return self._out.popleft()


def recover_text_tool_calls_response(response: Any, tools: Any, mode: str, make_tool_call, make_id=_call_id) -> list:
    """The non-streamed form: rewrite a ModelResponse in place (its one choice's message gets tool_calls, the text
    before the first `<tool_call>` stays its content, finish_reason `tool_calls`). Returns the calls, or []."""
    choices = getattr(response, "choices", None) or ()
    if len(choices) != 1:
        return []
    choice = choices[0]
    message = getattr(choice, "message", None)
    if message is None or getattr(message, "tool_calls", None) or getattr(choice, "finish_reason", None) != "stop":
        return []
    text = getattr(message, "content", None)
    at = text.find(TOOL_CALL_OPEN) if isinstance(text, str) else -1
    if at < 0:
        return []
    calls = parse_text_tool_calls(text[at:], tools, mode)
    if not calls:
        return []
    message.content = text[:at] if text[:at].strip() else None
    message.tool_calls = [make_tool_call(make_id(), c["name"], c["arguments"]) for c in calls]
    choice.finish_reason = "tool_calls"
    _log_recovered(calls, tools, "non-stream")
    return calls


def install_text_tool_call_recovery(adapter_cls: Any = None, handler_cls: Any = None, delta_cls: Any = None,
                                    make_tool_call: Any = None) -> str:
    """Wrap the adapter (see above). Returns "installed", "already", "disabled" (kill switch), "unavailable" (no
    litellm: the host tests) or "failed" (unexpected layout; nothing patched, fail open)."""
    mode = text_calls_mode()
    if mode is None:
        return "disabled"
    try:
        if adapter_cls is None or handler_cls is None or delta_cls is None or make_tool_call is None:
            try:
                tr = importlib.import_module(_ADAPTER_PATH)
                hd = importlib.import_module(_HANDLER_PATH)
                from litellm.types.utils import ChatCompletionMessageToolCall, Delta, Function
            except ImportError:
                return "unavailable"
            adapter_cls = adapter_cls or getattr(tr, "AnthropicAdapter")
            handler_cls = handler_cls or getattr(hd, "LiteLLMMessagesToCompletionTransformationHandler")
            delta_cls = delta_cls or Delta

            def make_tool_call(call_id, name, arguments, _c=ChatCompletionMessageToolCall, _f=Function):
                return _c(id=call_id, type="function", function=_f(name=name, arguments=arguments))
        stream_fn = adapter_cls.__dict__["translate_completion_output_params_streaming"]
        response_fn = adapter_cls.__dict__["translate_completion_output_params"]
        handler_fn = handler_cls.__dict__["async_anthropic_messages_handler"]
        handler_fn = getattr(handler_fn, "__func__", handler_fn)
        if getattr(stream_fn, TEXT_CALLS_MARK, False):
            return "already"
        clear_usage = None
        try:
            si = importlib.import_module(_SPLITTER_PATH)
            clear_usage = getattr(getattr(si, "_CombinedChunkSplitter"), "_clear_usage", None)
        except (ImportError, AttributeError):
            pass

        async def async_anthropic_messages_handler(*args: Any, **kwargs: Any) -> Any:
            token = _OFFERED_TOOLS.set(kwargs.get("tools") or None)  # what this request offered, for the wraps below
            try:
                return await handler_fn(*args, **kwargs)
            finally:
                _OFFERED_TOOLS.reset(token)

        def translate_completion_output_params_streaming(self: Any, completion_stream: Any, *args: Any,
                                                         **kwargs: Any) -> Any:
            tools = _OFFERED_TOOLS.get()
            if tools:
                completion_stream = TextToolCallStream(completion_stream, tools, mode, delta_cls,
                                                       clear_usage=clear_usage)
            return stream_fn(self, completion_stream, *args, **kwargs)

        def translate_completion_output_params(self: Any, response: Any, *args: Any, **kwargs: Any) -> Any:
            tools = _OFFERED_TOOLS.get()
            if tools:
                try:
                    recover_text_tool_calls_response(response, tools, mode, make_tool_call)
                except Exception:  # fail open: the response as the backend sent it
                    log.exception("w5_client_compat: text tool-call recovery failed; response unchanged")
            return response_fn(self, response, *args, **kwargs)

        for fn, original in ((translate_completion_output_params_streaming, stream_fn),
                             (translate_completion_output_params, response_fn),
                             (async_anthropic_messages_handler, handler_fn)):
            setattr(fn, TEXT_CALLS_MARK, True)
            fn.__wrapped__ = original  # type: ignore[attr-defined]
        adapter_cls.translate_completion_output_params_streaming = translate_completion_output_params_streaming
        adapter_cls.translate_completion_output_params = translate_completion_output_params
        handler_cls.async_anthropic_messages_handler = staticmethod(async_anthropic_messages_handler)
        return "installed"
    except Exception:
        log.exception("w5_client_compat: text tool-call recovery NOT installed (unexpected LiteLLM layout)")
        return "failed"


# WHO. A deployment is a 27B by its BACKEND, never by its name: the outgoing `api_base`'s host:port is in
# XHIGH_BACKENDS (Box 1's NInfer `box1:8000`, Box 3's MLX adapter `box3:8003`, and their pinned LAN addresses). So
# `primary`, `primary-box3`, `feiwa-exec`, `feiwa-judge`, `feiwa-plan-q`, `feiwa-judge-b3` - and any future role
# name pointed at either backend - are covered without a list; box2/tests/test_13_w5_client_compat.py pins the list
# the shipped config.yaml yields. The 4B (`127.0.0.1:8100`: `fallback`, `extraction`, `feiwa-fast`) and every
# non-LLM backend are never touched.
#
# WHERE. Not in async_pre_call_hook: that runs once per request BEFORE routing (data["model"] is the requested name,
# no api_base yet), and three later steps would put a caller's effort back or override it (read in the pinned image
# ghcr.io/berriai/litellm-database@sha256:5fbfc89b..., litellm 1.101.0):
#   - router.py :3358-3364: the chat call is `litellm.acompletion(**{**litellm_params, ..., **kwargs})` - the
#     deployment's reasoning_effort is merged UNDER the request, so a caller's own value wins;
#   - llms/anthropic/experimental_pass_through/adapters/handler.py _prepare_completion_kwargs (:422-550): /v1/messages
#     `thinking` / `output_config.effort` are TRANSLATED into reasoning_effort there (adapters/transformation.py
#     translate_anthropic_thinking_to_reasoning_effort :571-600: disabled -> "none", enabled -> by budget), and the
#     translated value beats the deployment's (extra kwargs are copied only `if key not in completion_kwargs`); then
#     _normalize_reasoning_effort (:386-420, utils.py normalize_reasoning_effort_value :37-71) lowers "xhigh" to
#     "high" for a model the cost map does not know (openai/primary); then
#     _route_openai_thinking_to_responses_api_if_needed (:321-384) sends a `thinking: {type: enabled}` call to the
#     BACKEND's /v1/responses (which neither 27B server has).
# So the override lives in async_pre_call_deployment_hook: utils.py :1253-1272 + :1780 call it inside the @client
# wrapper of EVERY litellm entry point, after the router merged the chosen deployment's litellm_params (api_base
# included) and immediately before the call body runs. On /v1/chat/completions it runs once (call type
# "acompletion", the merged kwargs). On /v1/messages it runs twice: on the outer `anthropic_messages`
# (messages/handler.py :225, @client) BEFORE the translation - `thinking` and `output_config.effort` leave there, so
# nothing is translated and nothing is rerouted to /v1/responses - and again on the adapter's inner
# `litellm.acompletion` AFTER the translation and the normalisation, where the effort is set to xhigh last. On
# /v1/responses (Codex) the outer `aresponses` loses `reasoning`, and the bridged inner `acompletion` is set. It
# runs per DEPLOYMENT, so a `primary` call that falls back to `fallback` (8100) reaches the 4B with the caller's own
# fields: the hook works on a copy of kwargs (utils.py :1264) and replaces, never mutates, a nested dict.
#
# WHAT, on a 27B deployment: drop the caller's `reasoning_effort` and `reasoning`; drop `enable_thinking` (any value)
# at top level, in `chat_template_kwargs` and in `extra_body`; drop Anthropic `thinking` (disabled, enabled, budget,
# adaptive) and `output_config.effort` (the rest of output_config, e.g. `format`, is kept); then set
# `reasoning_effort` to the backend's value (XHIGH_BACKENDS) on every call type but `aresponses` (its inner
# acompletion carries it). `enable_thinking` goes because NInfer answers 400 `conflicting_template_option` to an
# effort beside a contradicting `enable_thinking` (box1/README.md request surface; measured below).
XHIGH_ENV = "XHIGH_27B"
XHIGH_EXTRA_ENV = "XHIGH_EXTRA_BACKENDS"
XHIGH = "xhigh"
XHIGH_BACKENDS = {
    "box1:8000": XHIGH, "192.0.2.206:8000": XHIGH,   # Box 1 NInfer `primary`
    "box3:8003": XHIGH, "192.0.2.133:8003": XHIGH,   # Box 3 MLX adapter, the warm 27B
}
XHIGH_OUTER_ONLY = frozenset({"aresponses", "responses"})  # strip only; the bridged inner acompletion sets the value
XHIGH_THINKING_KEYS = ("enable_thinking",)
XHIGH_TOP_DROP = ("reasoning_effort", "reasoning", "thinking", "enable_thinking")
XHIGH_ALLOWANCE_ENV = "XHIGH_REASONING_ALLOWANCE"
XHIGH_ALLOWANCE_DEFAULT = 8192
XHIGH_CAP_CALLS = frozenset({"acompletion", "completion"})


def xhigh_enabled() -> bool:
    return os.environ.get(XHIGH_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def xhigh_backend(api_base: Any) -> str | None:
    """`host:port` of a 27B backend for this api_base, or None (any other backend, or no api_base)."""
    if not isinstance(api_base, str) or not api_base.strip():
        return None
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(api_base.strip() if "//" in api_base else "//" + api_base.strip())
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return None
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    key = f"{host}:{port}"
    return key if key in XHIGH_BACKENDS or key in xhigh_extra_backends() else None


def xhigh_extra_backends() -> dict:
    raw = os.environ.get(XHIGH_EXTRA_ENV, "")
    return {k.strip().lower(): XHIGH for k in raw.split(",") if k.strip()}


def _without(d: Any, keys: tuple) -> tuple:
    """(a NEW dict without `keys`, the removed items) - never mutates `d`; (d, {}) when it is not a dict."""
    if not isinstance(d, dict):
        return d, {}
    gone = {k: d[k] for k in keys if k in d}
    return ({k: v for k, v in d.items() if k not in keys} if gone else d), gone


def reasoning_allowance() -> int:
    raw = os.environ.get(XHIGH_ALLOWANCE_ENV, str(XHIGH_ALLOWANCE_DEFAULT)).strip().lower()
    if raw in ("0", "off", "false", "no"):
        return 0
    try:
        value = int(raw)
    except ValueError:
        return XHIGH_ALLOWANCE_DEFAULT
    return max(value, 0)


def _cap(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def add_reasoning_allowance(kwargs: dict) -> dict | None:
    """In place on a 27B deployment call: every output cap the caller set + the allowance. Returns {"from", "to"}
    when a cap was raised, else None (no cap, allowance off)."""
    extra = reasoning_allowance()
    mct, mt = _cap(kwargs.get("max_completion_tokens")), _cap(kwargs.get("max_tokens"))
    cap = mct if mct is not None else mt
    if not extra or cap is None:
        return None
    new = cap + extra
    if mct is not None:
        kwargs["max_completion_tokens"] = new
    kwargs["max_tokens"] = new
    return {"from": cap, "to": new}


def force_xhigh(kwargs: Any, call_type: Any = "acompletion") -> dict | None:
    if not isinstance(kwargs, dict) or not xhigh_enabled():
        return None
    backend = xhigh_backend(kwargs.get("api_base"))
    if backend is None:
        lp = kwargs.get("litellm_params")
        backend = xhigh_backend(lp.get("api_base")) if isinstance(lp, dict) else None
    if backend is None:
        return None
    kind = str(getattr(call_type, "value", call_type) or "")
    dropped: dict = {}
    for k in XHIGH_TOP_DROP:
        if k in kwargs:
            dropped[k] = kwargs.pop(k)
    for container in ("chat_template_kwargs", "extra_body"):
        if container not in kwargs:
            continue
        keys = XHIGH_THINKING_KEYS + ("reasoning_effort",) + (("thinking", "reasoning") if container == "extra_body" else ())
        new, gone = _without(kwargs[container], keys)
        if container == "extra_body" and isinstance(new, dict) and "chat_template_kwargs" in new:
            ctk, ctk_gone = _without(new["chat_template_kwargs"], XHIGH_THINKING_KEYS + ("reasoning_effort",))
            if ctk_gone:
                new = dict(new)
                gone.update({f"chat_template_kwargs.{k}": v for k, v in ctk_gone.items()})
                if ctk:
                    new["chat_template_kwargs"] = ctk
                else:
                    new.pop("chat_template_kwargs")
        for k, v in gone.items():
            dropped[f"{container}.{k}"] = v
        if isinstance(new, dict) and not new and gone:
            kwargs.pop(container)
        elif gone:
            kwargs[container] = new
    if "output_config" in kwargs:
        new, gone = _without(kwargs["output_config"], ("effort",))
        if gone:
            dropped["output_config.effort"] = gone["effort"]
            if new:
                kwargs["output_config"] = new
            else:
                kwargs.pop("output_config")
    value = XHIGH_BACKENDS.get(backend) or xhigh_extra_backends().get(backend, XHIGH)
    cap = add_reasoning_allowance(kwargs) if kind in XHIGH_CAP_CALLS else None
    if kind not in XHIGH_OUTER_ONLY:
        kwargs["reasoning_effort"] = value
    return {"backend": backend, "value": value if kind not in XHIGH_OUTER_ONLY else None, "dropped": dropped,
            "cap": cap}


# ------------------------------------------------------------------------------------------------- the hook


def normalize(data: Any, call_type: Any) -> bool:
    return bool(normalize_report(data, call_type))


def normalize_report(data: Any, call_type: Any) -> list:
    """Like `normalize`, but names what changed: [] or a subset of ["system messages", "parallel_tool_calls",
    "forced tool_choice"], in that order."""
    if not isinstance(data, dict):
        return []
    model = data.get("model")
    if model not in ROLE_NAMES:
        return []
    kind = str(getattr(call_type, "value", call_type))
    if kind in CHAT_CALLS:
        fix, tool_kind = normalize_chat, "chat"
    elif kind in MESSAGES_CALLS:
        fix, tool_kind = normalize_messages, "anthropic"
    elif kind in RESPONSES_CALLS:
        fix, tool_kind = normalize_responses, "responses"
    else:
        return []
    done = []
    if fix(data):
        done.append("system messages")
    done.extend(map_forced_tool_choice(data, tool_kind))
    return done


# Read in the pinned image (litellm 1.101.0, ghcr.io/berriai/litellm-database@sha256:5fbfc89b...):
#   - proxy/_experimental/mcp_server/mcp_server_manager.py pre_call_tool_check :5166-5178 calls
#     proxy_logging_obj.pre_call_hook(..., call_type="call_mcp_tool") and keeps the returned `extra_headers`;
#   - proxy/utils.py pre_call_hook :1846-1865 calls a CustomLogger's own async_pre_call_hook for that call type
#     (skipped only when user_api_key_dict is None), and _convert_mcp_hook_response_to_kwargs :1135-1162 merges the
#     returned dict's `extra_headers` into the outbound request;
#   - mcp_server_manager.py _call_regular_mcp_tool :5429-5451 merges those hook headers LAST, after static_headers
#     and the forwarded `extra_headers`, so a client header of the same name can never win;
#   - the tools/list path does not run pre_call_hook (mcp_server_manager.py :3885): listing needs no caller.
# The synthetic MCP data has `model` "mcp-tool-call" (proxy/utils.py :894-928), so normalize_report leaves it alone.
# A key with no alias (the master key) gets no header, and the memory tools refuse it.
# Kill switch: W5_MCP_CALLER_STAMP=0 in the litellm container's environment (then recreate) - the memory tools then
# refuse every call (no caller), every other MCP tool is unchanged.
MCP_CALLER_HEADER = "x-feiwa-mcp-caller"
MCP_CALLS = frozenset({"call_mcp_tool"})
MCP_CALLER_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def stamp_mcp_caller(data: Any, user_api_key_dict: Any, call_type: Any) -> str | None:
    """On an MCP tool call, put the calling key's alias into `data["extra_headers"]` (in place); return the alias
    stamped, or None (not an MCP call, switched off, no or odd alias - then any caller header already there is
    removed, so nothing upstream can read a stale or forged name)."""
    kind = str(getattr(call_type, "value", call_type))
    if kind not in MCP_CALLS or not isinstance(data, dict):
        return None
    headers = {k: v for k, v in dict(data.get("extra_headers") or {}).items()
               if str(k).lower() != MCP_CALLER_HEADER}
    alias = str(getattr(user_api_key_dict, "key_alias", None) or "").strip()
    stamped = None
    if os.environ.get("W5_MCP_CALLER_STAMP", "1").strip() != "0" and MCP_CALLER_ALIAS_RE.match(alias):
        headers[MCP_CALLER_HEADER] = alias
        stamped = alias
    if headers or "extra_headers" in data:
        data["extra_headers"] = headers
    return stamped


class W5ClientCompat(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict: Any, cache: Any, data: dict, call_type: Any) -> dict:
        # The input cap of a small-context seat refuses ON PURPOSE (InputCapExceeded -> HTTP 400), so it runs outside
        # the fail-open block below; its estimator fails open by itself.
        estimate = check_input_cap(data, call_type)
        if estimate is not None:
            log.info("w5_client_compat: %s prompt estimate %d tokens (cap %s)", data.get("model"), estimate, input_cap())
        try:
            done = normalize_report(data, call_type)
            if done:
                log.info("w5_client_compat: normalised %s on %s (%s)", " + ".join(done), data.get("model"),
                         getattr(call_type, "value", call_type))
        except Exception:  # fail open: never turn a request into a gateway error
            log.exception("w5_client_compat: left the request unchanged")
        try:
            stamp_mcp_caller(data, user_api_key_dict, call_type)
        except Exception:  # fail open: an MCP call without the stamp is refused by the memory tools, nothing else
            log.exception("w5_client_compat: no MCP caller stamp")
        return data

    async def async_pre_call_deployment_hook(self, kwargs: dict, call_type: Any) -> dict | None:
        try:
            work = dict(kwargs) if isinstance(kwargs, dict) else kwargs
            done = force_xhigh(work, call_type)
            if done is None:
                return kwargs
            meta = work.get("metadata") if isinstance(work.get("metadata"), dict) else {}
            log.info("w5_client_compat: effort override %s on %s (%s, group %s): reasoning_effort=%s, dropped %s, cap %s",
                     getattr(call_type, "value", call_type), done["backend"], work.get("model"),
                     meta.get("model_group"), done["value"], done["dropped"] or "nothing", done.get("cap"))
            return work
        except Exception:  # fail open, unchanged: the backends' own layers (Box 1 template, Box 3 adapter) still force xhigh
            log.exception("w5_client_compat: effort override left the deployment call unchanged")
            return kwargs


handler = W5ClientCompat()
STREAM_TOOL_CALL_SPLIT = install_stream_tool_call_split()
if STREAM_TOOL_CALL_SPLIT in ("installed", "already", "disabled"):
    log.warning("w5_client_compat: streamed tool-call split %s", STREAM_TOOL_CALL_SPLIT)
TEXT_TOOL_CALL_RECOVERY = install_text_tool_call_recovery()  # class tool-call-emitted-as-text-ends-the-subagent
if TEXT_TOOL_CALL_RECOVERY in ("installed", "already", "disabled"):
    log.warning("w5_client_compat: text tool-call recovery %s, mode %s (tool-call-emitted-as-text-ends-the-subagent)",
                TEXT_TOOL_CALL_RECOVERY, text_calls_mode())
