#!/usr/bin/env python3
"""Patch Open WebUI 0.11.3 where the platform's own output is unfit to be read.



  The last two are fixed through Open WebUI's OWN customisation hooks -- the
  empty `static/custom.css` and `static/loader.js` that `index.html` already
  loads -- so no upstream source is rewritten for them and an image bump
  restores the vendor's empty files.  See THE PRESENTATION HALF, below.



  Chat.svelte sends `session_id: $socket?.id` (Chat.svelte:2557 and :3588).  The
  socket.io socket is only created after the layout's onMount has awaited
  `getBackendConfig()` (+layout.svelte:1263), so for the first seconds of a page
  load `$socket` is null and the key is simply absent from the request body.

  main.py:1251 turns that into `metadata['session_id'] = None`, and main.py:1776
  fans the request out to the background-task path only

      if metadata.get('session_id') and metadata.get('chat_id'):

  so a socket-less turn falls into the `else:` legacy branch, which awaits
  `process_chat(...)` inline.  Three things follow, and together they lose the
  answer completely:

    1. No task is registered, so `GET /api/tasks/chat/<chat_id>` reports nothing.
    2. `process_chat` -> `process_chat_response` -> `streaming_chat_response_handler`
       -> `response_handler`, which has no `return` at all (middleware.py:4257,
       commented "Handle as a background task").  The POST therefore blocks for the
       whole generation and its body is JSON `null`.
    3. Chat.svelte:3640 `if (res) { ... }` discards a null body, so `res.chat_id`
       is never applied: for a NEW chat the tab never learns the chat id, never
       rewrites the URL to /c/<id>, and `$chatId` stays empty.  `handleSocketConnect`
       (Chat.svelte:1513) opens with `if (!$chatId ...) return;`, so even when the
       socket connects later there is nothing to recover -- and the events that were
       emitted meanwhile went to the room `user:<user_id>` while no sid was in it,
       and nothing is replayed.

  Measured on this box, with a test account, through the tunnel: the message is
  persisted `done: true` with the right answer while the tab shows an empty bubble
  and a lit Stop button indefinitely.

WHAT ACTUALLY TRIGGERS IT HERE


  The window that is actually open is socket.io's RECONNECT gap.  `$socket.id`
  becomes undefined the moment the socket drops -- a resumed tab, a network blip,
  an idle connection the edge closes -- and stays undefined for
  `reconnectionDelay` 1 s to `reconnectionDelayMax` 5 s (+/-50% jitter,
  +layout.svelte:166-174).  A send inside that gap carries no session_id on a
  session that has been open for hours, which is exactly the intermittency the bug
  report describes.  Reproduced that way too, on an established session.

WHAT THIS PATCH DOES

  main.py: run the background-task path as well for a request that carries a
  chat_id and a message id but no session_id.  That path needs no session_id --
  `socket.get_event_emitter` targets the room `user:<user_id>` and never looks at
  it, and `middleware.get_event_emitter_and_caller` already declines to build the
  event *caller* unless `metadata.get('session_id')` is truthy.  The client then
  gets `{status, task_ids, chat_id}` immediately, sets `$chatId`, rewrites the URL,
  and `handleSocketConnect` reloads the chat as soon as a socket arrives.

  socket/main.py: defence in depth.  `__event_caller__` ends in
  `sio.call(..., to=session_id)`; refuse a falsy session_id explicitly instead of
  relying on `SESSION_POOL.get(None)` returning None.

  Nothing else in the request is changed.  In particular `use_builtin_tools`
  (middleware.py:2770) still requires a truthy session_id, exactly as before, so a
  socket-less turn keeps today's behaviour there.




      <div class="... text-[0.9375rem] line-clamp-1 text-wrap">

  inside `<div class="status-description flex items-center gap-2 py-0.5 w-full
  text-left">`.  Tailwind's `line-clamp-1` compiles to `display:-webkit-box;
  -webkit-box-orient:vertical; -webkit-line-clamp:1; overflow:hidden`, so the
  line is cut at one line with an ellipsis.  `.status-description`'s own rule in
  the built CSS is nothing but `animation:.2s forwards smoothFadeIn` -- the
  clipping is entirely that utility class.  The router writes the route first and
  the web part last, so what gets cut is the one place a failed live check is
  reported.  CSS is the whole fix.


HOW THEY ARE FIXED, and why not by editing the frontend

  Open WebUI's `index.html` already loads two files that the image ships EMPTY:

      <script src="/static/loader.js" defer crossorigin="use-credentials"></script>
      <link rel="stylesheet" href="/static/custom.css" crossorigin="use-credentials" />

  Both are sha256 e3b0c442... -- zero bytes -- in the pinned image, which makes
  them a target this script can own outright instead of splicing into somebody's
  source: the whole file is ours, an image bump restores the vendor's empty
  original, and no compiled chunk is touched.

  WHICH COPY TO WRITE, and this one is load-bearing.  `/static` is mounted from
  STATIC_DIR = `backend/open_webui/static` (main.py:3014, registered BEFORE the
  SPA mount at :3064, so it wins the route).  But that directory is REGENERATED
  on every boot: `config.py:99-117`, at import time, UNLINKS every file in it
  and copies `build/static/**` over the top, then re-copies `favicon.png`,
  `splash.png` and -- by name -- `loader.js`.  The entrypoint runs this patch
  BEFORE uvicorn, so anything written into STATIC_DIR is deleted seconds later
  by the first import of `config`.  `build/static/` is therefore the file to
  write and STATIC_DIR is the file to CHECK: the copy landing there is the proof
  the fix reached the served path, and box2/tests/test_21_webui_patch.py::
  test_the_presentation_patch_is_live_in_the_container reads both.

  custom.css lets `.status-description` and everything inside it wrap
  (`-webkit-line-clamp: unset`, `overflow: visible`, `text-overflow: clip` --
  the exact three properties) and hides everything inside
  a code block that loader.js has marked `data-feiwa-trace="text"` except the
  `<pre class="feiwa-trace-source">` loader.js puts there.

  loader.js does the two things CSS cannot.  It sets a `title` on every
  `.status-description` carrying the whole line, so a hover reveals it even if
  some future layout clips it again; and inside every reasoning panel it marks
  each mermaid/vega code block and re-shows its SOURCE as text.  A rendered
  diagram in an ANSWER is untouched -- the sweep never leaves the panel.

  Two identifications carry that scoping, and both are structural rather than
  Tailwind-class matching:

    * a reasoning panel is a native `details[type*=reason]`, or the parent of
      a `<button>` whose first line reads `Thought for ...` / `Thought` /
      `Thinking...` / `Reasoned ...` / `Explored`.  One list of those words,
      in one place.
    * a mermaid/vega block is a CodeBlock (`div[dir="ltr"]`, the only element
      with that attribute inside a message) with NO `.copy-code-button`: the
      ordinary branch always draws the sticky header with the copy button and
      the render branch never does.


SAFETY

  The script refuses loudly unless the target file is byte-for-byte the 0.11.3
  original it was written against, or already carries this patch.  A different
  image -- a re-pull of the moving `main` tag, an upstream bump -- therefore stops
  it dead rather than letting it splice 0.11.3 logic into unknown code.

  It is idempotent: a second run on a patched file reports "already applied" and
  exits 0.

USAGE

    python3 openwebui_patch.py                 # dry run against /app: diff + verdict
    python3 openwebui_patch.py --apply         # write the files
    python3 openwebui_patch.py --root /tmp/x   # same layout under another root
    python3 openwebui_patch.py --verify        # exit 0 only if the patch is live

  Exit codes: 0 ok / would apply / already applied, 3 refused (sha mismatch),
  4 an anchor string was not found, 5 --verify found the patch absent.



"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PATCH_ID = "OWP-1"
PATCH_IDS = ("OWP-1", "OWP-2", "OWP-3")
PATCH_VERSION = "1.1.0"
UPSTREAM_VERSION = "0.11.3"


def _lf(text: str) -> str:
    """LF, whatever this file was checked out as.

    The two assets below are written into the container verbatim, and a CRLF
    that got in here through an editor would travel with them.
    """
    return text.replace("\r\n", "\n")

# --------------------------------------------------------------------------- main.py

MAIN_OLD = """    # Fan out: one task per model
    if metadata.get('session_id') and metadata.get('chat_id'):
"""

MAIN_NEW = """    # Fan out: one task per model
    #
    # FeiwaAI patch OWP-1 (box2/webui/openwebui_patch.py).
    # A UI turn sent before the socket.io socket has connected carries no
    # session_id (Chat.svelte sends `session_id: $socket?.id`, which is undefined
    # for the first seconds of a page load).  Upstream 0.11.3 then falls through to
    # the synchronous legacy branch below: no task is registered, the POST blocks
    # for the whole generation, and its body is `null` -- which Chat.svelte's
    # `if (res)` discards, so the tab never learns res.chat_id, $chatId stays empty
    # and handleSocketConnect (gated on $chatId) can never recover the finished
    # answer.  Run such a turn on the background-task path instead: it needs no
    # session_id, because get_event_emitter targets the room user:<user_id> and
    # get_event_emitter_and_caller already declines to build the event CALLER
    # unless session_id is truthy.
    #
    # Deliberately narrow: only a request that also carries a chat_id and a
    # message id for every model it would fan out to, and never an internal
    # (subagent) request.  A plain API caller with no chat_id, or a caller that
    # passes a chat_id but no message id, keeps the legacy path exactly as before.
    _feiwa_ui_without_socket = (
        not metadata.get('session_id')
        and bool(metadata.get('chat_id'))
        and getattr(request.state, 'internal', False) is not True
        and bool(message_ids)
        and all(entry.get('message_id') for entry in message_ids)
    )
    if (metadata.get('session_id') or _feiwa_ui_without_socket) and metadata.get('chat_id'):
"""

# ------------------------------------------------------------------- socket/main.py

SOCKET_OLD = """    async def __event_caller__(event_data):
        session_id = request_info['session_id']

        # session_id is client-supplied; only the requesting user's own live session may be targeted.
"""

SOCKET_NEW = """    async def __event_caller__(event_data):
        session_id = request_info['session_id']

        # FeiwaAI patch OWP-1: a turn that ran without a connected socket
        # carries session_id None.  Never let that reach sio.call(..., to=session_id).
        if not session_id:
            log.warning('Event caller: request carries no session_id; skipping the client call')
            return {'error': 'Client session disconnected.'}

        # session_id is client-supplied; only the requesting user's own live session may be targeted.
"""

# ------------------------------------------------------------------ custom.css
#
# Open WebUI's own customisation hook, shipped empty in the image.  The whole
# file is ours; nothing upstream is rewritten.  Every selector here is scoped so
# it can only reach the two surfaces the bugs are about.

CUSTOM_CSS = _lf('''/* FEIWA-PATCH OWP-2, OWP-3 -- generated by
   box2/webui/openwebui_patch.py and written into the container by its
   entrypoint.  Open WebUI ships this file EMPTY as its own customisation hook
   (index.html loads it as /static/custom.css), so nothing upstream is
   overwritten and an image bump restores the vendor's original.

   DO NOT EDIT HERE.  Edit CUSTOM_CSS in the patch script and recreate the
   container; the patch refuses a file it does not recognise. */

/* ---------------------------------------------------------- OWP-2
   THE PLATFORM'S OWN STATUS LINE MUST BE READABLE WHOLE.

   StatusItem.svelte draws the description inside `line-clamp-1 text-wrap`,
   which is `display:-webkit-box; -webkit-line-clamp:1; overflow:hidden` -- one
   line, the rest cut with an ellipsis.  The router writes the route first and
   `web: 1 page (direct) from www.acme-corp.com` last, so the part that is cut is
   the one place a failed live check is reported.  The router owns the text and
   never the box; this is the box.

   The three properties cleared here are exactly the three reads of a clipped
   line recorded when this patch was measured: `overflow`, `text-overflow`
   and `-webkit-line-clamp`.  Scoped to `.status-description`, which is the one
   element that line is read out of. */

.status-description,
.status-description * {
	overflow: visible !important;
	overflow-x: visible !important;
	overflow-y: visible !important;
	text-overflow: clip !important;
	-webkit-line-clamp: unset !important;
	line-clamp: unset !important;
	max-height: none !important;
}

/* The two utilities that do the cutting, read out of the image's own
   stylesheet: `.line-clamp-1{-webkit-line-clamp:1;-webkit-box-orient:vertical;
   display:-webkit-box;overflow:hidden}` and
   `.truncate{text-overflow:ellipsis;white-space:nowrap;overflow:hidden}`.
   Neither is `!important` and both sit in `@layer utilities`, so an unlayered
   `!important` here wins outright -- importance is sorted before layers. */
.status-description [class*='line-clamp'],
.status-description .truncate {
	display: block !important;
	white-space: normal !important;
	overflow-wrap: anywhere;
}

/* ---------------------------------------------------------- OWP-3
   THE REASONING PANEL IS A TRACE, NOT A CANVAS.

   loader.js marks every mermaid/vega code block that sits INSIDE a reasoning
   panel and appends its source as `pre.feiwa-trace-source`.  Here the rendered
   halves -- the red `Failed to render diagram: ...` banner, and the panzoom
   canvas when the draft happens to parse -- are taken out of the rendered box,
   which is also what takes them out of `innerText`, so the trace a person reads
   and the trace any script captures are the same trace.

   Nothing outside a marked block is touched: a diagram in an ANSWER renders as
   it always did. */

[data-feiwa-trace='text'] > *:not(pre.feiwa-trace-source) {
	display: none !important;
}

[data-feiwa-trace='text'] {
	border: none !important;
	background: transparent !important;
}

pre.feiwa-trace-source {
	display: block;
	margin: 0.25rem 0;
	padding: 0.5rem 0.75rem;
	font-size: 0.8125rem;
	line-height: 1.45;
	white-space: pre-wrap;
	overflow-wrap: anywhere;
	opacity: 0.85;
}
''')

# ------------------------------------------------------------------ loader.js
#
# The other half of Open WebUI's customisation hook, also shipped empty.
#
# Deliberately plain ES5 with no regex literals: `new RegExp(...)` everywhere,
# so box2/tests/test_21_webui_patch.py can balance-check the delimiters with a
# tokenizer that only has to understand strings and comments, and can `require`
# the file under node to exercise the two predicates that carry the scoping.

_LOADER_JS = '''/* FEIWA-PATCH OWP-2, OWP-3 -- generated by
   box2/webui/openwebui_patch.py and written into the container by its
   entrypoint.  Open WebUI ships this file EMPTY as its own customisation hook
   (index.html loads it as /static/loader.js).

   DO NOT EDIT HERE.  Edit _LOADER_JS in the patch script and recreate the
   container.

   Two jobs, and nothing else:

     1. OWP-2 -- put the WHOLE status line in a `title`, so it can be
        read on hover even where it is clipped.  custom.css already un-clamps
        the box; this is the second of the two fixes the bug names, and the
        bug accepts either.
     2. OWP-3 -- inside a reasoning panel, show a mermaid/vega block
        as its SOURCE and not as a render.  Open WebUI feeds the panel's body
        to the same markdown renderer as the answer, so a draft diagram in the
        model's thinking is rendered, fails, and leaves `Failed to render
        diagram: ...` in the trace the operator reads.

   It never reaches the network and it never changes a message. */

(function (global) {
	'use strict';

	var VERSION = '__FEIWA_PATCH_VERSION__';
	var NL = String.fromCharCode(10);
	var WS = new RegExp('\\\\s+', 'g');

	/* The wording Open WebUI's reasoning collapsible puts in its head. */
	var REASONING_HEAD = new RegExp(
		'^(thought for\\\\b|thought$|thinking\\\\b|reasoned\\\\b|explor(ed|ing)\\\\b)', 'i');

	function norm(s) {
		return String(s === null || s === undefined ? '' : s).replace(WS, ' ').trim();
	}

	function textOf(el) {
		return String((el && el.innerText) || '');
	}

	function isReasoningHead(summary) {
		return REASONING_HEAD.test(norm(String(summary || '').split(NL)[0]));
	}

	/* CodeBlock.svelte wraps every fenced block in `<div ... dir="ltr">` -- the
	   only element carrying that attribute inside a message.  Its ordinary
	   branch always draws the sticky header with the copy button; its
	   mermaid/vega branch never does.  So "a code block with no copy button" is
	   the render branch, identified without matching a single utility class. */
	function isRenderContainer(el) {
		if (!el || !el.querySelector) { return false; }
		return !el.querySelector('.copy-code-button');
	}

	var SOURCE = new WeakMap();

	/* 1. The whole line, on hover. */
	function statusTitles(root) {
		var els = root.querySelectorAll('.status-description');
		for (var i = 0; i < els.length; i++) {
			var whole = norm(textOf(els[i]));
			if (!whole) { continue; }
			if (norm(els[i].getAttribute('title')) !== whole) {
				els[i].setAttribute('title', whole);
			}
		}
	}

	/* 2a. Which containers are reasoning panels. */
	function reasoningPanels(root) {
		var out = [];
		var i, el, sum;
		var natives = root.querySelectorAll('details');
		for (i = 0; i < natives.length; i++) {
			el = natives[i];
			sum = el.querySelector('summary');
			if (String(el.getAttribute('type') || '').toLowerCase().indexOf('reason') >= 0
					|| (sum && isReasoningHead(textOf(sum)))) {
				out.push(el);
			}
		}
		/* Open WebUI's own shape: Collapsible.svelte is a <div> whose FIRST child
		   is the head <button>, so the panel is that button's parent. */
		var heads = root.querySelectorAll('button, [role="button"]');
		for (i = 0; i < heads.length; i++) {
			if (isReasoningHead(textOf(heads[i])) && heads[i].parentElement) {
				out.push(heads[i].parentElement);
			}
		}
		return out;
	}

	/* 2b. Inside one panel: source text instead of a render.
	   The vendor's own `<pre>` holds the code before the async render replaces
	   it, so the source is captured the first time it is seen and kept in a
	   WeakMap -- which is also what survives the switch to the panzoom canvas
	   on the turns where a draft happens to parse. */
	function traceTextOnly(panel) {
		var blocks = panel.querySelectorAll('div[dir="ltr"]');
		for (var i = 0; i < blocks.length; i++) {
			var block = blocks[i];
			if (!isRenderContainer(block)) { continue; }

			var pres = block.querySelectorAll('pre');
			var mine = null;
			var theirs = null;
			for (var j = 0; j < pres.length; j++) {
				if (pres[j].className === 'feiwa-trace-source') {
					if (!mine) { mine = pres[j]; }
				} else if (!theirs) {
					theirs = pres[j];
				}
			}
			if (theirs && norm(theirs.textContent)) {
				SOURCE.set(block, theirs.textContent);
			}
			var src = SOURCE.get(block);
			if (src === undefined) { continue; }

			if (block.getAttribute('data-feiwa-trace') !== 'text') {
				block.setAttribute('data-feiwa-trace', 'text');
			}
			if (!mine) {
				mine = (block.ownerDocument || global.document).createElement('pre');
				mine.className = 'feiwa-trace-source';
				block.appendChild(mine);
			}
			if (mine.textContent !== src) { mine.textContent = src; }
		}
	}

	var api = {
		version: VERSION,
		REASONING_HEAD: REASONING_HEAD,
		isReasoningHead: isReasoningHead,
		isRenderContainer: isRenderContainer,
		reasoningPanels: reasoningPanels,
		traceTextOnly: traceTextOnly,
		statusTitles: statusTitles,
		norm: norm
	};
	global.__feiwaPresentation = api;
	if (typeof module !== 'undefined' && module && module.exports) {
		module.exports = api;
	}

	/* Everything past here needs a live document.  Under node -- which is how
	   box2/tests/test_21_webui_patch.py drives the four functions above against
	   the DOM shapes read out of the image's own source maps -- the file stops
	   here, having exported them. */
	if (!global.document || !global.MutationObserver) { return; }

	var doc = global.document;
	var dirty = [];
	var scheduled = false;

	/* The sweep is idempotent -- it writes only what differs -- so the mutations
	   it makes cost exactly one more no-op pass and never loop. */
	function sweep() {
		scheduled = false;
		var roots = dirty.length ? dirty : [doc.body];
		dirty = [];
		for (var i = 0; i < roots.length; i++) {
			var root = roots[i];
			if (!root || !root.querySelectorAll) { continue; }
			try {
				statusTitles(root);
				var panels = reasoningPanels(root);
				for (var j = 0; j < panels.length; j++) { traceTextOnly(panels[j]); }
			} catch (err) {
				if (global.console && global.console.warn) {
					global.console.warn('[feiwa-presentation]', err);
				}
			}
		}
	}

	/* Scoped to the bubble that changed: a streaming turn mutates once a frame
	   and a long chat must not be re-scanned whole each time. */
	function schedule(node) {
		var el = node && node.nodeType === 1 ? node : (node && node.parentElement) || null;
		var bubble = el && el.closest ? el.closest('.chat-assistant') : null;
		var root = bubble || doc.body;
		if (root === doc.body) {
			dirty = [doc.body];
		} else if (dirty.indexOf(doc.body) < 0 && dirty.indexOf(root) < 0) {
			dirty.push(root);
		}
		if (scheduled) { return; }
		scheduled = true;
		if (global.requestAnimationFrame) {
			global.requestAnimationFrame(sweep);
		} else {
			global.setTimeout(sweep, 16);
		}
	}

	function start() {
		if (!doc.body) { global.setTimeout(start, 50); return; }
		new global.MutationObserver(function (records) {
			for (var i = 0; i < records.length; i++) { schedule(records[i].target); }
		}).observe(doc.body, { childList: true, subtree: true, characterData: true });
		/* Expanding an old turn's panel mutates its bubble, so the observer has
		   it covered; the capturing click is belt and braces for a panel that
		   was already in the DOM and merely became visible. */
		doc.addEventListener('click', function () { schedule(null); }, true);
		schedule(null);
	}

	if (doc.readyState === 'loading') {
		doc.addEventListener('DOMContentLoaded', start);
	} else {
		start();
	}
})(typeof globalThis !== 'undefined' ? globalThis : this);
'''

LOADER_JS = _lf(_LOADER_JS).replace("__FEIWA_PATCH_VERSION__", PATCH_VERSION)


def _tag(text: str) -> str:
    """The cache-buster for an asset: the first 12 hex of its own sha256.

    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


CSS_TAG = _tag(CUSTOM_CSS)
JS_TAG = _tag(LOADER_JS)

# ------------------------------------------------------------------ index.html

INDEX_JS_OLD = '\t\t<script src="/static/loader.js" defer crossorigin="use-credentials"></script>\n'
INDEX_JS_NEW = (
    '\t\t<script src="/static/loader.js?feiwa=%s" defer crossorigin="use-credentials"></script>\n' % JS_TAG
)

INDEX_CSS_OLD = '\t\t<link rel="stylesheet" href="/static/custom.css" crossorigin="use-credentials" />\n'
INDEX_CSS_NEW = (
    '\t\t<link rel="stylesheet" href="/static/custom.css?feiwa=%s" crossorigin="use-credentials" />\n' % CSS_TAG
)


@dataclass
class Target:
    rel: str
    sha256_original: str
    marker: str
    edits: list = field(default_factory=list)
    #: Whole-file content, for a target this patch OWNS rather than splices
    #: into -- the two customisation hooks the image ships empty.  When it is
    #: set, `edits` is not consulted.
    content: str = None

    def path(self, root: Path) -> Path:
        return root / self.rel


TARGETS = [
    Target(
        rel="backend/open_webui/main.py",
        sha256_original="e5cbc9326266a7c0983061ecf8b792184f91e13a0e245c3e520549ec0a2978e1",
        marker="_feiwa_ui_without_socket",
        edits=[(MAIN_OLD, MAIN_NEW)],
    ),
    Target(
        rel="backend/open_webui/socket/main.py",
        sha256_original="18b174f8c559abdd41f33ef3b91a12b779778f2b705e39288183382a3ad2415e",
        marker="request carries no session_id; skipping the client call",
        edits=[(SOCKET_OLD, SOCKET_NEW)],
    ),
    # The two customisation hooks the image ships EMPTY (sha256 e3b0c442... is
    # zero bytes).  Nothing upstream is rewritten: the whole file is ours, and an
    # image bump restores the vendor's empty original.
    Target(
        rel="build/static/custom.css",
        sha256_original="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        marker="FEIWA-PATCH OWP-2",
        content=CUSTOM_CSS,
    ),
    Target(
        rel="build/static/loader.js",
        sha256_original="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        marker="global.__feiwaPresentation = api;",
        content=LOADER_JS,
    ),
    # ... and the SPA shell, only to give those two a cache key Cloudflare has
    # never seen.  See _tag().
    Target(
        rel="build/index.html",
        sha256_original="078cebf8edb58201335ad53ce20e5a3d5a958a8c407fcc73ff069963e73668f9",
        marker="?feiwa=",
        edits=[(INDEX_JS_OLD, INDEX_JS_NEW), (INDEX_CSS_OLD, INDEX_CSS_NEW)],
    ),
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(p: Path) -> str:
    with p.open("r", encoding="utf-8", newline="") as fh:
        return fh.read()


def write(p: Path, text: str) -> None:
    with p.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def patched_text(target: Target, src: str) -> str:
    # A target this patch OWNS: the sha256 check above has already proved the
    # file is the vendor's empty hook, so the whole content is replaced rather
    # than spliced.  The marker check upstream is what makes that idempotent.
    if target.content is not None:
        return target.content
    out = src
    for old, new in target.edits:
        n = out.count(old)
        if n != 1:
            raise LookupError(f"{target.rel}: anchor found {n} times, expected exactly 1:\n---\n{old}---")
        out = out.replace(old, new, 1)
    return out


def diff(rel: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=3,
        )
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"Apply the FeiwaAI {PATCH_ID} patch to Open WebUI {UPSTREAM_VERSION}")
    ap.add_argument("--root", default="/app", help="Open WebUI install root (default /app)")
    ap.add_argument("--apply", action="store_true", help="write the files (default: dry run)")
    ap.add_argument("--verify", action="store_true", help="exit 0 only if the patch is already live")
    ap.add_argument("--quiet", action="store_true", help="print verdicts only, no diffs")
    ap.add_argument("--marker-file", default=None, help="where to record what was applied")
    args = ap.parse_args(argv)

    root = Path(args.root)
    marker_file = Path(args.marker_file) if args.marker_file else root / "feiwa-openwebui-patch.json"

    say = (lambda *a: None) if args.quiet else (lambda *a: print(*a))
    loud = lambda *a: print(*a, file=sys.stderr)  # noqa: E731

    print(f"[feiwa-patch] {' '.join(PATCH_IDS)} v{PATCH_VERSION} "
          f"for open-webui {UPSTREAM_VERSION} -- root={root}")

    # Two phases on purpose: every target is validated and its new text computed
    # before anything is written, so a refusal on the second file cannot leave the
    # first one half-patched.
    results = []
    pending = []  # (target, path, before, after, digest)
    for t in TARGETS:
        p = t.path(root)
        if not p.is_file():
            loud(f"[feiwa-patch] REFUSED: {p} does not exist")
            return 3
        src = read(p)
        digest = sha256(src.encode("utf-8"))

        if t.marker in src:
            print(f"[feiwa-patch] {t.rel}: already applied (sha256 {digest[:12]})")
            results.append({"file": t.rel, "state": "already-applied", "sha256": digest})
            continue

        if digest != t.sha256_original:
            loud("")
            loud("=" * 78)
            loud(f"[feiwa-patch] REFUSED -- {t.rel} is not the {UPSTREAM_VERSION} file this patch was written against.")
            loud(f"               expected sha256 {t.sha256_original}")
            loud(f"               found    sha256 {digest}")
            loud("               The image has changed. box2/services.env pins")
            loud("               OPENWEBUI_TAG by DIGEST, so this is a deliberate bump -- and the")
            loud("               container is now stopped rather than running 0.11.3 logic spliced")
            loud("               into unknown code. To carry the fix forward, in one change:")
            loud("                 1. docker create --entrypoint /bin/true <image>; docker cp <cid>:/app/backend/open_webui/main.py .")
            loud(f"                 2. re-derive the anchors and sha256s in TARGETS in {Path(__file__).name}")
            loud("                 3. re-pin OPENWEBUI_TAG in box2/services.env to the new digest")
            loud("                 4. box2/tests/test_21_webui_patch.py must be green before `up -d`")
            loud("               To roll back instead: restore the previous OPENWEBUI_TAG digest.")
            loud("=" * 78)
            loud("")
            return 3

        try:
            after = patched_text(t, src)
        except LookupError as e:
            loud(f"[feiwa-patch] REFUSED -- {e}")
            return 4

        d = diff(t.rel, src, after)
        say(d)
        if args.verify:
            loud(f"[feiwa-patch] VERIFY FAILED: {t.rel} is unpatched")
            return 5
        pending.append((t, p, after, digest, len(d.splitlines())))

    for t, p, after, digest, dlines in pending:
        if args.apply:
            write(p, after)
            new_digest = sha256(after.encode("utf-8"))
            print(f"[feiwa-patch] {t.rel}: APPLIED ({digest[:12]} -> {new_digest[:12]})")
            results.append({"file": t.rel, "state": "applied", "sha256_before": digest, "sha256_after": new_digest})
        else:
            print(f"[feiwa-patch] {t.rel}: would apply cleanly ({dlines} diff lines) -- dry run")
            results.append({"file": t.rel, "state": "would-apply", "sha256": digest})

    if args.verify:
        print("[feiwa-patch] VERIFY OK: every target carries the patch")
        return 0

    if args.apply:
        try:
            marker_file.parent.mkdir(parents=True, exist_ok=True)
            marker_file.write_text(
                json.dumps(
                    {
                        "patch_id": PATCH_ID,
                        "patch_ids": list(PATCH_IDS),
                        "patch_version": PATCH_VERSION,
                        "upstream_version": UPSTREAM_VERSION,
                        "applied_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "targets": results,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[feiwa-patch] marker written to {marker_file}")
        except OSError as e:
            loud(f"[feiwa-patch] warning: could not write the marker file {marker_file}: {e}")

    return 0


# Two ways were available, and only one of them survives an image re-pull safely.
#
# A. Bind-mount a pre-patched main.py over the image's:
#
#      volumes:
#        - ${FEIWA_REPO_WSL}/box2/webui/openwebui-0.11.3/main.py:/app/backend/open_webui/main.py:ro
#
#    Survives `docker compose up -d`.  It does NOT survive an image re-pull: a
#    newer image gets 0.11.3's main.py mounted over its own, silently, and nothing
#    runs the sha256 check -- the worst failure mode available.  It also needs one
#    mount per patched file, and a second copy of upstream's source in this repo.
#    REJECTED.
#
#      open-webui:
#        volumes:
#          - ${FEIWA_DATA_WSL:-/mnt/c/feiwa}/open-webui:/app/backend/data
#          # Relative, exactly like litellm's `../gateway/config.yaml:/app/config.yaml:ro`:
#          # the compose project runs INSIDE the Ubuntu distro, so `../` resolves to
#          # the repo's box2 directory on the daemon's own filesystem, not the Windows side.
#          - ../webui/openwebui_patch.py:/app/feiwa/openwebui_patch.py:ro
#        entrypoint: ["/bin/sh", "-c", "python3 /app/feiwa/openwebui_patch.py --apply --quiet && exec bash start.sh"]
#
#    (The image declares no ENTRYPOINT and `CMD ["bash","start.sh"]` with WORKDIR
#    /app/backend, so `exec bash start.sh` is exactly what it would have run.  The
#    container runs as root -- `docker inspect .Config.User` -> 0:0 -- so /app is
#    writable and the marker lands at /app/feiwa-openwebui-patch.json, outside the
#    read-only mount.)
#
#    - Survives `docker compose up -d`: the patch is re-applied to every fresh
#      container, and is a no-op on a container that already has it.
#    - Survives an image re-pull SAFELY: the sha256 no longer matches, the script
#      refuses with a loud message naming both digests, `&&` fails, and the
#      container stops instead of running spliced code.
#    - One wiring for any number of patched files.
#
#    THE TRADE-OFF, stated: fail-loud means an unexpected image change takes the
#    front door down until someone re-derives the patch.  That is only the right
#    shape on a PINNED image, so the same change pinned it -- box2/services.env:
#
#        OPENWEBUI_TAG=main@sha256:1a6399d237dc392a2313e0ca826020b3fd5d22536357840eb63393d18dc8b924
#
#    IT RUNS ON THE CONTAINER'S PYTHON, NOT THIS BOX'S.  The image ships 3.11
#    (measured: 3.11.16) while box2's own interpreter is 3.14, and the first draft
#    of `read()` used Path.read_text(newline=...), which exists only from 3.13 --
#    the entrypoint died with a TypeError before uvicorn ever started.  Caught in
#    a throwaway container before the wiring went live, and now guarded by
#    box2/tests/test_21_webui_patch.py::
#    test_the_patch_script_runs_on_the_container_interpreter.  Keep this file to
#    the oldest interpreter the image might carry.

if __name__ == "__main__":
    raise SystemExit(main())
