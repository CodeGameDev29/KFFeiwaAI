"""Model loading, batching and scoring for the Box 2 encoder services.

Two Qwen3 encoders, both 0.6B, both bfloat16, both resident on the same CUDA
device for the life of the process:

    Qwen/Qwen3-Embedding-0.6B   1024-dim retrieval embeddings (services.env
                                EMBEDDING_MODEL / EMBEDDING_DIM)
    Qwen/Qwen3-Reranker-0.6B    cross-encoder relevance scores (RERANKER_MODEL)

Why plain `transformers` and not sentence-transformers / vLLM / a container:

  - NOT a container. The platform design:
    the NVIDIA Container Toolkit mounts /usr/lib/wsl/lib, which is enough for Ada
    and earlier but not for sm_120 — this box measured the Blackwell PTX JIT at
    /usr/lib/wsl/drivers/nvhm.inf_amd64_*/ and NOT on the default loader path.
    Every GPU workload on Box 2 therefore runs outside containers.
  - NOT WSL. The one vLLM instance in WSL is reserved for the extraction/fallback
    model (services.env EXTRACTION_*), which already claims 0.55 of the card.
  - NOT sentence-transformers. It is a third copy of the same three lines of
    pooling code plus a dependency that pins its own torch. The model cards'
    plain-transformers recipes are reproduced here EXACTLY; the two card examples
    are re-run by box2/tests/test_30_vectorstore.py.

The two card recipes, and the traps in them:

  Embedding: last-token pooling, then L2 normalise. The tokenizer for
  Qwen3-Embedding-0.6B ALREADY appends <|endoftext|> (151643) to every input —
  measured on this box, `tok("hello world")` -> [14990, 1879, 151643]. That is
  the end-of-sequence marker the pooled last token is read from, so the model
  card's snippet never adds one by hand and neither does this file. Appending a
  second one is not a no-op: it moved the card's own similarity example from
  0.7637/0.1403 (matching the card's 0.7646/0.1414 to bf16 rounding) to
  0.8465/0.1787. Note also that the tokenizer's `eos_token` is <|im_end|>, NOT
  the token it appends — reading tok.eos_token and adding it is the wrong fix.
  Queries get the instruction prefix ("Instruct: {task}\nQuery:{q}"), documents
  get none; the asymmetry is the model's training, not a style choice.

  Reranker: the score is a yes/no decision, not a similarity. The pair goes into
  the card's chat prompt and the score is softmax over the logits of the `yes`
  and `no` tokens at the final position. Padding is LEFT for both models so that
  "final position" is the real last token of every row in a batch.

Batching: inputs are tokenized once, sorted long-first, then packed into batches
bounded by BOTH a row count (ENCODERS_BATCH_SIZE, default 32) and a padded-token
budget (ENCODERS_MAX_BATCH_TOKENS, default 8192). The token budget is what keeps
a batch of 32 x 8192-token documents from claiming several GB of activations on a
card that is also hosting the extraction model.


  1. **PyTorch on Windows falls back to the MATH attention kernel for GQA.**
     Qwen3-0.6B has 16 query heads and 8 KV heads. transformers passes that
     straight to SDPA with `enable_gqa=True` whenever there is no attention mask
     (`use_gqa_in_sdpa`), and PyTorch's fused kernels reject a head-count
     mismatch for dense inputs: "both fused kernels require query, key and value
     to have the same num_heads". Flash is not even compiled into this Windows
     wheel ("Torch was not compiled with flash attention") and cuDNN attention is
     runtime-disabled, so the fallback is the MATH backend, which materialises
     the full [1, 16, L, L] score matrix. One 8192-token embedding then peaked at
     11,941 MiB and took 4.8 s. Expanding the KV heads first (`repeat_kv`, which
     is exactly what enable_gqa does internally) lets the memory-efficient kernel
     run: the same call becomes 507 MiB-of-activations and 0.5 s — 9.5x faster
     and 5x smaller, cosine 0.99989 against the unpatched output (bfloat16
     accumulation order, not a different answer). `_expand_kv_heads_in_sdpa()`
     below does that, and it is guarded: if a future transformers moves the
     symbol, the service still serves, /health reports the failure, and the
     token budget below is what keeps the card safe.

  2. **The reranker's lm_head is 151,669 wide and only two of those columns are
     read.** Running `AutoModelForCausalLM.__call__` materialises logits for
     EVERY position: 8 rows x 3,901 tokens x 151,669 x 2 B = 9.5 GB, to then
     index `[:, -1, :]`. Running the base `Qwen3Model` and multiplying only the
     last position by the `yes`/`no` rows of the output embedding gives the same
     score to four decimals (0.999512 vs 0.999499) with peak memory 13,673 ->
     5,379 MiB.


After every request the allocator is trimmed back if it is holding more than
ENCODERS_VRAM_RELEASE_MIB (default 4096): torch never returns a cached arena on
its own, and a co-tenant vLLM sizing itself at 0.55 of the card cannot start
beside an encoder process squatting on 13 GB it is not using.

"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

try:  # started as `uvicorn encoders.main:app --app-dir box2` (run_encoders.ps1)
    from encoders.gpu_thread import clear_cublas_workspaces, cublas_workspace_mib
except ImportError:  # started from inside box2/encoders
    from gpu_thread import clear_cublas_workspaces, cublas_workspace_mib

# Defaults for the instruction the two models are conditioned on. Both model
# cards use this exact task string for retrieval; callers may override it
# per-request (`instruction`), which is what makes these models "instruction
# aware" in the card's table.
DEFAULT_EMBED_TASK = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
DEFAULT_RERANK_TASK = DEFAULT_EMBED_TASK

# The reranker's prompt, verbatim from the model card. The <think></think> pair in
# the suffix is not decoration: it is what puts the model at the position where
# the next token is the yes/no answer.
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based "
    'on the Query and the Instruct provided. Note that the answer can only be "yes" '
    'or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _int_env(name, default):
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


def _bool_env(name, default=True):
    return (os.environ.get(name) or ("1" if default else "0")).strip().lower() not in (
        "0", "false", "no", "off", ""
    )


def _expand_kv_heads_in_sdpa():
    """Make transformers expand KV heads before SDPA instead of asking for GQA.

    See trap 1 in the module docstring. `use_gqa_in_sdpa` is a small predicate in
    transformers.integrations.sdpa_attention; when it returns False the caller
    takes its own `repeat_kv` path, which is what enable_gqa does internally and
    is what lets PyTorch's memory-efficient kernel accept the tensors. Returns
    (ok, note) — never raises, because a service that will not start is worse
    than a service that is slow."""
    try:
        from transformers.integrations import sdpa_attention as _sdpa
    except ImportError as exc:  # a future transformers moved it
        return False, f"transformers.integrations.sdpa_attention not importable: {exc}"
    if not hasattr(_sdpa, "use_gqa_in_sdpa"):
        return False, (
            "transformers.integrations.sdpa_attention.use_gqa_in_sdpa is gone — "
            "re-measure attention memory before trusting ENCODERS_MAX_LEN_EMBED"
        )
    _sdpa.use_gqa_in_sdpa = lambda attention_mask, key, value: False
    return True, "repeat_kv before SDPA (memory-efficient kernel)"


@dataclass
class EncoderConfig:
    """Everything this service is allowed to decide comes from services.env.

    box2/services.env is the single source of truth on this box (the role
    box1/serving.env plays on Box 1); scripts/run_encoders.ps1 reads it and puts
    these in the environment. The defaults below exist so the module is runnable
    by hand, not so the values can drift."""

    embedding_model: str = field(
        default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    )
    reranker_model: str = field(
        default_factory=lambda: os.environ.get("RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B")
    )
    model_dir: str = field(
        default_factory=lambda: os.environ.get(
            "ENCODERS_MODEL_DIR", str(Path(__file__).resolve().parents[2] / "models" / "encoders")
        )
    )
    device: str = field(default_factory=lambda: os.environ.get("ENCODERS_DEVICE", "cuda"))
    dtype: str = field(default_factory=lambda: os.environ.get("ENCODERS_DTYPE", "bfloat16"))
    embedding_dim: int = field(default_factory=lambda: _int_env("EMBEDDING_DIM", 1024))
    batch_size: int = field(default_factory=lambda: _int_env("ENCODERS_BATCH_SIZE", 32))
    max_len_embed: int = field(default_factory=lambda: _int_env("ENCODERS_MAX_LEN_EMBED", 8192))
    max_len_rerank: int = field(default_factory=lambda: _int_env("ENCODERS_MAX_LEN_RERANK", 4096))
    # 8192 padded tokens per forward. Measured with the memory-efficient kernel:
    # ~32k tokens in one batch peaked at 5.4 GiB, 8k lands near 1.4 GiB. The card
    # is shared with the extraction vLLM at 0.55 of 24 GB, so the encoders' peak
    # is a budget item, not a throughput knob.
    max_batch_tokens: int = field(
        default_factory=lambda: _int_env("ENCODERS_MAX_BATCH_TOKENS", 8192)
    )
    # Trim the caching allocator after a request that grew it past this. torch
    # never gives an arena back on its own; a co-tenant vLLM cannot start beside
    # a process squatting on VRAM it is not using.
    release_vram_above_mib: int = field(
        default_factory=lambda: _int_env("ENCODERS_VRAM_RELEASE_MIB", 4096)
    )
    expand_kv_heads: bool = field(
        default_factory=lambda: _bool_env("ENCODERS_SDPA_EXPAND_KV", True)
    )

    @property
    def torch_dtype(self):
        if self.dtype not in _DTYPES:
            raise ValueError(
                f"ENCODERS_DTYPE={self.dtype!r} is not one of {sorted(_DTYPES)} "
                "(services.env sets bfloat16 — Blackwell sm_120 has native bf16)"
            )
        return _DTYPES[self.dtype]


def _batches(order, lengths, max_rows, max_tokens):
    """Yield lists of indices. `order` is long-first, so the first item in a batch
    sets the padded width and the budget is exact rather than optimistic."""
    batch = []
    width = 0
    for idx in order:
        new_width = max(width, lengths[idx])
        if batch and (len(batch) >= max_rows or new_width * (len(batch) + 1) > max_tokens):
            yield batch
            batch, width = [idx], lengths[idx]
        else:
            batch.append(idx)
            width = new_width
    if batch:
        yield batch


def _last_token_pool(last_hidden_states, attention_mask):
    """Model-card helper, unchanged. Correct for left OR right padding."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


def instruct(task, query):
    """The query-side prefix, byte for byte from the model card (no space after
    'Query:' — the card's own example output depends on it)."""
    return f"Instruct: {task}\nQuery:{query}"


class EncoderStack:
    """Both encoders, loaded once at startup and never unloaded.

    Not lazily loaded: this is a service, and a first request that pays a 4 s
    model load is a service that looks broken. `load()` is called from the app's
    lifespan and logs what it cost."""

    def __init__(self, config=None):
        self.config = config or EncoderConfig()
        self.embed_tokenizer = None
        self.embed_model = None
        self.rerank_tokenizer = None
        self.rerank_model = None
        self.rerank_prefix_ids = []
        self.rerank_suffix_ids = []
        self.token_yes = None
        self.token_no = None
        # [2, hidden] slice of the reranker's output embedding: the `no` and `yes`
        # rows, in that order. See trap 2 in the module docstring.
        self.rerank_yes_no_weight = None
        self.attention_note = "not loaded"
        self.load_seconds = {}
        self.loaded_at = None
        # Snapshot taken once, at the end of load(). `vram()` reads the LIVE
        # allocator, which grows the first time a long input is embedded and never
        # shrinks — a fine operational number and a useless "cost of the models"
        # one. Both are reported; only this one is stable enough to record.
        self.vram_at_load = {}
        # Read once, on the GPU thread, at the end of load() (the size depends on
        # the device); /health reports it. None until loaded.
        self.cublas_workspace_mib = None
        # How many trims also cleared the cuBLAS workspaces (trap 4).
        self.cublas_workspaces_cleared = 0

    # ------------------------------------------------------------------ load

    def load(self, log=print):
        cfg = self.config
        if cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "ENCODERS_DEVICE=cuda but torch.cuda.is_available() is False. This "
                "service exists to keep the encoders ON THE GPU; "
                "it refuses to fall back to CPU silently. Check the venv's torch "
                "build: it must be a cu128-or-newer wheel for sm_120 "
                "(box2/encoders/requirements.txt pins the one that was verified)."
            )
        # Belt for this thread; the braces are @torch.inference_mode() on embed()
        # and rerank(), because grad mode is thread-local and requests arrive on
        # uvicorn's worker threads (trap 3 in the module docstring).
        torch.set_grad_enabled(False)
        t_all = time.time()

        if cfg.expand_kv_heads:
            ok, note = _expand_kv_heads_in_sdpa()
            self.attention_note = note if ok else f"DEGRADED, math kernel: {note}"
        else:
            self.attention_note = (
                "DEGRADED, math kernel: ENCODERS_SDPA_EXPAND_KV=0 was set by hand"
            )
        log(f"attention: {self.attention_note}")

        t0 = time.time()
        self.embed_tokenizer = AutoTokenizer.from_pretrained(
            cfg.embedding_model, padding_side="left", cache_dir=cfg.model_dir
        )
        self.embed_model = (
            AutoModel.from_pretrained(
                cfg.embedding_model, dtype=cfg.torch_dtype, cache_dir=cfg.model_dir
            )
            .to(cfg.device)
            .eval()
        )
        self.load_seconds["embedding"] = round(time.time() - t0, 2)
        log(f"loaded {cfg.embedding_model} in {self.load_seconds['embedding']} s")

        t0 = time.time()
        self.rerank_tokenizer = AutoTokenizer.from_pretrained(
            cfg.reranker_model, padding_side="left", cache_dir=cfg.model_dir
        )
        self.rerank_model = (
            AutoModelForCausalLM.from_pretrained(
                cfg.reranker_model, dtype=cfg.torch_dtype, cache_dir=cfg.model_dir
            )
            .to(cfg.device)
            .eval()
        )
        self.rerank_prefix_ids = self.rerank_tokenizer.encode(
            RERANK_PREFIX, add_special_tokens=False
        )
        self.rerank_suffix_ids = self.rerank_tokenizer.encode(
            RERANK_SUFFIX, add_special_tokens=False
        )
        self.token_yes = self.rerank_tokenizer.convert_tokens_to_ids("yes")
        self.token_no = self.rerank_tokenizer.convert_tokens_to_ids("no")
        # Trap 2: keep only the two output-embedding rows the score reads, so the
        # forward never materialises a 151,669-wide logit tensor per position.
        # Qwen3's lm_head is bias-free, and tie_word_embeddings=True here, so this
        # slice is the whole computation.
        out_emb = self.rerank_model.get_output_embeddings()
        if out_emb is not None and hasattr(self.rerank_model, "model"):
            self.rerank_yes_no_weight = (
                out_emb.weight[[self.token_no, self.token_yes]].float().clone()
            )
        else:  # unexpected architecture — fall back to the model card's full logits
            log("reranker has no separable output embedding; using full logits")
        self.load_seconds["reranker"] = round(time.time() - t0, 2)
        log(f"loaded {cfg.reranker_model} in {self.load_seconds['reranker']} s")

        # Warm both graphs. The first CUDA matmul of a process pays kernel
        # selection and allocator growth; paying it here keeps the first real
        # request honest and makes the VRAM number in /health the steady-state one.
        t0 = time.time()
        self.embed(["warmup"], input_type="query")
        self.rerank("warmup", ["warmup document"])
        self.load_seconds["warmup"] = round(time.time() - t0, 2)
        self.load_seconds["total"] = round(time.time() - t_all, 2)
        self.loaded_at = time.time()
        self.cublas_workspace_mib = cublas_workspace_mib(torch)
        self.vram_at_load = self.vram()
        log(
            f"warmup {self.load_seconds['warmup']} s; total {self.load_seconds['total']} s; "
            f"VRAM {self.vram_at_load}"
        )
        return self.load_seconds

    @property
    def ready(self):
        return self.embed_model is not None and self.rerank_model is not None

    # ------------------------------------------------------------------ info

    def trim_allocator(self):
        """Give a large cached arena back to the driver.

        Called after every request. `empty_cache()` costs a device synchronise
        (sub-millisecond here) and only runs when the allocator is actually
        holding more than the threshold, so the common small request pays
        nothing. Without it one 8192-token embedding leaves the process holding
        gigabytes forever, and the extraction vLLM cannot claim its 0.55 share.

        The cuBLAS workspaces are cleared first (trap 4): they are allocated, so
        `empty_cache()` alone never frees one. Safe here and only here because
        main.py calls this inside GPU_LOCK on the one GPU thread, so no GEMM can be
        in flight; the next one re-allocates its 32 MiB from the cache."""
        cfg = self.config
        if not torch.cuda.is_available() or cfg.release_vram_above_mib <= 0:
            return False
        if torch.cuda.memory_reserved() / 1024**2 <= cfg.release_vram_above_mib:
            return False
        if clear_cublas_workspaces(torch):
            self.cublas_workspaces_cleared += 1
        torch.cuda.empty_cache()
        return True

    def vram(self):
        if not torch.cuda.is_available():
            return {}
        free, total = torch.cuda.mem_get_info()
        return {
            "process_allocated_mib": round(torch.cuda.memory_allocated() / 1024**2),
            "process_reserved_mib": round(torch.cuda.memory_reserved() / 1024**2),
            "device_used_mib": round((total - free) / 1024**2),
            "device_total_mib": round(total / 1024**2),
        }

    def device_info(self):
        cfg = self.config
        info = {
            "device": cfg.device,
            "dtype": cfg.dtype,
            "torch": torch.__version__,
            "attention": self.attention_note,
        }
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            info.update(
                device_name=torch.cuda.get_device_name(0),
                compute_capability=f"{cap[0]}.{cap[1]}",
                cuda=torch.version.cuda,
            )
        return info

    # ------------------------------------------------------------------ embed

    @torch.inference_mode()
    def embed(self, texts, input_type="document", instruction=None):
        """(list[list[float]] L2-normalised, prompt_tokens).

        `input_type` is the one non-OpenAI knob this endpoint takes, and it is not
        optional in spirit: Qwen3-Embedding is asymmetric. A query embedded as a
        document loses measurable recall, and there is no way to infer which a
        string is. Default is "document", because ingest is the bulk path and a
        wrong default there would be silently baked into the store."""
        cfg = self.config
        task = instruction or DEFAULT_EMBED_TASK
        if input_type == "query":
            texts = [instruct(task, t) for t in texts]

        encoded = self.embed_tokenizer(
            texts, padding=False, truncation=True, max_length=cfg.max_len_embed
        )["input_ids"]
        lengths = [len(ids) for ids in encoded]
        order = sorted(range(len(encoded)), key=lambda i: lengths[i], reverse=True)

        out = [None] * len(encoded)
        for batch in _batches(order, lengths, cfg.batch_size, cfg.max_batch_tokens):
            padded = self.embed_tokenizer.pad(
                {"input_ids": [encoded[i] for i in batch]},
                padding=True,
                return_tensors="pt",
            ).to(cfg.device)
            hidden = self.embed_model(**padded).last_hidden_state
            pooled = _last_token_pool(hidden, padded["attention_mask"])
            normed = F.normalize(pooled.float(), p=2, dim=1).cpu().tolist()
            for slot, vec in zip(batch, normed):
                out[slot] = vec
        return out, sum(lengths)

    # ----------------------------------------------------------------- rerank

    @torch.inference_mode()
    def rerank(self, query, documents, instruction=None, top_n=None):
        """([(index, relevance_score)] sorted best-first, total_tokens).

        The score is P(yes) from the model card's log_softmax over the `yes`/`no`
        logits at the last position — a calibrated 0..1 relevance, not a cosine.
        Indices are into the CALLER's document list, which is why the sort happens
        after scoring and the original position is carried along."""
        cfg = self.config
        task = instruction or DEFAULT_RERANK_TASK
        pairs = [
            f"<Instruct>: {task}\n<Query>: {query}\n<Document>: {doc}" for doc in documents
        ]
        # Truncate the pair, never the framing: the prefix carries the
        # instruction and the suffix is what makes the next token a yes/no.
        body_budget = cfg.max_len_rerank - len(self.rerank_prefix_ids) - len(self.rerank_suffix_ids)
        bodies = self.rerank_tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=body_budget,
        )["input_ids"]
        rows = [self.rerank_prefix_ids + body + self.rerank_suffix_ids for body in bodies]
        lengths = [len(r) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: lengths[i], reverse=True)

        scores = [0.0] * len(rows)
        for batch in _batches(order, lengths, cfg.batch_size, cfg.max_batch_tokens):
            padded = self.rerank_tokenizer.pad(
                {"input_ids": [rows[i] for i in batch]},
                padding=True,
                return_tensors="pt",
            ).to(cfg.device)
            if self.rerank_yes_no_weight is not None:
                hidden = self.rerank_model.model(**padded).last_hidden_state[:, -1]
                stacked = hidden.float() @ self.rerank_yes_no_weight.T
            else:
                logits = self.rerank_model(**padded).logits[:, -1, :]
                stacked = torch.stack(
                    [logits[:, self.token_no], logits[:, self.token_yes]], dim=1
                ).float()
            probs = torch.nn.functional.log_softmax(stacked, dim=1)[:, 1].exp().cpu().tolist()
            for slot, p in zip(batch, probs):
                scores[slot] = p

        ranked = sorted(enumerate(scores), key=lambda t: t[1], reverse=True)
        if top_n:
            ranked = ranked[: int(top_n)]
        return ranked, sum(lengths)
