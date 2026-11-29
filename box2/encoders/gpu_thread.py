r"""GPU work on a FIXED, small set of threads -- and why a thread is not free.

THIS FILE EXISTS TWICE, byte for byte: box2/encoders/gpu_thread.py (port 8300) and
box2/voice/gpu_thread.py (port 8200). The two services run from different venvs
and neither imports the other; box2/tests/test_17_gpu_threads.py fails the day the
copies differ, so a fix to one is a fix to both. No torch import at module level:
the test interpreter has no torch, and this file must be testable there.


    CUDA context + three small tensors            257.5 MiB   torch allocated  0.25
    thread A runs one GEMM                        355.5       torch allocated +32.00
    thread B runs one GEMM (A still alive)        451.5       torch allocated +32.00
    torch._C._cuda_clearCublasWorkspaces()        counter unchanged, allocated -32.00
    + torch.cuda.empty_cache()                    counter -32
    thread A exits; thread C runs a GEMM          +32 only -- C reuses A's pooled handle

Every OS thread that runs a torch GEMM reserves a cuBLAS handle from torch's handle
pool and keeps it for as long as the thread lives, and torch gives every (handle,
stream) pair its own workspace: torch.backends.cuda.cublas_workspace_size(), 32 MiB
on this card. So each GPU thread costs ~96 MiB of card: 32 MiB of workspace that
`_cuda_clearCublasWorkspaces()` + `empty_cache()` can give back, and ~64 MiB of
handle that nothing gives back short of a process restart. A thread that exits
returns its handle to torch's pool, not to the driver.


THE FIX is this class: a dedicated ThreadPoolExecutor of `max_workers` threads per
process (1 for the encoders, VOICE_GPU_THREADS = 2 for voice), used through
`loop.run_in_executor` for every call that touches CUDA, so the handle count is
bounded by the thread count for the life of the process. CPU-only work (the voice
VAD) stays on `asyncio.to_thread`: it never creates a cuBLAS handle.
"""
from __future__ import annotations

import asyncio
import functools
import threading
from concurrent.futures import ThreadPoolExecutor

MIB = 1024 * 1024


class GpuThreads:
    """A fixed pool of `max_workers` threads that every CUDA call goes through.

    `run()` is the drop-in for `asyncio.to_thread` on GPU work. `info()` is what
    /health reports: the cap, and how many distinct threads have really run GPU
    work (`threads_used`) -- the number that decides how many cuBLAS handles and
    workspaces the process holds."""

    def __init__(self, max_workers: int, name: str):
        n = int(max_workers)
        if n < 1:
            raise ValueError(
                f"GPU thread count must be >= 1, got {max_workers!r}: every GPU call "
                "needs a thread to run on (box2/encoders/gpu_thread.py)"
            )
        self.max_workers = n
        self.name = name
        self.executor = ThreadPoolExecutor(max_workers=n, thread_name_prefix=name)
        self._lock = threading.Lock()
        self._threads: dict[int, str] = {}
        self.calls = 0

    async def run(self, fn, /, *args, **kwargs):
        """Run `fn(*args, **kwargs)` on one of this pool's threads and await it.

        Like `asyncio.to_thread`, a cancelled awaiter does not stop a call that has
        already started; it runs to completion on its thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self.executor, functools.partial(self._call, fn, args, kwargs)
        )

    def _call(self, fn, args, kwargs):
        me = threading.current_thread()
        with self._lock:
            self._threads[me.ident] = me.name
            self.calls += 1
        return fn(*args, **kwargs)

    def info(self) -> dict:
        with self._lock:
            names = sorted(self._threads.values())
            calls = self.calls
        return {
            "max_workers": self.max_workers,
            "threads_used": len(names),
            "thread_names": names,
            "calls": calls,
            "why": "one cuBLAS handle (~96 MiB of card) per thread that ever ran a "
                   "GEMM; see gpu_thread.py",
        }


def cublas_workspace_mib(torch_mod=None):
    """torch's per-(handle, stream) cuBLAS workspace in MiB, or None when this torch
    does not say. Call it on a GPU thread after CUDA is up: the size depends on the
    device, and asking from the event loop thread is a CUDA call on a thread that
    should never make one."""
    try:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415 - torch-free at import time
        backend = getattr(getattr(torch_mod, "backends", None), "cuda", None)
        size = getattr(backend, "cublas_workspace_size", None)
        if size is None:
            return None
        size = size() if callable(size) else size
        return round(int(size) / MIB, 1)
    except Exception:  # noqa: BLE001 - a health field must never break a service
        return None


def clear_cublas_workspaces(torch_mod=None) -> bool:
    """Give every cuBLAS workspace back to torch's caching allocator (all threads'
    -- the map is process-wide), so the `empty_cache()` after it can return them to
    the driver. True when the call exists and ran.

    THE CALLER MUST HOLD WHATEVER STOPS A torch GEMM RUNNING CONCURRENTLY on another
    thread: a workspace freed under a GEMM that is about to launch with it can be
    handed to another tensor first. The encoders call it inside GPU_LOCK on their
    one GPU thread; voice holds tts_lock, which every torch-on-CUDA call there takes.
    The next GEMM re-allocates 32 MiB from the cache, which costs nothing
    measurable."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    fn = getattr(getattr(torch_mod, "_C", None), "_cuda_clearCublasWorkspaces", None)
    if fn is None:
        return False
    fn()
    return True
