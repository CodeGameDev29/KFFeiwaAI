"""Box 3 memory watchdog for long-context / long-media runs on this shared workstation.


**Every memory number here — the thresholds, the log columns, the panic figure above — is
GiB** (vm_stat pages x 16384 / 1024**3), not GB. A sample whose vm_stat output cannot be
parsed, or that reads 0 GiB wired, is NOT a decision: it is logged as VMSTAT-ERROR and
skipped, because 0 wired looks exactly like "memory has collapsed" and would SIGKILL a
perfectly healthy engine on nothing more than a failed subprocess.

    python memguard.py [--wired-max-gb 48] [--reclaim-min-gb 5] [--pattern P ...] [--log-every S]
                       [--log ~/AI/box3/logs/memguard.log]
                       [--rotate-dir D] [--rotate-max-mb 50] [--rotate-keep 3]
                       [--rotate-every 60] [--rotate-glob '*.log']


the slow test run starts a private copy, pointed with --log at logs/memguard-tests.log so its
1 Hz samples do not interleave with the daemon's 300 s ones (and so the two peak_wired columns,
which mean different things — the daemon's is cumulative since boot — stay apart). Since the
Qwen3.8-27B-4bit `primary` replica shares this
Mac with omni, it also runs permanently as the LaunchDaemon
ai.feiwa.box3.memguard, with the kill order replica engine (:8004) first, omni engine (:8002)
second: `--pattern` may repeat, and on a trip only the first pattern that has a live process is
killed; if memory is still over the line on the next sample, the next one goes. Sample lines
are written every --log-every seconds (every sample inside the warning band); trips always.
Exit code 0; the log shows GUARD TRIPPED lines.
"""
import argparse
import fcntl
import os
import re
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path

PAGE = 16384  # Apple Silicon vm_stat page size

# Log rotation defaults. The installed LaunchDaemon passes none of these, so it picks
# rotation up from here the next time launchd starts it; the tests read these names.
ROTATE_MAX_MB = 50.0      # Box 4 rotates at the same size
ROTATE_KEEP = 3           # name.1 .. name.3, ~200 MB worst case per busy log
ROTATE_EVERY_S = 60.0     # 0 disables rotation entirely
ROTATE_GLOB = "*.log"     # generations (name.log.1) do not match it
GENERATION_RE = re.compile(r"\.\d+$")  # ...and are skipped explicitly, whatever the glob is
ROTATE_LOCK = ".memguard-rotate.lock"  # the slow test run puts a second guard in this directory


def vm():
    """Memory pages from vm_stat, in GiB — or None when the reading cannot be trusted.

    None means: vm_stat could not be run, printed nothing parseable, or reported 0 pages
    wired down. The caller must skip that sample entirely. Returning zeros instead would
    read as `wired 0.0, reclaim 0.0` — under every threshold at once — and kill an engine
    because a subprocess failed, which is the opposite of what this guard is for.
    """
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    v = {}
    for line in out.splitlines()[1:]:
        if ":" in line:
            k, x = line.split(":", 1)
            try:
                v[k.strip()] = int(x.strip().rstrip("."))
            except ValueError:
                continue
    if not v:
        return None
    g = lambda k: v.get(k, 0) * PAGE / 1024**3
    m = {
        "free": g("Pages free"), "inactive": g("Pages inactive"), "speculative": g("Pages speculative"),
        "purgeable": g("Pages purgeable"), "wired": g("Pages wired down"), "active": g("Pages active"),
        "compressed": g("Pages occupied by compressor"),
    }
    return m if m["wired"] > 0 else None


PROC_MATCH_EXCLUDE = re.compile(r"memguard|--pattern")


def engine_pids(pattern):
    """PIDs whose command line matches `pattern` - never a memguard, never this process."""
    out = subprocess.run(["pgrep", "-fl", pattern], capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or PROC_MATCH_EXCLUDE.search(parts[1]):
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid != os.getpid():
            pids.append(pid)
    return pids


def rotate_logs(directory, glob=ROTATE_GLOB, max_mb=ROTATE_MAX_MB, keep=ROTATE_KEEP):
    """Copy-truncate every oversized log in `directory`; return the lines to write to the log.

    For each regular file matching `glob` whose size exceeds `max_mb`: shift the generations
    (name.<keep-1> -> name.<keep>, ... , name.1 -> name.2, dropping what falls off the end),
    copy the live file to name.1, then truncate it to zero **in place**. The live file is never
    renamed: its writers hold append-mode fds (launchd StandardOutPath, memguard's own --log),
    so after the truncate their next write lands at offset 0 of the same inode.

    Symlinks, directories and anything else that is not a regular file are skipped (lstat, never
    followed), as is any file that already looks like a generation. Every failure is turned into
    a ROTATE-ERROR line instead of an exception: the caller is a memory watchdog and must not die
    because a log could not be copied. The copy/truncate pair is not atomic — a line written in
    between is lost, the same trade logrotate's copytruncate makes.

    The slow test run starts a second guard in the same directory, so the pass is serialised on a
    non-blocking flock of `.memguard-rotate.lock` (a dotfile, outside the default glob): whichever
    guard has it rotates, the other skips this pass. The lock dies with the process, so it can never
    go stale; if it cannot be created at all the pass simply runs unlocked.
    """
    events, limit, keep = [], int(max_mb * 1024 * 1024), max(1, int(keep))
    try:
        candidates = sorted(Path(directory).glob(glob))
    except OSError as e:
        return [f"ROTATE-ERROR listing {directory}: {e}"]
    lock_fd = None
    try:
        lock_fd = os.open(Path(directory) / ROTATE_LOCK, os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        return []  # another memguard is rotating this directory right now
    except OSError:
        if lock_fd is not None:
            os.close(lock_fd)
        lock_fd = None  # unlockable directory: rotate anyway, the single-guard case is the norm
    for p in candidates:
        try:
            if GENERATION_RE.search(p.name):
                continue
            st = p.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_size <= limit:
                continue
            for i in range(keep - 1, 0, -1):
                if os.path.lexists(f"{p}.{i}"):
                    os.replace(f"{p}.{i}", f"{p}.{i + 1}")
            if os.path.islink(f"{p}.1"):  # never write through a symlink left in the way
                os.unlink(f"{p}.1")
            shutil.copyfile(p, f"{p}.1")
            os.truncate(p, 0)
            events.append(f"ROTATED {p} {st.st_size / 1024 ** 2:.1f}MB -> {p}.1")
        except OSError as e:
            events.append(f"ROTATE-ERROR {p}: {e}")
    if lock_fd is not None:
        os.close(lock_fd)  # releases the flock
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wired-max-gb", type=float, default=48.0, help="kill the engine when GPU-wired memory exceeds this, in GiB)")
    ap.add_argument("--reclaim-min-gb", type=float, default=5.0, help="kill when free+inactive+speculative+purgeable drops below this, in GiB")
    ap.add_argument("--pattern", action="append", help="pgrep -f pattern of an engine process; repeat for a kill order (default: engine.py --model)")
    ap.add_argument("--log-every", type=float, default=1.0, help="seconds between routine sample lines (the warning band and trips are always logged)")
    ap.add_argument("--log", default=str(Path(os.environ.get("BOX3_HOME", Path.home() / "AI" / "box3")) / "logs" / "memguard.log"),
                    help="log file (default: the permanent daemon's logs/memguard.log; the slow test run "
                         "points its private guard at logs/memguard-tests.log instead)")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--rotate-dir", default=None,
                    help="directory whose logs are rotated (default: the directory of --log)")
    ap.add_argument("--rotate-max-mb", type=float, default=ROTATE_MAX_MB,
                    help=f"copy-truncate a log once it exceeds this size (default {ROTATE_MAX_MB:g} MB)")
    ap.add_argument("--rotate-keep", type=int, default=ROTATE_KEEP,
                    help=f"generations kept as name.1 .. name.N (default {ROTATE_KEEP})")
    ap.add_argument("--rotate-every", type=float, default=ROTATE_EVERY_S,
                    help=f"seconds between rotation checks, 0 disables rotation (default {ROTATE_EVERY_S:g})")
    ap.add_argument("--rotate-glob", default=ROTATE_GLOB,
                    help=f"which files in --rotate-dir to rotate (default {ROTATE_GLOB!r})")
    a = ap.parse_args()
    patterns = a.pattern or ["engine.py --model"]
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    rotate_dir = Path(a.rotate_dir) if a.rotate_dir else Path(a.log).parent
    peak_wired, last_log, last_rotate = 0.0, 0.0, 0.0
    with open(a.log, "a") as f:  # append mode: survives this file being rotated under it
        f.write(f"# memguard start {time.strftime('%F %T')} wired_max={a.wired_max_gb} reclaim_min={a.reclaim_min_gb} "
                f"kill_order={patterns} pid={os.getpid()}"
                + (f" rotate_dir={rotate_dir} rotate_glob={a.rotate_glob} rotate_max_mb={a.rotate_max_mb:g} "
                   f"rotate_keep={a.rotate_keep} rotate_every={a.rotate_every:g}s" if a.rotate_every > 0 else "")
                + "\n")
        f.flush()
        while True:
            m = vm()
            if m is None:
                # Not a reading, so not a decision: never kill on input we could not parse.
                f.write(f"{time.strftime('%F %T')} VMSTAT-ERROR vm_stat unreadable or reported 0 GiB "
                        f"wired - sample skipped, no kill decision made\n")
                f.flush()
                time.sleep(a.interval)
                continue
            reclaim = m["free"] + m["inactive"] + m["speculative"] + m["purgeable"]
            peak_wired = max(peak_wired, m["wired"])
            warning = m["wired"] > 0.9 * a.wired_max_gb or reclaim < 2 * a.reclaim_min_gb
            if warning or time.time() - last_log >= a.log_every:
                f.write(f"{time.strftime('%T')} free={m['free']:.1f} inact={m['inactive']:.1f} reclaim={reclaim:.1f} "
                        f"wired={m['wired']:.1f} active={m['active']:.1f} comp={m['compressed']:.1f} peak_wired={peak_wired:.1f}"
                        f"{' WARN' if warning else ''}\n")
                f.flush()
                last_log = time.time()
            if m["wired"] > a.wired_max_gb or reclaim < a.reclaim_min_gb:
                for pattern in patterns:
                    pids = engine_pids(pattern)
                    if pids:
                        break
                else:
                    pattern, pids = None, []
                f.write(f"!!! {time.strftime('%F %T')} GUARD TRIPPED wired={m['wired']:.1f} reclaim={reclaim:.1f} "
                        f"-> SIGKILL {pids} ({pattern or 'no matching process'})\n")
                f.flush()
                for p in pids:
                    try:
                        os.kill(p, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                time.sleep(3)
            # Rotation runs last and on its own time gate: it is secondary to the kill decision
            # above and must never delay it. A 50 MB copy costs ~30 ms here, once a minute.
            if a.rotate_every > 0 and time.time() - last_rotate >= a.rotate_every:
                last_rotate = time.time()
                try:
                    lines = rotate_logs(rotate_dir, a.rotate_glob, a.rotate_max_mb, a.rotate_keep)
                except Exception as e:  # belt and braces: the memory guard outlives any rotation bug
                    lines = [f"ROTATE-ERROR {rotate_dir}: {e!r}"]
                if lines:
                    for line in lines:
                        f.write(f"{time.strftime('%F %T')} {line}\n")
                    f.flush()
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
