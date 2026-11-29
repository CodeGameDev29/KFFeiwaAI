"""Verify a staged model artifact against the Hugging Face Hub's own hashes. No admin needed.


What it does, in order:
  1. reads MODEL_ARTIFACT / STAGING_DIR / WSL_MODEL_DIR from --env-file (default
     box1/serving.env; same tolerant parser as serve_primary.sh: BOM, CRLF, # comments);
  2. asks the Hub for the repo's file list with per-file metadata
     (`HfApi().model_info(repo, revision, files_metadata=True)`): an LFS file carries its
     sha256 (`siblings[].lfs.sha256`); a non-LFS file carries only its size and git blob id;
  3. writes <STAGING_DIR>\\sha256sums.txt - `<sha256>  <path>` per LFS file (the format
     `sha256sum -c` reads; box1/scripts/stage_weights_wsl.sh uses it inside WSL), then a
     `# sizes` block (`# size <bytes>  <path>`, every file) and a `# gitblob` block
     (`# gitblob <sha1>  <path>`, every non-LFS file). `#` lines are comments to sha256sum;
  4. hashes every staged file (streaming, 16 MiB buffer) and prints PASS/FAIL per file with
     its size, elapsed seconds and MB/s (1 MB = 10^6 bytes). LFS files are checked by sha256
     and size. Non-LFS files have no sha256 on the Hub: they are checked by size AND by their
     git blob id, sha1("blob <size>\\0" + content) - stronger than the size-only check the
     brief asked for, and free, since those files are small;
  5. with --wsl, does the same for WSL_MODEL_DIR inside the distro (`sha256sum` on the ext4
     path, `~` expanded inside WSL; timing taken inside WSL, so wsl.exe start-up is not in it).


Token: the Hub is asked anonymously unless HF_TOKEN is set in the environment; a gated or
private repo fails with exit 2 and says so.

Exit: 0 every file PASS; 1 any FAIL (missing, wrong size, wrong hash); 2 setup error (env
file, Hub API). Idempotent: re-running rewrites sha256sums.txt from the Hub and re-hashes.


usage:
  python box1/scripts/verify_staged_weights.py [--env-file box1/serving.env] [--wsl]
                                               [--revision auto|main|<sha>] [--distro Ubuntu]
"""
import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

BUF_BYTES = 16 * 1024 * 1024
SUMS_NAME = "sha256sums.txt"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV = REPO_ROOT / "box1" / "serving.env"


def parse_env(path):
    """KEY=VALUE pairs, tolerating a UTF-8 BOM, CRLF, blank lines and # comments."""
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    if text.startswith("﻿"):
        text = text[1:]
    values = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def staged_revision(staging):
    """The commit snapshot_download recorded for every file in local_dir mode, or None."""
    meta_dir = staging / ".cache" / "huggingface" / "download"
    commits = set()
    for meta in meta_dir.rglob("*.metadata"):
        try:
            first = meta.read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError):
            continue
        if first:
            commits.add(first)
    return commits.pop() if len(commits) == 1 else None


def hub_files(repo, revision, token):
    """[{path, size, sha256 (LFS only), blob_id}] from the Hub, plus the resolved commit."""
    from huggingface_hub import HfApi  # imported here so --help works without it

    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=token)
    files = []
    for s in info.siblings:
        lfs = s.lfs
        sha = None
        size = s.size
        if lfs is not None:
            sha = lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256
            size = lfs["size"] if isinstance(lfs, dict) else lfs.size
        files.append({"path": s.rfilename, "size": size, "sha256": sha, "blob_id": s.blob_id})
    return info.sha, sorted(files, key=lambda f: f["path"])


def write_sums(staging, repo, commit, files):
    """<STAGING_DIR>/sha256sums.txt, written to a temp name and renamed into place."""
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    lines = [
        f"# sha256sums for {repo} @ {commit}",
        f"# from the Hugging Face API (model_info files_metadata=True), written {now}",
        "# by box1/scripts/verify_staged_weights.py. LFS files below; check with `sha256sum -c`",
        "# ('#' lines are comments to sha256sum). box1/scripts/stage_weights_wsl.sh also reads",
        "# the `# size` and `# gitblob` blocks.",
    ]
    lines += [f"{f['sha256']}  {f['path']}" for f in files if f["sha256"]]
    lines.append("# sizes (bytes, every file in the repo)")
    lines += [f"# size {f['size']}  {f['path']}" for f in files]
    lines.append("# gitblobs (git blob sha1 of each non-LFS file; the Hub has no sha256 for them)")
    lines += [f"# gitblob {f['blob_id']}  {f['path']}" for f in files if not f["sha256"]]
    target = staging / SUMS_NAME
    tmp = staging / (SUMS_NAME + ".partial")
    tmp.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    os.replace(tmp, target)
    return target


def hash_local(path, want_blob):
    """(sha256 hex, git-blob sha1 hex or None, bytes read, seconds) of one file."""
    size = path.stat().st_size
    sha = hashlib.sha256()
    blob = hashlib.sha1(b"blob %d\0" % size) if want_blob else None
    buf = bytearray(BUF_BYTES)
    view = memoryview(buf)
    n = 0
    t0 = time.perf_counter()
    with open(path, "rb", buffering=0) as fh:
        while True:
            k = fh.readinto(view)
            if not k:
                break
            chunk = view[:k]
            sha.update(chunk)
            if blob is not None:
                blob.update(chunk)
            n += k
    return sha.hexdigest(), (blob.hexdigest() if blob else None), n, time.perf_counter() - t0


def run_wsl(distro, script, timeout):
    """Run a bash script inside the distro, delivered on stdin (the conftest pattern: no
    default-shell re-parse of the command line). Returns (rc, stdout text)."""
    r = subprocess.run(["wsl.exe", "-d", distro, "--", "bash", "-s"],
                       input=script.replace("\r\n", "\n").encode("utf-8"),
                       capture_output=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", errors="replace")


_WSL_HASH = r"""
f={path}
want_blob={want_blob}
if [ ! -f "$f" ]; then echo "MISSING"; exit 0; fi
s=$(stat -c %s -- "$f")
t0=$(date +%s.%N)
h=$(sha256sum < "$f" | cut -d' ' -f1)
t1=$(date +%s.%N)
echo "SIZE $s"
echo "SHA256 $h"
echo "T $t0 $t1"
if [ "$want_blob" = 1 ]; then
  echo "BLOB $( (printf 'blob %s\0' "$s"; cat -- "$f") | sha1sum | cut -d' ' -f1)"
fi
"""


def hash_wsl(distro, path, want_blob, timeout=1800):
    rc, out = run_wsl(distro, _WSL_HASH.format(path=shlex.quote(path),
                                               want_blob=1 if want_blob else 0), timeout)
    if rc != 0:
        raise RuntimeError(f"wsl rc {rc}: {out.strip()[:300]}")
    if "MISSING" in out.split():
        return None
    got = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("SIZE", "SHA256", "BLOB", "T"):
            got[parts[0]] = parts[1:]
    size = int(got["SIZE"][0])
    secs = float(got["T"][1]) - float(got["T"][0])
    return got["SHA256"][0], (got["BLOB"][0] if "BLOB" in got else None), size, secs


def judge(where, f, sha, blob, size, secs):
    """One PASS/FAIL line for one file; returns True on PASS."""
    mbps = (size / 1e6 / secs) if secs > 0 else float("inf")
    timing = f"{secs:7.2f} s {mbps:8.0f} MB/s"
    problems = []
    if size != f["size"]:
        problems.append(f"size {size} != Hub {f['size']}")
    if f["sha256"]:
        if sha != f["sha256"]:
            problems.append(f"sha256 {sha[:16]}... != Hub {f['sha256'][:16]}...")
        check = f"sha256 {sha[:16]}..."
    else:
        if blob != f["blob_id"]:
            problems.append(f"git blob {blob} != Hub {f['blob_id']}")
        check = f"size+gitblob {str(blob)[:12]}..."
    verdict = "FAIL" if problems else "PASS"
    detail = "; ".join(problems) if problems else check
    print(f"{verdict}  {where:7}  {f['path']:<36} {size:>14,} B  {detail:<40} {timing}",
          flush=True)
    return not problems


def extras(names, files):
    known = {f["path"] for f in files} | {SUMS_NAME}
    return sorted(n for n in names
                  if n not in known and not n.startswith(".cache/") and not n.endswith(".partial"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env-file", default=str(DEFAULT_ENV))
    ap.add_argument("--wsl", action="store_true",
                    help="also hash the WSL ext4 copy at WSL_MODEL_DIR and compare")
    ap.add_argument("--revision", default="auto",
                    help="Hub revision to check against; 'auto' = the staged commit, else main")
    ap.add_argument("--distro", default="Ubuntu")
    args = ap.parse_args()

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    env_path = Path(args.env_file).resolve()
    try:
        cfg = parse_env(env_path)
    except OSError as e:
        print(f"ERROR  cannot read env file {env_path}: {e}")
        return 2
    missing = [k for k in ("MODEL_ARTIFACT", "STAGING_DIR", "WSL_MODEL_DIR") if not cfg.get(k)]
    if missing:
        print(f"ERROR  {env_path} lacks {', '.join(missing)}")
        return 2
    repo, staging, wsl_dir = cfg["MODEL_ARTIFACT"], Path(cfg["STAGING_DIR"]), cfg["WSL_MODEL_DIR"]
    print(f"verify_staged_weights  started {started}")
    print(f"  env file   {env_path}")
    print(f"  artifact   {repo}")
    print(f"  staging    {staging}")
    print(f"  wsl copy   {wsl_dir}" + ("" if args.wsl else "   (not checked: no --wsl)"))

    if not staging.is_dir():
        print(f"FAIL  staging dir {staging} does not exist - run download_model_staging.ps1 "
              f"-EnvFile {env_path} first")
        return 1

    revision = args.revision
    pinned = cfg.get("MODEL_REVISION") or None   # optional key; the pin download_model_staging.ps1 used
    recorded = staged_revision(staging)
    if revision == "auto" and pinned:
        revision = pinned
        how = f"MODEL_REVISION in {env_path.name}"
    elif revision == "auto":
        revision = recorded or "main"
        how = "the commit recorded in the staging dir's .cache metadata" \
            if revision != "main" else "main (no single commit recorded in the staging dir)"
    else:
        how = "given on the command line"
    token = os.environ.get("HF_TOKEN") or None
    try:
        commit, files = hub_files(repo, revision, token)
    except Exception as e:  # noqa: BLE001 - every Hub failure is a setup error here
        kind = type(e).__name__
        hint = ("" if token else " HF_TOKEN is not set in the environment - if this repo is "
                "gated or private, set it and re-run.")
        print(f"ERROR  Hugging Face API model_info({repo!r}, revision={revision!r}) failed: "
              f"{kind}: {str(e)[:300]}.{hint}")
        return 2
    if pinned and revision == pinned and not commit.startswith(pinned):
        print(f"ERROR  MODEL_REVISION {pinned} in {env_path} resolved to Hub commit {commit} - "
              "not the pinned commit (a branch or tag moved?); pin a full commit sha")
        return 2
    if pinned and recorded and not recorded.startswith(pinned):
        print(f"info   staging dir's .cache metadata records commit {recorded}, not the pinned "
              f"{pinned} - the hashes below decide whether the bytes are the pinned ones")
    lfs_n = sum(1 for f in files if f["sha256"])
    total = sum(f["size"] or 0 for f in files)
    print(f"  revision   {commit} ({how}); Hub token: {'HF_TOKEN' if token else 'anonymous'}")
    print(f"  Hub lists  {len(files)} files, {total:,} bytes; {lfs_n} LFS (sha256), "
          f"{len(files) - lfs_n} non-LFS (size + git blob id)")
    sums = write_sums(staging, repo, commit, files)
    print(f"  wrote      {sums}")

    ok = True
    counts = {}
    t_all = time.perf_counter()
    print("--- staging (Windows)")
    passed = 0
    for f in files:
        p = staging / Path(f["path"])
        if not p.is_file():
            print(f"FAIL  staging  {f['path']:<36} MISSING from {staging}")
            ok = False
            continue
        sha, blob, size, secs = hash_local(p, want_blob=not f["sha256"])
        if judge("staging", f, sha, blob, size, secs):
            passed += 1
        else:
            ok = False
    local_names = [q.relative_to(staging).as_posix() for q in staging.rglob("*") if q.is_file()]
    for extra in extras(local_names, files):
        print(f"info  staging  {extra:<36} not in the Hub repo (ignored)")
    counts["staging"] = passed

    if args.wsl:
        print("--- WSL ext4 copy")
        rc, home = run_wsl(args.distro, 'printf "%s" "$HOME"\n', timeout=120)
        home = home.strip()
        if rc != 0 or not home.startswith("/"):
            print(f"ERROR  could not read $HOME inside {args.distro} (rc {rc}): {home!r}")
            return 2
        wsl_abs = home + wsl_dir[1:] if wsl_dir.startswith("~") else wsl_dir
        print(f"  resolved   {wsl_abs}")
        passed = 0
        for f in files:
            path = f"{wsl_abs.rstrip('/')}/{f['path']}"
            try:
                got = hash_wsl(args.distro, path, want_blob=not f["sha256"])
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                print(f"FAIL  wsl      {f['path']:<36} could not hash: {e}")
                ok = False
                continue
            if got is None:
                print(f"FAIL  wsl      {f['path']:<36} MISSING from {wsl_abs}")
                ok = False
                continue
            if judge("wsl", f, *got):
                passed += 1
            else:
                ok = False
        rc, listing = run_wsl(args.distro,
                              f"cd {shlex.quote(wsl_abs)} 2>/dev/null && find . -type f -printf '%P\\n'\n",
                              timeout=120)
        for extra in extras(listing.split("\n") if rc == 0 else [], files):
            if extra:
                print(f"info  wsl      {extra:<36} not in the Hub repo (ignored)")
        counts["wsl"] = passed

    elapsed = time.perf_counter() - t_all
    summary = ", ".join(f"{k} {v}/{len(files)} PASS" for k, v in counts.items())
    print(f"=== {'PASS' if ok else 'FAIL'}  {repo} @ {commit[:12]}: {summary}; "
          f"hashing took {elapsed:.1f} s; finished {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
