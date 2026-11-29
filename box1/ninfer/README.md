# The NInfer serving artifact for `primary`

The record for the serving artifact behind the `primary` role on NInfer (the
C++/CUDA inference runtime): where it came from, what it is, and how to
verify it. No weights are in this repository - the pins below are the
record, and the licences are in the repo's `NOTICE`.

| | |
|---|---|
| Official NVFP4 build | `neroued/Qwen3.8-27B-nvfp4-NInfer` @ `a107ba1b5b0609d9ca90d5ed61439f5f5cc7d64d` (the NInfer author's own build; Apache-2.0) |
| Serving file | `qwen3_8_27b_nvfp4.ninfer`, LFS sha256 `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82` (23,719,715,844 B) |
| Format | an NInfer v3 container - no v2-to-v3 upgrade is needed |
| Base model | `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (official, not abliterated; licence per the card at that revision: apache-2.0) |
| What `primary` serves | this official build |

## Verification

Every artifact is verified byte for byte before the engine loads it:

- `../scripts/verify_staged_weights.py` checks a staged artifact against the
  Hugging Face Hub's own hashes (LFS sha256 where the Hub records one; size
  and git blob sha1 elsewhere), and with `--wsl` the copy the engine
  actually loads.
- A `MANIFEST-local.txt` beside the files carries `sha256sum` lines for
  every file; `sha256sum -c MANIFEST-local.txt` is the local re-check.

## The chat template

The artifact's vendor chat template raises on some reasoning-effort values
the platform sends. The serve loop therefore passes the compatibility
template `../chat_template.primary.jinja` to the engine; it handles the
reasoning-effort mapping (including the values the vendor template rejects)
and was checked render-for-render against the engine's own Jinja evaluator.
