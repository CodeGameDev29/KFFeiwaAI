# Start ComfyUI serving on 0.0.0.0:8188 (system contract: http://box4:8188).
# Output goes to box4\logs\comfyui.log (the boot-time SYSTEM task has no console).
$RepoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
# The ComfyUI installs live OUTSIDE the repo, beside the checkout.
$ComfyDir = Join-Path (Split-Path $RepoRoot -Parent) "ComfyUI-next"
$DataDir = Join-Path (Split-Path $RepoRoot -Parent) "ComfyUI"
$log = "$RepoRoot\box4\logs\comfyui.log"

New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
if ((Test-Path $log) -and (Get-Item $log).Length -gt 50MB) { Move-Item $log "$log.1" -Force }
$env:PYTHONUNBUFFERED = "1"
# cmd-level redirect merges stdout+stderr cleanly; PowerShell 5.1 would wrap each stderr line
# in an ErrorRecord and set $? false even on a clean exit.
$py = "$ComfyDir\.venv\Scripts\python.exe"
cmd /c "`"$py`" `"$ComfyDir\main.py`" --listen 0.0.0.0 --port 8188 --input-directory `"$DataDir\input`" --output-directory `"$DataDir\output`" --temp-directory `"$DataDir`" >> `"$log`" 2>&1"
# Hand the child's exit code to Task Scheduler: without this the wrapper always exits 0,
# the task's last result is "success" however ComfyUI died, and restart-on-failure never fires.
exit $LASTEXITCODE
