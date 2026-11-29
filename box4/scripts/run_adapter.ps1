# Start the OpenAI-compatible image adapter on 0.0.0.0:8189.
# Output goes to box4\logs\adapter.log (the boot-time SYSTEM task has no console).
$RepoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$py = Join-Path (Split-Path $RepoRoot -Parent) "ComfyUI\.venv\Scripts\python.exe"
$log = "$RepoRoot\box4\logs\adapter.log"

New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
if ((Test-Path $log) -and (Get-Item $log).Length -gt 50MB) { Move-Item $log "$log.1" -Force }
$env:PYTHONUNBUFFERED = "1"
# adapter.env holds lane settings, never secrets: every key=value in it is written to the log.
$envFile = "$RepoRoot\adapter.env"
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        $t = $line.Trim()
        if ($t -eq "" -or $t.StartsWith("#") -or -not $t.Contains("=")) { continue }
        $k, $v = $t.Split("=", 2)
        $k = $k.Trim(); $v = $v.Trim()
        $v = ($v -replace '\s+#.*$', '').Trim()             # inline comment
        if ($v.Length -ge 2 -and (($v[0] -eq '"' -and $v[-1] -eq '"') -or ($v[0] -eq "'" -and $v[-1] -eq "'"))) {
            $v = $v.Substring(1, $v.Length - 2).Trim()       # one pair of matching quotes
        }
        if ($k -cnotmatch '^[A-Z][A-Z0-9_]*$') { continue }   # -c: case-sensitive, upper-case keys only
        Set-Item -Path "Env:$k" -Value $v
        Add-Content -Path $log -Value ("{0} adapter.env: {1}={2}" -f (Get-Date -Format s), $k, $v)
    }
}
Set-Location "$RepoRoot\box4\adapter"   # uvicorn resolves main:app from the working directory
cmd /c "`"$py`" -m uvicorn main:app --host 0.0.0.0 --port 8189 >> `"$log`" 2>&1"
# Hand the child's exit code to Task Scheduler: without this the wrapper always exits 0,
# the task's last result is "success" however the adapter died, and restart-on-failure never fires.
exit $LASTEXITCODE
