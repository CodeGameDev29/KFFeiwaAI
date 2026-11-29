# Re-launch 'primary' if port 8000 stops answering - and, under NInfer, restart it if /health says
# the engine has failed. Runs every 5 min via the FeiwaAI-Box1-Watchdog scheduled task
# (install_services.ps1). No admin needed. Every action is logged with a timestamp to
# box1\logs_watchdog.log; a healthy tick logs nothing.
#
# TEST HOOKS (for box1\tests\test_16_watchdog_ninfer.py; the scheduled task passes no arguments):
# -Port, -ServingEnv, -LogFile, -PrimaryLog, -StateFile, -HoldFile, -HealthTimeoutSeconds redirect
# the tick; -MinSecondsBetween503Ticks (default 240, the scheduled task's value) lets the tests put
# two 503 ticks back to back (0) or check the spacing (240); -DryRun logs every decision with
# "[-DryRun: not started]" and starts nothing;
# -NoProcessGuard skips the in-distro pgrep guards (the live engine would answer them) and is
# refused without -DryRun.
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$ServingEnv = '',
    [string]$LogFile = '',
    [string]$PrimaryLog = '',
    [string]$StateFile = '',
    [string]$HoldFile = '',
    [int]$HealthTimeoutSeconds = 10,
    [int]$MaxRestarts = 3,
    [int]$MinSecondsBetween503Ticks = 240,
    [switch]$DryRun,
    [switch]$NoProcessGuard,
    [int]$SetHoldMinutes = 0,
    [string]$HoldReason = '',
    [switch]$ClearHold
)
$RepoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$FleetLogDir = Join-Path $env:LOCALAPPDATA 'FeiwaAI'
if (-not $LogFile)    { $LogFile    = Join-Path $RepoRoot "box1\logs_watchdog.log" }
if (-not $PrimaryLog) { $PrimaryLog = Join-Path $RepoRoot "box1\logs_primary.log" }
if (-not $ServingEnv) { $ServingEnv = Join-Path $RepoRoot "box1\serving.env" }
if (-not $StateFile)  { $StateFile  = Join-Path $FleetLogDir 'watchdog_state.json' }
if (-not $HoldFile)   { $HoldFile   = Join-Path $FleetLogDir 'watchdog.hold' }
$SwapEnvFile = Join-Path $RepoRoot "box1\serving.env"
$StartupGraceSecondsVllm   = 420
$StartupGraceSecondsNinfer = 180
$ClockSkewToleranceSeconds = 60
$StateMaxAgeSeconds = 900
$HoldMaxMinutes     = 240
$HoldDefaultMinutes = 180
$DryNote = if ($DryRun) { " [-DryRun: not started]" } else { "" }

function Test-Port($port) {
    try { (New-Object Net.Sockets.TcpClient("127.0.0.1", $port)).Close(); $true } catch { $false }
}
function Now-Stamp { Get-Date -Format "yyyy-MM-dd HH:mm:ss" }
function Log([string]$msg) {
    $dir = Split-Path $LogFile -Parent
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    Add-Content -Path $LogFile -Value "$(Now-Stamp) $msg"
}
function ConvertFrom-Stamp([string]$s) {
    # ParseExact in try/catch, NOT TryParseExact (PowerShell 5.1 cannot bind its [ref] overload).
    try { return [datetime]::ParseExact($s.Trim(), "yyyy-MM-dd HH:mm:ss", [Globalization.CultureInfo]::InvariantCulture) }
    catch { return $null }
}

# ---------------------------------------------------------------- hold: set / clear (and exit)
if ($ClearHold) {
    if (Test-Path -LiteralPath $HoldFile) {
        Remove-Item -LiteralPath $HoldFile -Force
        Log "hold marker $HoldFile cleared by hand (-ClearHold)"
    }
    exit 0
}
if ($SetHoldMinutes -ne 0) {
    if ($SetHoldMinutes -lt 1 -or $SetHoldMinutes -gt $HoldMaxMinutes) {
        [Console]::Error.WriteLine("-SetHoldMinutes must be 1..$HoldMaxMinutes (a hold is never longer than $HoldMaxMinutes min; re-arm it for a longer window)")
        exit 2
    }
    $until = (Get-Date).AddMinutes($SetHoldMinutes).ToString("yyyy-MM-dd HH:mm:ss")
    $dir = Split-Path $HoldFile -Parent
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    [IO.File]::WriteAllText($HoldFile, "until $until`r`n$HoldReason`r`n")
    Log "hold marker $HoldFile set by hand: until $until ($SetHoldMinutes min)$(if ($HoldReason) { " - $HoldReason" })"
    Write-Output "watchdog held until $until ($HoldFile)"
    exit 0
}
if ($NoProcessGuard -and -not $DryRun) {
    [Console]::Error.WriteLine("-NoProcessGuard is a test hook and is refused without -DryRun")
    exit 2
}

# ---------------------------------------------------------------- hold: honour or retire a marker
if (Test-Path -LiteralPath $HoldFile) {
    $now = Get-Date
    $item = Get-Item -LiteralPath $HoldFile
    $written = $item.LastWriteTime
    $text = ""
    try { $text = [IO.File]::ReadAllText($HoldFile) } catch { }
    $first = (($text -split "`r?`n") | Select-Object -First 1)
    $reason = ((($text -split "`r?`n") | Select-Object -Skip 1) -join " ").Trim()
    $until = $null
    if ($first -match '^\s*until\s+(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)') { $until = ConvertFrom-Stamp $Matches[1] }
    if (-not $until) { $until = $written.AddMinutes($HoldDefaultMinutes) }
    $ageMin = ($now - $written).TotalMinutes
    $why = $null
    if ($written -gt $now.AddSeconds($ClockSkewToleranceSeconds)) { $why = "it is dated in the future (written $($written.ToString('yyyy-MM-dd HH:mm:ss')))" }
    elseif ($ageMin -gt $HoldMaxMinutes) { $why = "it is $([int]$ageMin) min old, over the $HoldMaxMinutes min maximum" }
    elseif ($now -ge $until) { $why = "it expired at $($until.ToString('yyyy-MM-dd HH:mm:ss'))" }
    if ($why) {
        $aside = "$HoldFile.expired"
        try { Move-Item -LiteralPath $HoldFile -Destination $aside -Force } catch { }
        Log "hold marker $HoldFile ignored: $why$(if ($reason) { " ($reason)" }) - moved to $aside; this tick runs normally"
    } else {
        if (Test-Path -LiteralPath $StateFile) { Remove-Item -LiteralPath $StateFile -Force -ErrorAction SilentlyContinue }
        Log "hold marker until $($until.ToString('yyyy-MM-dd HH:mm:ss'))$(if ($reason) { " ($reason)" }) - standing down (no health read, no launch, no restart)"
        return
    }
}

# ---------------------------------------------------------------- runtime
$runtime = "vllm"
try {
    foreach ($raw in ([IO.File]::ReadAllText($ServingEnv) -split "`r?`n")) {
        if ($raw.Trim() -match '^RUNTIME\s*=\s*(\S+)') { $runtime = $Matches[1].Trim().ToLower() }
    }
} catch { }
$isNinfer = ($runtime -eq "ninfer")
$StartupGraceSeconds = if ($isNinfer) { $StartupGraceSecondsNinfer } else { $StartupGraceSecondsVllm }

function Read-State {
    if (-not (Test-Path -LiteralPath $StateFile)) { return $null }
    try { return (Get-Content -LiteralPath $StateFile -Raw | ConvertFrom-Json) } catch { return $null }
}
function Save-State($st) {
    $st.last_at = Now-Stamp
    $dir = Split-Path $StateFile -Parent
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    [IO.File]::WriteAllText($StateFile, ($st | ConvertTo-Json))
}
function New-State {
    return [pscustomobject]@{ consecutive_503 = 0; first_503_at = ""; consecutive_no_answer = 0
                              restarts_since_healthy = 0; last_restart_at = ""; last_at = ""; last_result = "" }
}

function Get-Health {
    # One GET with a hard timeout, no proxy, no keep-alive. Returns @{ Code = <int>; Detail = <str> }
    # where Code 0 = no HTTP answer at all.
    $url = "http://127.0.0.1:$Port/health"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $req = [Net.HttpWebRequest]::Create($url)
        $req.Timeout = $HealthTimeoutSeconds * 1000
        $req.ReadWriteTimeout = $HealthTimeoutSeconds * 1000
        $req.Proxy = $null
        $req.KeepAlive = $false
        $resp = $req.GetResponse()
        $code = [int]$resp.StatusCode
        $resp.Close()
        return @{ Code = $code; Detail = "in $($sw.ElapsedMilliseconds) ms" }
    } catch {
        $e = $_.Exception
        while ($e -and -not ($e -is [Net.WebException])) { $e = $e.InnerException }
        if ($e -and $e.Response) {
            $code = [int]$e.Response.StatusCode
            try { $e.Response.Close() } catch { }
            return @{ Code = $code; Detail = "in $($sw.ElapsedMilliseconds) ms" }
        }
        $what = if ($e) { "$($e.Status)" } else { $_.Exception.Message }
        return @{ Code = 0; Detail = "$what after $($sw.ElapsedMilliseconds) ms" }
    }
}

function Get-SwapProcess {
    # A swap_primary.ps1 run (by hand, by a session, or started by this watchdog) owns the engine.
    # Matched on the -File argument itself of a PowerShell command line: either a quoted path
    # (spaces allowed inside the quotes) or one unquoted token, ending in swap_primary.ps1. A shell,
    # an editor, or another script that merely mentions the name (e.g. `-File other.ps1 -Note
    # swap_primary.ps1`) never counts.
    try {
        return @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='pwsh.exe'" -ErrorAction Stop |
            Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match '-File\s+("[^"]*|\S*)swap_primary\.ps1' })
    } catch { return @() }
}

# ---------------------------------------------------------------- NInfer: a swap owns the engine
if ($isNinfer) {
    $swaps = @(Get-SwapProcess)   # @(): a one-element return is unrolled, and a lone CimInstance has no .Count
    if ($swaps.Count -gt 0) {
        if (Test-Path -LiteralPath $StateFile) { Remove-Item -LiteralPath $StateFile -Force -ErrorAction SilentlyContinue }
        Log "swap_primary.ps1 is running (pid $(($swaps | ForEach-Object { $_.ProcessId }) -join ', ')) - it owns the engine; standing down this tick"
        return
    }
}

if (Test-Port $Port) {
    if (-not $isNinfer) { return }   # vLLM: an open port is the whole check, as before

    # ------------------------------------------------------------ NInfer: read /health
    $h = Get-Health
    $st = Read-State
    if ($h.Code -eq 200) {
        if ($st) {
            Remove-Item -LiteralPath $StateFile -Force -ErrorAction SilentlyContinue
            Log "port $Port /health 200 - healthy again; watchdog state cleared (was: last $($st.last_result) at $($st.last_at), 503 x$($st.consecutive_503), no answer x$($st.consecutive_no_answer), restarts $($st.restarts_since_healthy))"
        }
        return
    }
    if ($st) {
        $last = ConvertFrom-Stamp ([string]$st.last_at)
        $age = if ($last) { ((Get-Date) - $last).TotalSeconds } else { [double]::MaxValue }
        if ($age -gt $StateMaxAgeSeconds -or $age -lt -$ClockSkewToleranceSeconds) {
            Log "discarding watchdog state from $($st.last_at) (not within $StateMaxAgeSeconds s of this tick, so not consecutive)"
            $st = $null
        }
    }
    if (-not $st) { $st = New-State }

    if ($h.Code -eq 503) {
        $st.consecutive_no_answer = 0
        $st.last_result = "503"
        $next = [int]$st.consecutive_503 + 1
        if ($next -ge 2) {
            # A second consecutive 503 counts only -MinSecondsBetween503Ticks after the first (header).
            $first = ConvertFrom-Stamp ([string]$st.first_503_at)
            if (-not $first -or $first -gt (Get-Date).AddSeconds($ClockSkewToleranceSeconds)) {
                $next = 1   # no usable first_503_at: this tick is the first 503
            } else {
                $since = [long][math]::Floor(((Get-Date) - $first).TotalSeconds)
                if ($since -lt $MinSecondsBetween503Ticks) {
                    Save-State $st
                    Log "port $Port open but /health 503 again only $since s after the first 503 at $($st.first_503_at) (< $MinSecondsBetween503Ticks s) - too close to count as a second consecutive tick; restart if the next tick (>= $MinSecondsBetween503Ticks s after the first) sees 503 too"
                    return
                }
            }
        }
        $st.consecutive_503 = $next
        if ($next -eq 1) { $st.first_503_at = Now-Stamp }
        if ($st.consecutive_503 -lt 2) {
            Save-State $st
            Log "port $Port open but /health 503 $($h.Detail) (NInfer: engine failed or stopping) - 1st consecutive tick; restart if the next tick sees 503 too"
            return
        }
        if ([int]$st.restarts_since_healthy -ge $MaxRestarts) {
            Save-State $st
            Log "port $Port open but /health 503 on $($st.consecutive_503) consecutive ticks (first $($st.first_503_at)) - NOT restarting: $($st.restarts_since_healthy) restarts since the last healthy tick (max $MaxRestarts); needs a human (box1\logs_swap.log, ~/primary.log)"
            return
        }
        $n = [int]$st.restarts_since_healthy + 1
        Log "port $Port open but /health 503 on $($st.consecutive_503) consecutive ticks (first $($st.first_503_at)) - restarting through swap_primary.ps1 -EnvFile $SwapEnvFile (restart $n of max $MaxRestarts; log box1\logs_swap.log)$DryNote"
        if (-not $DryRun) {
            Start-Process powershell -WindowStyle Hidden -ArgumentList `
                "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$RepoRoot\box1\scripts\swap_primary.ps1`"", "-EnvFile", "`"$SwapEnvFile`""
        }
        $st.consecutive_503 = 0
        $st.restarts_since_healthy = $n
        $st.last_restart_at = Now-Stamp
        Save-State $st
        return
    }

    $st.consecutive_503 = 0
    if ($h.Code -eq 0) {
        $st.consecutive_no_answer = [int]$st.consecutive_no_answer + 1
        $st.last_result = "no answer"
        Save-State $st
        Log "port $Port open but /health did not answer within $HealthTimeoutSeconds s ($($h.Detail)) - $($st.consecutive_no_answer) consecutive tick(s); logged only, never restarted: a load in progress or a saturated HTTP pool looks the same (watchdog.ps1 header)"
    } else {
        $st.consecutive_no_answer = 0
        $st.last_result = "HTTP $($h.Code)"
        Save-State $st
        Log "port $Port open but /health answered HTTP $($h.Code) $($h.Detail) - logged only (only 503 restarts)"
    }
    return
}

# Port closed. Under NInfer the health counts no longer describe a running engine; the restart
# count stays until a healthy tick.
if ($isNinfer) {
    $st = Read-State
    if ($st -and ([int]$st.consecutive_503 -gt 0 -or [int]$st.consecutive_no_answer -gt 0)) {
        $st.consecutive_503 = 0; $st.consecutive_no_answer = 0; $st.last_result = "port closed"
        Save-State $st
    }
}

$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

$alreadyLoading = $false
if (-not $NoProcessGuard) {
    try {
        & wsl.exe -d Ubuntu -- pgrep -f "vllm serve" *> $null
        if ($LASTEXITCODE -eq 0) { $alreadyLoading = $true }
    } catch { }
}

if ($alreadyLoading) {
    Add-Content -Path $LogFile -Value "$stamp port $Port closed but a vllm process exists (still loading - CUDA graph capture takes ~130 s) - waiting"
    return
}

$ninferAlive = $false
if (-not $NoProcessGuard) {
    try {
        & wsl.exe -d Ubuntu -- pgrep -x ninfer-serve *> $null
        if ($LASTEXITCODE -eq 0) { $ninferAlive = $true }
    } catch { }
}

if ($ninferAlive) {
    Add-Content -Path $LogFile -Value "$stamp port $Port closed but a ninfer-serve process exists (starting before its bind, or stopping) - waiting"
    return
}

# Guard 2: a launch logged within the grace window means run_primary.ps1 is
# partway through starting the engine (PORT CLEAR wait, WSL VM boot, file copy)
# and the process table simply has not caught up yet. run_primary.ps1's PORT CLEAR
# wait line ("PORT CLEAR wait before launching '<distro>' serve loop") matches this
# regex on purpose.
$recentLaunch = $null
if (Test-Path $PrimaryLog) {
    try {
        $now = Get-Date
        $cutoff  = $now.AddSeconds(-$StartupGraceSeconds)
        $horizon = $now.AddSeconds($ClockSkewToleranceSeconds)
        foreach ($line in [System.IO.File]::ReadLines($PrimaryLog)) {
            if ($line -notmatch "launching '.*' serve loop") { continue }
            if ($line.Length -lt 19) { continue }
            try {
                $when = [datetime]::ParseExact($line.Substring(0, 19), "yyyy-MM-dd HH:mm:ss",
                    [Globalization.CultureInfo]::InvariantCulture)
            } catch { continue }
            # Inside the window AND not in the future: a future stamp means the
            # clock moved, not that a launch is loading (see the header note).
            if ($when -gt $cutoff -and $when -le $horizon) { $recentLaunch = $when }
        }
    } catch { }
}

if ($recentLaunch) {
    $age = [int]((Get-Date) - $recentLaunch).TotalSeconds
    # Can only be negative by up to $ClockSkewToleranceSeconds now (the horizon
    # check above discards anything further ahead); keep the log line readable.
    if ($age -lt 0) { $age = 0 }
    Add-Content -Path $LogFile -Value "$stamp port $Port closed and no vllm process yet, but run_primary.ps1 launched ${age}s ago (grace ${StartupGraceSeconds}s) - waiting"
    return
}

Add-Content -Path $LogFile -Value "$stamp port $Port closed and no vllm process - starting run_primary.ps1$DryNote"
if (-not $DryRun) {
    Start-Process powershell -WindowStyle Hidden -ArgumentList `
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$RepoRoot\box1\scripts\run_primary.ps1"
}
