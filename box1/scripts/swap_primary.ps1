# Swap the model `primary` serves - or roll it back - in one script. No admin needed; runs
# as the user, like run_primary.ps1.
#
#   swap:      powershell -File box1\scripts\swap_primary.ps1 -EnvFile box1\serving.qwen38.env
#   rollback:  powershell -File box1\scripts\swap_primary.ps1 -EnvFile box1\serving.qwen3.6.env
#   plan only: add -DryRun (steps a and b, then the plan; nothing is stopped or copied)
#
# EXIT: 0 swapped and verified; 2 a precondition failed - nothing was changed; 3 the new
# engine failed: it came up but verification failed, or its load failed in ~/primary.log (the
# summary prints the check, or up to 40 matching log lines); 4 the engine is NOT up and no
# failure line explains it - the old one would not stop and release its VRAM within 90 s, or
# the new one did not answer /health within -TimeoutSeconds. After 3 or 4, box1\serving.env
# IS the new file and box1\serving.env.before-swap holds the previous one; rolling back is
# this script again with -EnvFile box1\serving.qwen3.6.env. Code 4 exists because
# "not up and no reason seen" is neither of the earlier outcomes.
param(
    [Parameter(Mandatory = $true)][string]$EnvFile,
    [switch]$DryRun,
    [int]$TimeoutSeconds = 900,
    [switch]$VerifyArtifactHash
)
$ErrorActionPreference = "Stop"
$RepoRoot     = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$Box1         = Join-Path $RepoRoot "box1"
$ServingEnv   = Join-Path $Box1 "serving.env"
$BeforeSwap   = Join-Path $Box1 "serving.env.before-swap"
$SwapLog      = Join-Path $Box1 "logs_swap.log"
$ServeScript  = Join-Path $Box1 "scripts\serve_primary.sh"
$Distro       = "Ubuntu"
$Base         = "http://127.0.0.1:8000"
$ContextFloor = 131072
$PrimaryTask  = "FeiwaAI-Primary"
$WatchdogTask = "FeiwaAI-Box1-Watchdog"
$StopBudgetSeconds = 90
$KillAfterSeconds  = 30
$VramReleasedMiB   = 4096
$SocketWaitSeconds = 120
$SocketPollSeconds = 2
$LoadFailure = 'Traceback|RuntimeError|ValueError|torch\.OutOfMemoryError|CUDA out of memory|EngineCore failed|Engine core initialization failed|is needed to be able to serve'
# NInfer's service log lines are `YYYY-MM-DD HH:MM:SS.mmm  LEVEL message` (src/product/logging/
# logging.cpp): during a start every ERROR/FATAL line is a failed load, plus the shapes printed
# before logging exists (argument errors, an uncaught C++ exception).
$LoadFailureNinfer = '  (ERROR|FATAL) |^ninfer-serve: |startup failed|warmup failed|cannot bind|server listen failed|terminate called|cudaError|CUDA error|out of memory'

function Stamp { Get-Date -Format "yyyy-MM-dd HH:mm:ss" }
function Say([string]$msg) {
    $line = "$(Stamp) $msg"
    Write-Host $line
    Add-Content -Path $SwapLog -Value $line
}

function Read-EnvFile([string]$path) {
    # Same tolerant rules as serve_primary.sh: BOM (ReadAllText strips it), CRLF, blank
    # lines, # comments; the key is everything before the first '='.
    $cfg = [ordered]@{}
    foreach ($raw in ([IO.File]::ReadAllText($path) -split "`r?`n")) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
        $k, $v = $line -split "=", 2
        $cfg[$k.Trim()] = $v.Trim()
    }
    return $cfg
}

function Invoke-Native([scriptblock]$block) {
    # Windows PowerShell 5.1 turns a native command's redirected stderr into ErrorRecords,
    # which $ErrorActionPreference = Stop would throw on; the exit code is what matters here.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $block 2>&1 | ForEach-Object { "$_" }
        return [pscustomobject]@{ rc = $LASTEXITCODE; out = (($out -join "`n").Trim()) }
    } finally { $ErrorActionPreference = $prev }
}

function Invoke-Wsl([string]$script) {
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($script -replace "`r`n", "`n")))
    return Invoke-Native { & wsl.exe -d $Distro -e bash -c "echo $b64 | base64 -d | bash 2>&1" }
}

function Test-Port([int]$port) {
    try { (New-Object Net.Sockets.TcpClient("127.0.0.1", $port)).Close(); $true } catch { $false }
}

function Get-Models {
    try { return Invoke-RestMethod -Uri "$Base/v1/models" -TimeoutSec 15 -UseBasicParsing } catch { return $null }
}

function Get-HealthCode {
    try { return (Invoke-WebRequest -Uri "$Base/health" -TimeoutSec 5 -UseBasicParsing).StatusCode } catch { return 0 }
}

function Get-Vram {
    $r = Invoke-Native { & nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader,nounits }
    if ($r.rc -ne 0) { return "nvidia-smi failed (rc $($r.rc)): $($r.out)" }
    $u, $f, $t = ($r.out -split ",") | ForEach-Object { $_.Trim() }
    return "used $u MiB, free $f MiB of $t"
}

function Get-VramUsedMiB {
    $r = Invoke-Native { & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits }
    $v = 0
    if ($r.rc -eq 0 -and [int]::TryParse(($r.out -split "`n")[0].Trim(), [ref]$v)) { return $v }
    return -1
}

function Get-CompileCache {
    $r = Invoke-Wsl @'
c=~/.cache/vllm/torch_compile_cache
if [ -d "$c" ]; then
  echo "$(du -sm "$c" | cut -f1) MiB; subdirs: $(ls -1 "$c" | tr '\n' ' ')"
else
  echo "absent (a cold start: torch.compile runs from nothing)"
fi
'@
    return $r.out -replace "`n", " "
}

function Format-Models($m) {
    if ($null -eq $m) { return "not answering" }
    return (($m.data | ForEach-Object { "id=$($_.id) max_model_len=$($_.max_model_len) root=$($_.root)" }) -join "; ")
}

function Get-EngineCounts {
    # "<vllm serve count> <engine core count> <ninfer-serve count>" inside the distro - both
    # runtimes, whatever the target: a swap stops one and starts the other.
    $r = Invoke-Wsl "echo `"`$(pgrep -fc '[v]llm serve' || true) `$(pgrep -fc '[V]LLM::EngineCore' || true) `$(pgrep -xc ninfer-serve || true)`""
    $parts = ($r.out -split "\s+") | Where-Object { $_ -match '^\d+$' }
    if ($parts.Count -ge 3) { return @([int]$parts[0], [int]$parts[1], [int]$parts[2]) }
    return @(-1, -1, -1)
}

$failures = New-Object System.Collections.Generic.List[string]
$warnings = New-Object System.Collections.Generic.List[string]
function Fail([string]$m) { $failures.Add($m); Say "  PRECONDITION FAIL: $m" }
function Pass([string]$m) { Say "  ok: $m" }

Say "=== swap_primary.ps1 -EnvFile $EnvFile$(if ($DryRun) { ' -DryRun' }) -TimeoutSeconds $TimeoutSeconds (pid $PID, user $env:USERNAME)"

# ---------------------------------------------------------------- a. preconditions
Say "--- a. preconditions"
$EnvPath = $null
try { $EnvPath = (Resolve-Path -LiteralPath $EnvFile).Path } catch { }
if (-not $EnvPath -or -not (Test-Path -LiteralPath $EnvPath -PathType Leaf)) {
    Fail "env file $EnvFile not found"
    Say "=== PRECONDITIONS FAILED - nothing changed (exit 2)"
    exit 2
}
Pass "env file $EnvPath"
$cfg = Read-EnvFile $EnvPath
$sameFile = ([IO.Path]::GetFullPath($EnvPath) -ieq [IO.Path]::GetFullPath($ServingEnv))
$runtime = if ($cfg["RUNTIME"]) { $cfg["RUNTIME"] } else { "vllm" }
if ($runtime -notin @("vllm", "ninfer")) { Fail "RUNTIME is '$runtime' - vllm (the default) or ninfer" }
else { Pass "RUNTIME=$runtime$(if (-not $cfg['RUNTIME']) { ' (key unset: the default)' })" }
$isNinfer = ($runtime -eq "ninfer")

$required = @("MODEL_ARTIFACT", "WSL_MODEL_DIR", "STAGING_DIR", "MAX_MODEL_LEN", "KV_CACHE_DTYPE")
if ($isNinfer) { $required += @("NINFER_BIN", "NINFER_MODEL", "NINFER_COMMIT") } else { $required += @("KV_CACHE_MEMORY_BYTES") }
foreach ($k in $required) {
    if (-not $cfg.Contains($k) -or -not $cfg[$k]) { Fail "$k missing or empty in $EnvPath" }
}
$artifact = $cfg["MODEL_ARTIFACT"]; $wslDir = $cfg["WSL_MODEL_DIR"]; $staging = $cfg["STAGING_DIR"]
if ($cfg["KV_CACHE_DTYPE"] -and $cfg["KV_CACHE_DTYPE"] -ne "fp8") {
    Fail "KV_CACHE_DTYPE is '$($cfg["KV_CACHE_DTYPE"])' - FP8 KV is mandatory on this box"
} elseif ($cfg["KV_CACHE_DTYPE"]) { Pass "KV_CACHE_DTYPE=fp8" }
$maxLen = 0
if ($cfg["MAX_MODEL_LEN"]) {
    if (-not [int]::TryParse($cfg["MAX_MODEL_LEN"], [ref]$maxLen)) {
        Fail "MAX_MODEL_LEN '$($cfg["MAX_MODEL_LEN"])' is not an integer"
    } elseif ($maxLen -lt $ContextFloor) {
        Fail "MAX_MODEL_LEN $maxLen is below the contract floor $ContextFloor (128K) - refused"
    } else { Pass "MAX_MODEL_LEN $maxLen >= floor $ContextFloor" }
}
$kvBytes = [long]0
if ($cfg["KV_CACHE_MEMORY_BYTES"]) {
    if (-not [long]::TryParse($cfg["KV_CACHE_MEMORY_BYTES"], [ref]$kvBytes) -or $kvBytes -le 0) {
        Fail "KV_CACHE_MEMORY_BYTES '$($cfg["KV_CACHE_MEMORY_BYTES"])' is not a positive integer"
    } else { Pass "KV_CACHE_MEMORY_BYTES $kvBytes ($([math]::Round($kvBytes / 1GB, 2)) GiB)" }
}
if ($cfg["SERVED_NAME"] -ne "primary") { Fail "SERVED_NAME is '$($cfg["SERVED_NAME"])' - the contract name is exactly 'primary'" }
if ($cfg["PORT"] -ne "8000") { Fail "PORT is '$($cfg["PORT"])' - the contract port is 8000" }
if ($cfg["SERVED_NAME"] -eq "primary" -and $cfg["PORT"] -eq "8000") { Pass "SERVED_NAME=primary PORT=8000" }
$forbidden = '--calculate-kv-scales|turboquant|speculative|num[-_]spec'
$hits = @($cfg.Keys | Where-Object { $cfg[$_] -match $forbidden } | ForEach-Object { "$_=$($cfg[$_])" })
if ($hits.Count) { Fail "forbidden flag in $($hits -join '; ') (--calculate-kv-scales #37554, turboquant_* #41560, MTP #47194)" }
else { Pass "no --calculate-kv-scales / turboquant / speculative value" }
if ($isNinfer) {
    # The contract keys have their own lines; a second copy in the raw flags would silently win or
    # conflict (ninfer-serve takes the LAST occurrence of a repeated flag).
    $extra = [string]$cfg["NINFER_EXTRA_FLAGS"]
    $contractHits = @([regex]::Matches($extra, '(^|\s)(--host|--port|--model-id|--max-context|--kv-capacity|--kv-dtype|--max-concurrency|--chat-template|--spec|--draft-tokens)(\s|=|$)') | ForEach-Object { $_.Groups[2].Value })
    if ($contractHits.Count) { Fail "NINFER_EXTRA_FLAGS carries $($contractHits -join ', ') - those come from their own keys (SERVED_NAME, PORT, MAX_MODEL_LEN, NINFER_KV_CAPACITY, KV_CACHE_DTYPE, MAX_NUM_SEQS, CHAT_TEMPLATE, NINFER_SPEC, NINFER_DRAFT_TOKENS)" }
    else { Pass "NINFER_EXTRA_FLAGS carries no contract flag$(if ($extra) { " ($extra)" })" }
    if ($extra -match '--no-cuda-graph') {
        $warnings.Add("NINFER_EXTRA_FLAGS carries --no-cuda-graph: NInfer's CUDA graphs off - the serving default is graphs ON")
        Say "  WARN: $($warnings[-1])"
    }
}
if ($cfg["QUANT_FLAGS"] -match '--enforce-eager') {
    $warnings.Add("QUANT_FLAGS carries --enforce-eager: CUDA graphs off, ~10 tok/s - the serving default is graphs ON")
    Say "  WARN: $($warnings[-1])"
}
# CHAT_TEMPLATE: serve_primary.sh passes it as --chat-template and refuses to start when the file
# is missing; run_primary.ps1 installs every box1\*.jinja into ~ at launch, so the file the key
# names (normally ~/<name>.jinja) comes from box1\<name>.jinja, which must exist.
$tplName = $null; $tplRepo = $null; $tplSha = $null; $tplWsl = $null
if ($cfg["CHAT_TEMPLATE"]) {
    $tplName = Split-Path ($cfg["CHAT_TEMPLATE"] -replace '/', '\') -Leaf
    $tplRepo = Join-Path $Box1 $tplName
    if (-not (Test-Path -LiteralPath $tplRepo -PathType Leaf)) {
        Fail "CHAT_TEMPLATE=$($cfg["CHAT_TEMPLATE"]) but $tplRepo does not exist - run_primary.ps1 installs box1\*.jinja into ~ at launch, so the template has to be in box1\"
        $tplRepo = $null
    } else {
        $tplSha = (Get-FileHash -LiteralPath $tplRepo -Algorithm SHA256).Hash.ToLower()
        $tplWsl = "/mnt/" + $tplRepo.Substring(0, 1).ToLower() + ($tplRepo.Substring(2) -replace "\\", "/")
        Pass "CHAT_TEMPLATE=$($cfg["CHAT_TEMPLATE"]) <- $tplRepo sha256 $tplSha"
    }
} else { Pass "CHAT_TEMPLATE unset - the model's own chat template" }
$tplLine = if ($tplSha) { "$($cfg["CHAT_TEMPLATE"]) <- box1\$tplName sha256 $tplSha" } else { "vendor (CHAT_TEMPLATE unset: the model dir's own chat_template)" }

if ($wslDir -and $isNinfer -and $cfg["NINFER_MODEL"] -and $cfg["NINFER_BIN"]) {
    # The artifact is ONE v3 .ninfer file; its sha256 is recorded (not re-derivable - the v2->v3
    # upgrade writes a fresh uuid4 into the header) in MANIFEST-local.txt beside it, as a
    # `<sha256>  <file name>` line (box1/ninfer/UPGRADE-TOOL.md).
    $nSrc = if ($cfg["NINFER_SRC"]) { $cfg["NINFER_SRC"] } else { "~/ninfer" }
    $rehash = if ($VerifyArtifactHash) { "1" } else { "0" }
    $probe = @"
m=`$(realpath -m -- "$($cfg["NINFER_MODEL"] -replace '^~', '$HOME')")
b=`$(realpath -m -- "$($cfg["NINFER_BIN"] -replace '^~', '$HOME')")
s=`$(realpath -m -- "$($nSrc -replace '^~', '$HOME')")
echo "MODEL `$m"
case "`$m" in /mnt/*) echo ON_WINDOWS_MOUNT ;; esac
if [ -f "`$m" ]; then echo "MODEL_SIZE `$(stat -c %s -- "`$m")"; else echo MODEL_MISSING; fi
man="`$(dirname "`$m")/MANIFEST-local.txt"; n=`$(basename "`$m")
if [ -f "`$man" ]; then
  rec=`$(grep -v '^#' "`$man" | grep -E "(^|[[:space:]*/])`$(printf '%s' "`$n" | sed 's/[.]/[.]/g')([[:space:]]|`$)" | grep -oE '\b[0-9a-f]{64}\b' | head -n 1)
  echo "MANIFEST_SHA `${rec:-none}"
else echo "MANIFEST_MISSING `$man"; fi
if [ "$rehash" = 1 ] && [ -f "`$m" ]; then echo "ACTUAL_SHA `$(sha256sum < "`$m" | cut -c1-64)"; fi
if [ -x "`$b" ]; then
  echo "BIN_SHA `$(sha256sum < "`$b" | cut -c1-64)"
  nf=`$(ldd "`$b" 2>&1 | grep -c 'not found'); echo "BIN_UNRESOLVED `$nf"
else echo "BIN_MISSING `$b"; fi
echo "SRC_HEAD `$(git -C "`$s" rev-parse HEAD 2>/dev/null || echo none)"
"@
    $r = Invoke-Wsl $probe
    if ($r.rc -ne 0) { Fail "WSL probe failed (rc $($r.rc)): $($r.out)" }
    else {
        $o = $r.out
        $mPath = (($o -split "`n" | Where-Object { $_ -like "MODEL *" }) -replace '^MODEL ', '')
        if ($o -match 'ON_WINDOWS_MOUNT') { Fail "NINFER_MODEL $mPath is on a Windows mount - weights live on ext4" }
        if ($o -match 'MODEL_MISSING') { Fail "NINFER_MODEL $($cfg["NINFER_MODEL"]) ($mPath) does not exist - stage the artifact and run the v2->v3 upgrade (box1/ninfer/UPGRADE-TOOL.md)" }
        elseif ($o -match 'MODEL_SIZE (\d+)') { Pass "NINFER_MODEL $mPath, $([long]$Matches[1]) bytes" }
        if ($o -match 'MANIFEST_MISSING (\S+)') { Fail "$($Matches[1]) not found - the v3 file's sha256 must be recorded beside it" }
        elseif ($o -match 'MANIFEST_SHA ([0-9a-f]{64})') {
            $recSha = $Matches[1]
            Pass "MANIFEST-local.txt records sha256 $recSha for $(Split-Path ($mPath -replace '/', '\') -Leaf)"
            if ($o -match 'ACTUAL_SHA ([0-9a-f]{64})') {
                if ($Matches[1] -eq $recSha) { Pass "-VerifyArtifactHash: the file hashes to the recorded sha256" }
                else { Fail "-VerifyArtifactHash: the file hashes to $($Matches[1]), MANIFEST-local.txt records $recSha" }
            }
        } elseif ($o -match 'MANIFEST_SHA none') { Fail "MANIFEST-local.txt beside $mPath has no `<sha256>  <name>` line for the file" }
        if ($o -match 'BIN_MISSING (\S+)') { Fail "NINFER_BIN $($Matches[1]) is missing or not executable - build it (box1/README.md, NInfer section)" }
        else {
            $binSha = $null; if ($o -match 'BIN_SHA ([0-9a-f]{64})') { $binSha = $Matches[1] }
            if ($cfg["NINFER_BIN_SHA256"] -and $binSha -ne $cfg["NINFER_BIN_SHA256"]) { Fail "NINFER_BIN sha256 is $binSha, the env file records $($cfg["NINFER_BIN_SHA256"]) - rebuilt without re-recording?" }
            else { Pass "NINFER_BIN $($cfg["NINFER_BIN"]) sha256 $binSha$(if ($cfg['NINFER_BIN_SHA256']) { ' = NINFER_BIN_SHA256' } else { ' (no NINFER_BIN_SHA256 to compare)' })" }
            if ($o -match 'BIN_UNRESOLVED (\d+)' -and [int]$Matches[1] -gt 0) { Fail "NINFER_BIN has $($Matches[1]) unresolved shared librar(ies) (ldd 'not found')" }
            else { Pass "NINFER_BIN: every shared library resolves (ldd)" }
        }
        if ($o -match 'SRC_HEAD (\S+)') {
            if ($Matches[1] -ne $cfg["NINFER_COMMIT"]) { Fail "$nSrc is at $($Matches[1]), NINFER_COMMIT is $($cfg["NINFER_COMMIT"])" }
            else { Pass "$nSrc at NINFER_COMMIT $($cfg["NINFER_COMMIT"])" }
        }
    }
} elseif ($wslDir -and -not $isNinfer) {
    $venv = if ($cfg["VLLM_VENV"]) { $cfg["VLLM_VENV"] } else { "~/vllm-env" }
    $probe = @"
d=`$(realpath -m -- "$($wslDir -replace '^~', '$HOME')")
v=`$(realpath -m -- "$($venv -replace '^~', '$HOME')")
echo "DIR `$d"
case "`$d" in /mnt/*) echo ON_WINDOWS_MOUNT ;; esac
[ -f "`$d/config.json" ] && echo CONFIG_OK
n=`$(ls "`$d"/*.safetensors 2>/dev/null | wc -l); echo "SAFETENSORS `$n"
[ -f "`$v/bin/activate" ] && [ -x "`$v/bin/vllm" ] && echo "VENV_OK `$v" || echo "VENV_MISSING `$v"
"@
    $r = Invoke-Wsl $probe
    if ($r.rc -ne 0) { Fail "WSL probe failed (rc $($r.rc)): $($r.out)" }
    else {
        $dirLine = ($r.out -split "`n" | Where-Object { $_ -like "DIR *" }) -replace '^DIR ', ''
        $n = 0; if ($r.out -match 'SAFETENSORS (\d+)') { $n = [int]$Matches[1] }
        if ($r.out -match 'ON_WINDOWS_MOUNT') { Fail "WSL_MODEL_DIR $dirLine is on a Windows mount - weights live on ext4" }
        if ($r.out -notmatch 'CONFIG_OK' -or $n -lt 1) {
            Fail "WSL_MODEL_DIR $wslDir ($dirLine) lacks config.json and/or *.safetensors (found $n) - stage it with stage_weights_wsl.sh"
        } else { Pass "WSL copy ${dirLine}: config.json + $n safetensors" }
        if ($r.out -match 'VENV_OK (\S+)') { Pass "venv $($Matches[1]) (bin/activate, bin/vllm)" }
        else { Fail "venv $venv has no bin/activate + bin/vllm inside WSL ($($r.out -replace "`n", ' | '))" }
    }
}
if ($staging) {
    $sums = Join-Path $staging "sha256sums.txt"
    if (Test-Path -LiteralPath $sums -PathType Leaf) { Pass "$sums present" }
    else { Fail "$sums not found - run box1\scripts\verify_staged_weights.py --env-file $EnvPath (and stage_weights_wsl.sh) first" }
}
# serve_primary.sh's own dry run against THIS file: the exact argv step e will start.
$argv = $null
if ($failures.Count -eq 0) {
    $drive = $RepoRoot.Substring(0, 1).ToLower()
    $serveWsl = "/mnt/$drive" + ($ServeScript.Substring(2) -replace "\\", "/")
    $envDrive = $EnvPath.Substring(0, 1).ToLower()
    $envWsl = "/mnt/$envDrive" + ($EnvPath.Substring(2) -replace "\\", "/")
    # The template goes beside the temp serving.env: the dry run happens before run_primary.ps1
    # has installed it into ~, and SERVE_DRY_RUN accepts the file of the same name there.
    $tplCopy = if ($tplWsl) { " && cp '$tplWsl' `"`$t/`"" } else { "" }
    $dry = @"
t=`$(mktemp -d /tmp/swapdry.XXXXXX); mkdir -p "`$t/s"
cp '$serveWsl' "`$t/s/serve_primary.sh" && cp '$envWsl' "`$t/serving.env"$tplCopy
SERVE_DRY_RUN=1 bash "`$t/s/serve_primary.sh"; rc=`$?
rm -rf "`$t"; exit `$rc
"@
    $r = Invoke-Wsl $dry
    $argvLine = ($r.out -split "`n" | Where-Object { $_ -like "SERVE_DRY_RUN argv:*" })
    if ($r.rc -ne 0 -or -not $argvLine) { Fail "serve_primary.sh SERVE_DRY_RUN on $EnvPath failed (rc $($r.rc)): $($r.out)" }
    else {
        $argv = ($argvLine -replace '^SERVE_DRY_RUN argv: ', ''); Pass "SERVE_DRY_RUN: $argv"
        foreach ($l in ($r.out -split "`n" | Where-Object { $_ -like "SERVE_DRY_RUN chat template*" })) { Pass $l }
    }
}

if ($failures.Count -gt 0) {
    Say "=== PRECONDITIONS FAILED ($($failures.Count)) - nothing changed (exit 2)"
    exit 2
}

# ---------------------------------------------------------------- b. before-state
Say "--- b. before-state"
$before = Get-Models
$current = Read-EnvFile $ServingEnv
Say "  /v1/models: $(Format-Models $before)"
Say "  VRAM: $(Get-Vram)"
Say "  box1\serving.env now: RUNTIME=$(if ($current['RUNTIME']) { $current['RUNTIME'] } else { 'vllm' }) MODEL_ARTIFACT=$($current["MODEL_ARTIFACT"]) MAX_MODEL_LEN=$($current["MAX_MODEL_LEN"]) WSL_MODEL_DIR=$($current["WSL_MODEL_DIR"])"
Say "  target $(Split-Path $EnvPath -Leaf): RUNTIME=$runtime MODEL_ARTIFACT=$artifact MAX_MODEL_LEN=$maxLen WSL_MODEL_DIR=$wslDir$(if ($isNinfer) { " NINFER_MODEL=$($cfg['NINFER_MODEL'])" })$(if ($sameFile) { ' (IS box1\serving.env: a restart in place)' })"
Say "  target chat template: $tplLine"
$wdNext = $null
try { $wdNext = (Get-ScheduledTaskInfo -TaskName $WatchdogTask -ErrorAction Stop).NextRunTime } catch { }
Say "  watchdog next tick: $(if ($wdNext) { $wdNext.ToString('yyyy-MM-dd HH:mm:ss') } else { 'unknown' })"
$cacheBefore = Get-CompileCache
Say "  torch compile cache: $cacheBefore"

if ($DryRun) {
    Say "--- PLAN (-DryRun: nothing below is executed)"
    Say "  wait: if the watchdog's next tick is under 90 s away, wait until 20 s past it"
    if ($sameFile) { Say "  c. copy serving.env -> serving.env.before-swap; the env file IS serving.env, so no install copy" }
    else { Say "  c. copy serving.env -> serving.env.before-swap, then $EnvPath -> serving.env" }
    Say "  d. SIGTERM vllm serve + VLLM::EngineCore + ninfer-serve + serve_primary.sh in $Distro (both runtimes, whatever the target); wait <= $StopBudgetSeconds s for no process, :8000 closed and VRAM used < $VramReleasedMiB MiB (SIGKILL after $KillAfterSeconds s); then schtasks /End $PrimaryTask (cosmetic)"
    Say "  e. record the compile cache + ~/primary.log offset; schtasks /Run $PrimaryTask (skipped if the watchdog already launched); poll $Base/health every 5 s <= $TimeoutSeconds s, stopping at the first load-failure line in ~/primary.log"
    Say "     the engine will start as: $argv"
    if ($isNinfer) { Say "  f. verify max_model_len == $maxLen and ninfer-serve's argv[1] == $($cfg['NINFER_MODEL']) (NInfer's /v1/models has no root); engine ready / capacity / context cache / warmup / listening lines from ~/primary.log; VRAM; one 16-token chat; reasoning_effort high and low chats both HTTP 200$(if ($tplSha) { "; ~/$tplName == box1\$tplName (CR-stripped) and --chat-template in ninfer-serve's argv" })" }
    else { Say "  f. verify max_model_len == $maxLen and root == $wslDir; KV cache / load / graph lines from ~/primary.log; VRAM; one 16-token chat; reasoning_effort high and low chats both HTTP 200$(if ($tplSha) { "; ~/$tplName == box1\$tplName (CR-stripped) and --chat-template in the engine's argv" })" }
    Say "  template: $tplLine"
    Say "  g. summary; exit 0 / 3 (load failure or verification failed) / 4 (engine not up, no reason seen)"
    Say "=== DRY RUN: every precondition passed; nothing was changed (exit 0)"
    exit 0
}

# ---------------------------------------------------------------- watchdog spacing
if ($wdNext) {
    $until = ($wdNext - (Get-Date)).TotalSeconds
    if ($until -ge 0 -and $until -lt 90) {
        $wait = [int][math]::Ceiling($until + 20)
        Say "  watchdog ticks in $([int]$until) s - waiting $wait s so the stop/start sits between two ticks"
        Start-Sleep -Seconds $wait
    }
}

# ---------------------------------------------------------------- c. install the env file
Say "--- c. install $EnvPath as box1\serving.env"
Copy-Item -LiteralPath $ServingEnv -Destination $BeforeSwap -Force
Say "  saved box1\serving.env -> $BeforeSwap"
if (-not $sameFile) {
    Copy-Item -LiteralPath $EnvPath -Destination $ServingEnv -Force
}
$installed = Read-EnvFile $ServingEnv
if ($installed["MODEL_ARTIFACT"] -ne $artifact -or $installed["MAX_MODEL_LEN"] -ne $cfg["MAX_MODEL_LEN"]) {
    Say "  FAIL: box1\serving.env does not read back as the env file - restoring it; nothing stopped (exit 2)"
    Copy-Item -LiteralPath $BeforeSwap -Destination $ServingEnv -Force
    exit 2
}
Say "  box1\serving.env now names $artifact at $maxLen"

# ---------------------------------------------------------------- d. stop the old engine
Say "--- d. stop the old engine (inside WSL; schtasks /End afterwards is cosmetic)"
$killAt = Get-Date
$k = Invoke-Wsl "pkill -TERM -f '[v]llm serve'; pkill -TERM -f '[V]LLM::EngineCore'; pkill -TERM -x ninfer-serve; pkill -TERM -f '[s]erve_primary.sh'; true"
Say "  KILLS SENT at $($killAt.ToString('HH:mm:ss')): SIGTERM to vllm serve, VLLM::EngineCore, ninfer-serve, serve_primary.sh $($k.out)"
$goneAt = $null; $vramAt = $null; $killed = $false; $used = -1
while (((Get-Date) - $killAt).TotalSeconds -lt $StopBudgetSeconds) {
    Start-Sleep -Seconds 2
    $c = Get-EngineCounts
    $open = Test-Port 8000
    if (-not $goneAt -and $c[0] -eq 0 -and $c[1] -eq 0 -and $c[2] -eq 0 -and -not $open) {
        $goneAt = Get-Date
        Say "  PROCESSES GONE at $($goneAt.ToString('HH:mm:ss')): no vllm serve, no VLLM::EngineCore, no ninfer-serve, :8000 closed"
    }
    if ($goneAt -and -not $vramAt) {
        $used = Get-VramUsedMiB
        if ($used -ge 0 -and $used -lt $VramReleasedMiB) {
            $vramAt = Get-Date
            Say "  VRAM RELEASED at $($vramAt.ToString('HH:mm:ss')): $(Get-Vram)"
        }
    }
    if ($goneAt -and $vramAt) { break }
    if (-not $killed -and ((Get-Date) - $killAt).TotalSeconds -ge $KillAfterSeconds) {
        $k = Invoke-Wsl "pkill -KILL -f '[v]llm serve'; pkill -KILL -f '[V]LLM::EngineCore'; pkill -KILL -x ninfer-serve; pkill -KILL -f '[s]erve_primary.sh'; true"
        $killed = $true
        Say "  not released after $KillAfterSeconds s (vllm serve $($c[0]), engine core $($c[1]), ninfer-serve $($c[2]), :8000 open $open, VRAM used $(Get-VramUsedMiB) MiB) - SIGKILL sent"
    }
}
if (-not ($goneAt -and $vramAt)) {
    $c = Get-EngineCounts
    Say "  FAIL: not stopped and released after $StopBudgetSeconds s (vllm serve $($c[0]), engine core $($c[1]), ninfer-serve $($c[2]), :8000 open $(Test-Port 8000), VRAM $(Get-Vram))"
    Say "=== ENGINE NOT STOPPED - box1\serving.env is the NEW file; $BeforeSwap holds the old one (exit 4)"
    exit 4
}
$e = Invoke-Native { & schtasks.exe /End /TN $PrimaryTask }
Say "  schtasks /End $PrimaryTask (cosmetic, clean task state) -> rc $($e.rc): $($e.out)"
$stopSecs = [math]::Round(($vramAt - $killAt).TotalSeconds, 1)
$darkAt = $goneAt
Say "  stopped in $stopSecs s$(if ($killed) { ' (needed SIGKILL)' } else { ' (clean SIGTERM)' })"

# ---------------------------------------------------------------- e. start the new engine
Say "--- e. start"
$cacheAtRun = Get-CompileCache
Say "  torch compile cache before launch: $cacheAtRun"
$offOut = Invoke-Wsl 'stat -c %s ~/primary.log 2>/dev/null || echo 0'
$logOffset = [long]0; [void][long]::TryParse(($offOut.out -split "`n")[-1].Trim(), [ref]$logOffset)
Say "  ~/primary.log offset at launch: $logOffset bytes"
# PORT CLEAR (header, step e): no socket of the old engine left on :8000 before /Run.
$sockProbe = @'
ss -Htan '( sport = :8000 )' 2>/dev/null > /tmp/swap_primary_ss.$$ || echo SS_FAILED
n=$(grep -vc '^LISTEN' /tmp/swap_primary_ss.$$)
l=$(grep -c '^LISTEN' /tmp/swap_primary_ss.$$)
st=$(grep -v '^LISTEN' /tmp/swap_primary_ss.$$ | awk '{print $1}' | sort | uniq -c | awk '{printf "%s=%s ", $2, $1}')
e=$(( $(pgrep -fc '[v]llm serve' || true) + $(pgrep -xc ninfer-serve || true) ))
echo "SOCKETS $n LISTEN $l ENGINES $e STATES ${st:-none}"
rm -f /tmp/swap_primary_ss.$$
'@
$sockAt = Get-Date; $portClearAt = $null; $sockFirst = $null; $sockNote = ""
Say "  :8000 sockets before /Run (ss inside $Distro; poll every $SocketPollSeconds s, <= $SocketWaitSeconds s):"
while ($true) {
    $sp = Invoke-Wsl $sockProbe
    $el = [math]::Round(((Get-Date) - $sockAt).TotalSeconds, 1)
    $m = [regex]::Match($sp.out, 'SOCKETS (\d+) LISTEN (\d+) ENGINES (\d+) STATES (.*)')
    if ($sp.out -match 'SS_FAILED' -or -not $m.Success) {
        $sockNote = "the ss probe failed (rc $($sp.rc)): $($sp.out -replace "`n", ' | ') - not waiting"
        $warnings.Add("PORT CLEAR: $sockNote"); break
    }
    $sn = [int]$m.Groups[1].Value; $sl = [int]$m.Groups[2].Value; $se = [int]$m.Groups[3].Value
    $sst = $m.Groups[4].Value.Trim()
    if ($null -eq $sockFirst) {
        $sockFirst = "$sn socket(s)$(if ($sn) { " ($sst)" })"
        Say "    $($sockAt.ToString('HH:mm:ss')): $sockFirst, LISTEN $sl, engine processes $se"
    }
    if ($sl -gt 0 -or $se -gt 0) { $sockNote = "a launch is in flight after $el s (LISTEN $sl, engine processes $se) - the watchdog got there first"; break }
    if ($sn -eq 0) { $portClearAt = Get-Date; break }
    if ($el -ge $SocketWaitSeconds) {
        $sockNote = "still $sn socket(s) on :8000 ($sst) after $el s - /Run anyway"
        $warnings.Add("PORT CLEAR: $sockNote"); break
    }
    Start-Sleep -Seconds $SocketPollSeconds
}
$sockWaitSecs = [math]::Round(((Get-Date) - $sockAt).TotalSeconds, 1)
if ($portClearAt) {
    Say "  PORT CLEAR at $($portClearAt.ToString('HH:mm:ss')): no socket on :8000 - waited $sockWaitSecs s (first look: $sockFirst)"
} else { Say "  PORT NOT CLEAR after $sockWaitSecs s: $sockNote" }
$portLine = if ($portClearAt) { "port clear $($portClearAt.ToString('HH:mm:ss')) (waited $sockWaitSecs s)" } else { "port not clear ($sockNote)" }
$c = Get-EngineCounts
if ($c[0] -gt 0 -or $c[2] -gt 0 -or (Test-Port 8000)) {
    $runAt = Get-Date
    Say "  a launch is already in flight at $($runAt.ToString('HH:mm:ss')) (the watchdog got there first) - not calling schtasks /Run; it reads the new serving.env too"
} else {
    $runAt = Get-Date
    $r = Invoke-Native { & schtasks.exe /Run /TN $PrimaryTask }
    Say "  RUN ISSUED at $($runAt.ToString('HH:mm:ss')): schtasks /Run $PrimaryTask -> rc $($r.rc): $($r.out)"
}
$scan = @"
tail -c +$($logOffset + 1) ~/primary.log 2>/dev/null > /tmp/swap_primary_scan.`$`$
grep -E '$(if ($isNinfer) { $LoadFailureNinfer } else { $LoadFailure })' /tmp/swap_primary_scan.`$`$ | head -n 40 | cut -c1-300
m=`$(grep -oE 'estimated maximum model length is [0-9]+' /tmp/swap_primary_scan.`$`$ | tail -n 1 | grep -oE '[0-9]+$')
[ -n "`$m" ] && echo "ESTIMATED_MAX_MODEL_LEN `$m"
rm -f /tmp/swap_primary_scan.`$`$
true
"@
$upAt = $null; $lastNote = Get-Date; $failLines = @(); $estimated = $null
while (((Get-Date) - $runAt).TotalSeconds -lt $TimeoutSeconds) {
    Start-Sleep -Seconds 5
    if ((Get-HealthCode) -eq 200) { $upAt = Get-Date; break }
    $s = Invoke-Wsl $scan
    $found = @($s.out -split "`n" | Where-Object { $_.Trim() })
    $est = $found | Where-Object { $_ -like "ESTIMATED_MAX_MODEL_LEN *" } | Select-Object -Last 1
    if ($est) { $estimated = ($est -replace '^ESTIMATED_MAX_MODEL_LEN ', '') }
    $failLines = @($found | Where-Object { $_ -notlike "ESTIMATED_MAX_MODEL_LEN *" })
    if ($failLines.Count -gt 0) { break }
    if (((Get-Date) - $lastNote).TotalSeconds -ge 30) {
        $lastNote = Get-Date
        $c = Get-EngineCounts
        $tail = Invoke-Wsl "tail -c +$($logOffset + 1) ~/primary.log 2>/dev/null | tail -n 1 | cut -c1-160"
        Say "  waiting $([int]((Get-Date) - $runAt).TotalSeconds) s: vllm serve $($c[0]), engine core $($c[1]), ninfer-serve $($c[2]); log: $($tail.out)"
    }
}
if ($failLines.Count -gt 0) {
    $failAt = Get-Date
    Say "=== SUMMARY"
    Say "  env    : $EnvPath -> box1\serving.env (previous saved as serving.env.before-swap)"
    Say "  times  : kills sent $($killAt.ToString('HH:mm:ss')), processes gone $($goneAt.ToString('HH:mm:ss')), VRAM released $($vramAt.ToString('HH:mm:ss')), $portLine, /Run issued $($runAt.ToString('HH:mm:ss')), load failure seen $($failAt.ToString('HH:mm:ss')) ($([int]($failAt - $runAt).TotalSeconds) s after /Run)"
    Say "  cache  : $cacheAtRun"
    Say "  template: $tplLine"
    if ($estimated) { Say "  estimated_max_model_len: $estimated (MAX_MODEL_LEN asked: $maxLen)" }
    Say "  FAIL   : the new engine's load failed - $($failLines.Count) matching line(s) in ~/primary.log since offset ${logOffset}:"
    foreach ($l in $failLines) { Say "    | $l" }
    Say "  VRAM   : $(Get-Vram)"
    Say "=== LOAD FAILED - box1\serving.env is the NEW file; $BeforeSwap holds the old one; not rolled back (exit 3)"
    exit 3
}
if (-not $upAt) {
    Say "  FAIL: /health did not answer 200 within $TimeoutSeconds s, and no load-failure line was seen"
    Say "=== ENGINE NOT UP - box1\serving.env is the NEW file; $BeforeSwap holds the old one; read ~/primary.log (exit 4)"
    exit 4
}
$startSecs = [math]::Round(($upAt - $runAt).TotalSeconds, 1)
$darkSecs = [math]::Round(($upAt - $darkAt).TotalSeconds, 1)
Say "  /health 200 at $($upAt.ToString('HH:mm:ss')): $startSecs s after /Run, :8000 dark for $darkSecs s"

# ---------------------------------------------------------------- f. verify
Say "--- f. verify"
$vfail = New-Object System.Collections.Generic.List[string]
$after = Get-Models
Say "  /v1/models: $(Format-Models $after)"
$served = $null
if ($after) { $served = $after.data | Where-Object { $_.id -eq "primary" } | Select-Object -First 1 }
if (-not $served) { $vfail.Add("/v1/models does not list 'primary'") }
else {
    if ([int]$served.max_model_len -ne $maxLen) {
        $vfail.Add("max_model_len is $($served.max_model_len), the env file says $maxLen")
    }
    if ($isNinfer) {
        # NInfer's /v1/models carries no `root` (src/serve/openai_common.cpp make_models_list): the
        # file being served is argv[1] of the running ninfer-serve.
        $same = Invoke-Wsl @"
p=`$(pgrep -x ninfer-serve | head -n 1)
[ -n "`$p" ] || { echo "DIFF no ninfer-serve process"; exit 0; }
a=`$(tr '\0' '\n' < /proc/`$p/cmdline | sed -n 2p); a=`$(realpath -m -- "`$a")
b=`$(realpath -m -- "$($cfg["NINFER_MODEL"] -replace '^~', '$HOME')")
[ "`$a" = "`$b" ] && echo "SAME `$a" || echo "DIFF served=`$a configured=`$b"
"@
        Say "  served artifact (ninfer-serve argv[1]): $($same.out)"
        if ($same.out -notmatch 'SAME') { $vfail.Add("ninfer-serve is not serving NINFER_MODEL $($cfg["NINFER_MODEL"]) ($($same.out))") }
    } else {
        $same = Invoke-Wsl "a=`$(realpath -m -- '$($served.root)'); b=`$(realpath -m -- `"$($wslDir -replace '^~', '$HOME')`"); [ `"`$a`" = `"`$b`" ] && echo SAME || echo `"DIFF `$a `$b`""
        if ($same.out -notmatch 'SAME') { $vfail.Add("served root $($served.root) is not WSL_MODEL_DIR $wslDir ($($same.out))") }
    }
}
$grab = @"
tail -c +$($logOffset + 1) ~/primary.log 2>/dev/null > /tmp/swap_primary_log.`$`$
for p in $(if ($isNinfer) { "'engine ready |' 'capacity | KV' 'context cache |' 'warmup complete' 'listening on http://'" } else { "'GPU KV cache size:' 'Model loading took' 'Graph capturing finished'" }); do
  l=`$(grep -F "`$p" /tmp/swap_primary_log.`$`$ | tail -n 1)
  [ -n "`$l" ] || l="(no '`$p' line in this launch's output)"
  echo "`$l" | cut -c1-240
done
rm -f /tmp/swap_primary_log.`$`$
"@
$lines = (Invoke-Wsl $grab).out -split "`n"
foreach ($l in $lines) { Say "  primary.log: $l" }
Say "  VRAM after: $(Get-Vram)"
$chatBody = @{ model = "primary"; max_tokens = 16
               messages = @(@{ role = "user"; content = "Reply with the single word pong." }) } | ConvertTo-Json -Depth 5
$sw = [Diagnostics.Stopwatch]::StartNew()
try {
    $resp = Invoke-RestMethod -Uri "$Base/v1/chat/completions" -Method Post -ContentType "application/json" `
        -Body $chatBody -TimeoutSec 120 -UseBasicParsing
    $sw.Stop()
    Say "  16-token chat: $([math]::Round($sw.Elapsed.TotalSeconds, 2)) s round trip, completion_tokens $($resp.usage.completion_tokens), finish $($resp.choices[0].finish_reason)"
} catch {
    $sw.Stop()
    $vfail.Add("16-token chat failed after $([math]::Round($sw.Elapsed.TotalSeconds, 2)) s: $($_.Exception.Message)")
}
# reasoning_effort as this platform's callers send it. vLLM 0.29.0 hands the request field to
# the chat template (protocol.py build_chat_params), and Qwen3.8's vendor template RAISES on
# anything but xhigh/medium/low - an HTTP 400 for the whole turn - while Box 2's router sends
# `high` and Open WebUI's task prompts `minimal`. CHAT_TEMPLATE's compat file maps them. Both
# rows run on every swap and rollback: `high` is what the front door sends, whatever the model.
$effortCodes = [ordered]@{}
foreach ($effort in "high", "low") {
    $effortBody = @{ model = "primary"; max_tokens = 16; reasoning_effort = $effort
                     messages = @(@{ role = "user"; content = "Reply with the single word OK." }) } | ConvertTo-Json -Depth 5
    $code = 0; $detail = ""
    try {
        $code = [int](Invoke-WebRequest -Uri "$Base/v1/chat/completions" -Method Post -ContentType "application/json" `
            -Body $effortBody -TimeoutSec 120 -UseBasicParsing).StatusCode
    } catch {
        if ($_.Exception.Response) {
            $code = [int]$_.Exception.Response.StatusCode
            # PowerShell 5.1 has already read the error body into ErrorDetails; the stream is spent.
            if ($_.ErrorDetails -and $_.ErrorDetails.Message) { $detail = $_.ErrorDetails.Message }
        } else { $detail = $_.Exception.Message }
    }
    $effortCodes[$effort] = $code
    $detail = ($detail -replace "\s+", " ").Trim()
    if ($detail.Length -gt 240) { $detail = $detail.Substring(0, 240) }
    Say "  reasoning_effort=$effort chat: HTTP $code$(if ($code -ne 200 -and $detail) { " - $detail" })"
    if ($code -ne 200) { $vfail.Add("reasoning_effort=$effort chat returned HTTP $code, not 200 (template: $tplLine)") }
}
if ($tplSha) {
    # The file the engine read is ~/<name> as run_primary.ps1 installed it (CR-stripped): it must
    # be the repo file, and the engine's own argv must carry --chat-template.
    $tplHome = $cfg["CHAT_TEMPLATE"] -replace '^~', '$HOME'
    $tplCheck = Invoke-Wsl @"
a=; [ -f "$tplHome" ] && a=`$(sha256sum < "$tplHome" | cut -c1-64)
b=`$(sed 's/\r`$//' '$tplWsl' | sha256sum | cut -c1-64)
echo "INSTALLED `${a:-missing} REPO_LF `$b"
$(if ($isNinfer) { "pgrep -a -x ninfer-serve" } else { "pgrep -af '[v]llm serve'" }) | grep -q -- '--chat-template' && echo ARGV_HAS_CHAT_TEMPLATE || echo ARGV_LACKS_CHAT_TEMPLATE
"@
    Say "  chat template in WSL: $($tplCheck.out -replace "`n", '; ')"
    if ($tplCheck.out -notmatch 'INSTALLED ([0-9a-f]{64}) REPO_LF \1') { $vfail.Add("$($cfg["CHAT_TEMPLATE"]) inside WSL is not box1\$tplName ($($tplCheck.out -replace "`n", '; '))") }
    if ($tplCheck.out -notmatch 'ARGV_HAS_CHAT_TEMPLATE') { $vfail.Add("the running $(if ($isNinfer) { 'ninfer-serve' } else { 'vllm serve' }) has no --chat-template in its argv") }
}

# ---------------------------------------------------------------- g. summary
Say "=== SUMMARY"
Say "  before : $(Format-Models $before)"
Say "  after  : $(Format-Models $after)"
Say "  env    : $EnvPath -> box1\serving.env (previous saved as serving.env.before-swap)"
Say "  times  : kills sent $($killAt.ToString('HH:mm:ss')), processes gone $($goneAt.ToString('HH:mm:ss')), VRAM released $($vramAt.ToString('HH:mm:ss')), $portLine, /Run issued $($runAt.ToString('HH:mm:ss')), /health 200 $($upAt.ToString('HH:mm:ss'))"
Say "  stop   : $stopSecs s$(if ($killed) { ' (SIGKILL)' }); start $startSecs s after /Run; :8000 dark for $darkSecs s"
Say "  cache  : $cacheAtRun (before launch)"
Say "  template: $tplLine"
Say "  effort : reasoning_effort high -> HTTP $($effortCodes['high']), low -> HTTP $($effortCodes['low'])"
if ($estimated) { Say "  estimated_max_model_len: $estimated" }
foreach ($w in $warnings) { Say "  WARN   : $w" }
if ($vfail.Count -gt 0) {
    foreach ($f in $vfail) { Say "  FAIL   : $f" }
    Say "=== VERIFICATION FAILED - the engine is up on the new file but not as expected; not rolled back (exit 3)"
    exit 3
}
Say "=== SWAPPED: primary serves $artifact at $maxLen on $runtime (exit 0)"
exit 0
