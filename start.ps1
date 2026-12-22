# TaskGenie launcher for Windows: starts Docker if it isn't running, sets
# TaskGenie up on the first run, builds and starts its container (agents'
# code runs in there, not on your machine) and opens the web UI.
#
#   start.cmd               start TaskGenie and open the web UI
#   start.cmd update        rebuild it with the latest code, restart it
#   start.cmd stop          stop it (sessions are kept)  -- or stop.cmd
#   start.cmd logs          follow the server's output
#   start.cmd link          open the web UI again (and print its link)
#   ... -NoBrowser          print the link, don't open it
param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "update", "stop", "logs", "link")]
    [string]$Action = "start",
    [switch]$NoBrowser
)

# Native commands report through $LASTEXITCODE; "Stop" would turn their
# stderr into errors in Windows PowerShell.
$ErrorActionPreference = "Continue"

$script:KeepOpen = $false

function Test-FromExplorer {
    # Double-clicked (start.cmd, or "Run with PowerShell"): the window
    # closes when this ends, so it waits to be read.
    try {
        $self = Get-CimInstance Win32_Process -Filter "ProcessId=$PID" -ErrorAction Stop
        $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($self.ParentProcessId)" -ErrorAction Stop
        if ($parent.Name -eq "explorer.exe") { return $true }
        if ($parent.Name -ne "cmd.exe") { return $false }
        $grandparent = Get-Process -Id $parent.ParentProcessId -ErrorAction Stop
        return $grandparent.ProcessName -eq "explorer"
    } catch {
        return $false
    }
}

function Wait-ToClose {
    if ($script:KeepOpen) { [void](Read-Host "Press Enter to close") }
}

function Fail([string]$Message) {
    Write-Host ""
    Write-Host $Message -ForegroundColor Red
    Wait-ToClose
    exit 1
}

function Test-DockerUp {
    cmd /c "docker info >nul 2>&1"
    return $LASTEXITCODE -eq 0
}

function Start-DockerIfNeeded {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Fail "Docker isn't installed. Install Docker Desktop (https://docs.docker.com/desktop/setup/install/windows-install/), then run this again."
    }
    if (Test-DockerUp) { return }
    $exe = Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"
    if (-not (Test-Path -LiteralPath $exe)) {
        Fail "Docker isn't running. Start Docker Desktop, then run this again."
    }
    Write-Host "Starting Docker Desktop (this can take a minute)..."
    Start-Process -FilePath $exe
    $deadline = (Get-Date).AddMinutes(3)
    while (-not (Test-DockerUp)) {
        if ((Get-Date) -gt $deadline) {
            Fail "Docker didn't come up within 3 minutes. Start Docker Desktop yourself, then run this again."
        }
        Start-Sleep -Seconds 3
    }
    Write-Host "Docker is running."
}

function Test-Running {
    # All three of its containers (one down -- the runner, say -- and start
    # starts it again).
    $ids = @(docker compose ps --status running -q taskgenie runner mcp 2>$null)
    return ($ids.Count -eq 3)
}

function Test-AnyRunning {
    $ids = @(docker compose ps --status running -q 2>$null)
    return ($ids.Count -gt 0)
}

function Get-Models([string]$Url, [string]$Key) {
    # What the server at $Url offers: Status (its HTTP status; 0: no
    # answer) and Models (their ids).
    $headers = @{}
    if ($Key) { $headers["Authorization"] = "Bearer $Key" }
    try {
        $reply = Invoke-RestMethod -Uri "$Url/models" -Headers $headers -TimeoutSec 5 -UseBasicParsing
        return @{ Status = 200; Models = @($reply.data | ForEach-Object { $_.id }) }
    } catch {
        $status = 0
        if ($_.Exception.Response) { $status = [int]$_.Exception.Response.StatusCode }
        return @{ Status = $status; Models = @() }
    }
}

function Get-Json([string]$Url, [string]$Key) {
    $headers = @{}
    if ($Key) { $headers["Authorization"] = "Bearer $Key" }
    try {
        return Invoke-RestMethod -Uri $Url -Headers $headers -TimeoutSec 5 -UseBasicParsing
    } catch {
        return $null
    }
}

function Get-ServerLimits([string]$Url, [string]$Key) {
    # How many tokens one request can hold (Context) and how many requests
    # the server runs at once (Slots), as far as it says: llama.cpp's /props
    # (and servers like it), the model list (vLLM's max_model_len, n_ctx),
    # LM Studio's loaded models, Ollama's running ones. 0: it didn't say.
    # Vision: whether it takes pictures ($null: it didn't say) -- /props'
    # modalities, or LM Studio's "vlm" for a model that sees.
    $root = $Url -replace '/v1$', ''
    $limits = @{ Context = 0; Slots = 0; Vision = $null }
    $props = Get-Json "$root/props" $Key
    if ($props) {
        if ($props.default_generation_settings.n_ctx) { $limits.Context = [int]$props.default_generation_settings.n_ctx }
        if ($props.total_slots) { $limits.Slots = [int]$props.total_slots }
        if ($null -ne $props.modalities.vision) { $limits.Vision = [bool]$props.modalities.vision }
    }
    if (-not $limits.Context) {
        $first = @((Get-Json "$Url/models" $Key).data)[0]
        if ($first.max_model_len) { $limits.Context = [int]$first.max_model_len }
        elseif ($first.meta.n_ctx) { $limits.Context = [int]$first.meta.n_ctx }
    }
    if (-not $limits.Context -or $null -eq $limits.Vision) {
        $loaded = @((Get-Json "$root/api/v0/models" $Key).data | Where-Object { $_.state -eq "loaded" })[0]
        if ($loaded) {
            if (-not $limits.Context -and $loaded.loaded_context_length) { $limits.Context = [int]$loaded.loaded_context_length }
            if ($null -eq $limits.Vision -and $loaded.type -in @("vlm", "llm")) { $limits.Vision = ($loaded.type -eq "vlm") }
        }
    }
    if (-not $limits.Context) {
        $running = @((Get-Json "$root/api/ps" $Key).models | Where-Object { $_.context_length })[0]
        if ($running) { $limits.Context = [int]$running.context_length }
    }
    return $limits
}

function Read-Number([string]$Question, [int]$Default, [int]$Minimum = 1) {
    # A whole number (32768, or 32k), at least $Minimum.
    if ($Default -lt $Minimum) { $Default = $Minimum }
    while ($true) {
        $answer = (Read-Host "$Question [$Default]").Trim()
        $number = $null
        if (-not $answer) { $number = $Default }
        elseif ($answer -match '^(\d+)\s*[kK]$') { $number = [int]$Matches[1] * 1024 }
        elseif ($answer -match '^\d+$') { $number = [int]$answer }
        if ($null -ne $number -and $number -ge $Minimum) { return $number }
        if ($null -ne $number) { Write-Host "At least $Minimum, please (tokens: 32k is 32768)." }
        else { Write-Host "A whole number, please (32768, or 32k)." }
    }
}

function ConvertTo-ContainerUrl([string]$Url) {
    # Inside the container "localhost" is the container itself: this
    # machine is host.docker.internal.
    return ($Url -replace '^(https?://)(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?=[:/]|$)', '${1}host.docker.internal')
}

function Write-Utf8([string]$Name, [string]$Text) {
    $path = Join-Path (Get-Location).Path $Name
    [System.IO.File]::WriteAllText($path, ($Text -replace "`r`n", "`n"), (New-Object System.Text.UTF8Encoding $false))
}

function ConvertTo-EnvValue([string]$Value) {
    # A value as .env holds it. docker compose expands `$` in a plain value
    # and stops at " #": anything but plain characters goes in single quotes,
    # which it (and python-dotenv) read as written. (A value with a ' in it
    # is asked for again: single quotes can't hold one.)
    if ($Value -match '^[A-Za-z0-9._:/@%+=,-]*$') { return $Value }
    return "'" + $Value + "'"
}

function Write-EnvFile([string]$Url, [string]$Key, [bool]$Vision, [int]$Context, [int]$Slots) {
    # .env from .env.example, with the answers filled in.
    if (-not (Test-Path -LiteralPath ".env.example")) {
        Fail "No .env.example here: run this from TaskGenie's folder."
    }
    $lines = @(Get-Content -LiteralPath ".env.example" -Encoding UTF8)
    $out = foreach ($line in $lines) {
        if ($line -like "TASKGENIE_BASE_URL=*") { "TASKGENIE_BASE_URL=$(ConvertTo-EnvValue $Url)" }
        elseif ($line -like "TASKGENIE_API_KEY=*") { "TASKGENIE_API_KEY=$(ConvertTo-EnvValue $Key)" }
        elseif ($line -like "TASKGENIE_VISION=*") { "TASKGENIE_VISION=$($Vision.ToString().ToLower())" }
        elseif ($line -like "TASKGENIE_CTX_WINDOW=*") { "TASKGENIE_CTX_WINDOW=$Context" }
        elseif ($line -like "TASKGENIE_MAX_CONCURRENT_LLM=*") { "TASKGENIE_MAX_CONCURRENT_LLM=$Slots" }
        else { $line }
    }
    $out += ""
    $out += "# Where TaskGenie's container reaches the model server (the launcher wrote this)."
    $out += "TASKGENIE_CONTAINER_BASE_URL=$(ConvertTo-EnvValue (ConvertTo-ContainerUrl $Url))"
    Write-Utf8 ".env" (($out -join "`n") + "`n")
}

function Write-OverrideFile([bool]$Tools) {
    $flag = if ($Tools) { '"true"' } else { '"false"' }
    Write-Utf8 "compose.override.yaml" @"
# This machine's additions to compose.yaml (the launcher wrote this; docker
# compose merges it in, git ignores it). Change a line, then: start.cmd update
services:
  taskgenie:
    build:
      args:
        # Node.js for the agents, and a real browser to test web pages in.
        WITH_NODE: $flag
        WITH_BROWSER: $flag
        # More for the agents (when one asks for a tool: a TOOL REQUEST):
        # EXTRA_APT: "ffmpeg imagemagick pandoc golang default-jdk-headless"
        # EXTRA_PIP: "scipy scikit-learn"
        # EXTRA_NPM: "vite eslint"
  # What all agents' code together may use (the runner: snippets, builds,
  # browsers). Defaults: 8g and 2048 processes.
  # runner:
  #   mem_limit: 16g
  #   pids_limit: 4096

"@
}

function Read-YesNo([string]$Question, [bool]$Default) {
    $hint = if ($Default) { "[Y/n]" } else { "[y/N]" }
    $answer = (Read-Host "$Question $hint").Trim()
    if (-not $answer) { return $Default }
    return $answer.ToLower().StartsWith("y")
}

function Initialize-Settings {
    if (Test-Path -LiteralPath ".env") { return }
    Write-Host "First run: a few questions (the answers go into .env; edit it any time)."
    Write-Host ""
    Write-Host "TaskGenie needs a model server with an OpenAI-compatible API (LM Studio,"
    Write-Host "llama.cpp's server, vLLM, Ollama...), with a model that calls tools."
    $url = (Read-Host "Its address [http://localhost:1234/v1]").Trim().TrimEnd("/")
    if (-not $url) { $url = "http://localhost:1234/v1" }
    if ($url -notmatch '^https?://') { $url = "http://$url" }
    $key = ""
    $probe = Get-Models $url ""
    if ($probe.Status -eq 401 -or $probe.Status -eq 403) {
        $key = (Read-Host "It asks for an API key").Trim()
        while ($key.Contains("'")) {
            $key = (Read-Host "A key with ' in it can't go in .env as is -- the key (or Enter, and add it to .env by hand)").Trim()
        }
        $probe = Get-Models $url $key
    }
    if ($probe.Models.Count -gt 0) {
        Write-Host ("Found it. Models: " + ($probe.Models -join ", ")) -ForegroundColor Green
    } elseif ($probe.Status -eq 0) {
        Write-Host "No answer from $url right now: fine if it isn't running yet (TaskGenie waits for it)." -ForegroundColor Yellow
    } else {
        Write-Host "$url answered with HTTP $($probe.Status): check the address (it usually ends in /v1)." -ForegroundColor Yellow
    }
    # TaskGenie compacts an agent's history before it outgrows a request,
    # and never sends more requests at once than the server runs: too high,
    # and requests fail (or queue behind workers); too low only costs speed.
    Write-Host ""
    $limits = if ($probe.Status -eq 200) { Get-ServerLimits $url $key } else { @{ Context = 0; Slots = 0; Vision = $null } }
    $said = @()
    if ($limits.Context) { $said += "$($limits.Context) tokens per request" }
    if ($limits.Slots) { $said += "$($limits.Slots) requests at once" }
    if ($limits.Vision -eq $true) { $said += "it takes pictures" }
    if ($limits.Vision -eq $false) { $said += "no pictures" }
    if ($said.Count -gt 0) { Write-Host ("The server says: " + ($said -join ", ") + ".") -ForegroundColor Green }
    if (-not $limits.Context) {
        Write-Host "How much one request can hold is your server's setting for the model (LM Studio: Context Length)."
    }
    $contextDefault = if ($limits.Context) { $limits.Context } else { 32768 }
    $slotsDefault = if ($limits.Slots) { $limits.Slots } else { 2 }
    $context = Read-Number "Context window: tokens one request can hold" $contextDefault 1000
    $slots = Read-Number "Requests the server runs at once (its parallel slots)" $slotsDefault
    # (Unknown: yes. A server that refuses one, TaskGenie stops sending them.)
    $see = $limits.Vision -ne $false
    $vision = Read-YesNo "Can the model see pictures (a vision model)? Agents can then look at their screenshots." $see
    Write-EnvFile $url $key $vision $context $slots
    Write-Host "Saved to .env."
}

function Initialize-Toolbox {
    if (Test-Path -LiteralPath "compose.override.yaml") { return }
    Write-Host ""
    $tools = Read-YesNo "Give agents Node.js and a real browser (Chromium) to test web pages in? About 1.5 GB more to download, once." $true
    Write-OverrideFile $tools
}

function Get-Link([int]$WaitSeconds = 120) {
    # The sign-in link the server printed (its token is kept between
    # restarts), on the port this machine reaches it at. (Only what it said
    # since it started: a restarted container's log still has the last run's
    # line, and the browser opened before the server was up.)
    $deadline = (Get-Date).AddSeconds($WaitSeconds)
    $token = $null
    while (-not $token) {
        $line = $null
        $id = docker compose ps -q taskgenie 2>$null | Select-Object -First 1
        $since = if ($id) { docker inspect -f '{{.State.StartedAt}}' $id 2>$null }
        if ($since) {
            $line = docker compose logs --no-log-prefix --since $since taskgenie 2>$null |
                Select-String -Pattern 'Web UI:\s+https?://\S*\?token=([A-Za-z0-9_-]+)' | Select-Object -First 1
        }
        if ($line) {
            $token = $line.Matches[0].Groups[1].Value
        } elseif ((Get-Date) -gt $deadline) {
            return $null
        } else {
            Start-Sleep -Seconds 2
        }
    }
    $port = "8765"
    $mapped = docker compose port taskgenie 8765 2>$null | Select-Object -First 1
    if ($mapped -match ':(\d+)\s*$') { $port = $Matches[1] }
    return "http://127.0.0.1:$port/?token=$token"
}

function Open-Ui([int]$WaitSeconds = 120) {
    $link = Get-Link $WaitSeconds
    if (-not $link) { Fail "TaskGenie didn't start. See what it said:  start.cmd logs" }
    Write-Host ""
    Write-Host "TaskGenie is running: $link" -ForegroundColor Green
    if (-not $NoBrowser) { Start-Process $link }
}

function Get-ProjectsDir {
    $dir = "TaskGenie-projects"
    $line = Get-Content -LiteralPath ".env" -ErrorAction SilentlyContinue |
        Where-Object { $_ -match '^\s*TASKGENIE_PROJECTS_HOST_DIR=(.+)$' } | Select-Object -Last 1
    if ($line -match '=(.+)$') { $dir = $Matches[1].Trim() }
    if ($dir -match '^(["''])(.*)\1$') { $dir = $Matches[2] }  # (as compose reads it)
    return [System.IO.Path]::GetFullPath([System.IO.Path]::Combine((Get-Location).Path, $dir))
}

function Start-TaskGenie([bool]$Rebuild) {
    Start-DockerIfNeeded
    Initialize-Settings
    Initialize-Toolbox
    if ((Test-Running) -and -not $Rebuild) {
        Write-Host "TaskGenie is already running (start.cmd update rebuilds it with the latest code)."
    } else {
        Write-Host ""
        Write-Host "Building and starting TaskGenie (the first build takes a few minutes)..."
        New-Item -ItemType Directory -Force -Path (Get-ProjectsDir) | Out-Null
        docker compose up -d --build
        if ($LASTEXITCODE -ne 0) { Fail "docker compose couldn't start TaskGenie (see above)." }
    }
    Open-Ui
    Write-Host "Your projects land in: $(Get-ProjectsDir)"
    Write-Host "Stop it with stop.cmd (sessions are kept). start.cmd opens it again."
}

# Dot-sourced (tests): the functions only.
if ($MyInvocation.InvocationName -eq ".") { return }

Set-Location -LiteralPath $PSScriptRoot
$script:KeepOpen = Test-FromExplorer
switch ($Action) {
    "start" { Start-TaskGenie $false }
    "update" { Start-TaskGenie $true }
    "link" {
        if (-not (Test-DockerUp) -or -not (Test-Running)) { Fail "TaskGenie isn't running: start.cmd starts it." }
        Open-Ui 5
    }
    "logs" { docker compose logs -f --tail 200 taskgenie }
    "stop" {
        if (-not (Test-DockerUp) -or -not (Test-AnyRunning)) {
            Write-Host "TaskGenie isn't running."
        } else {
            docker compose stop
            Write-Host "Stopped. Sessions are kept: start.cmd starts it again (and resumes them from the UI)."
        }
    }
}
Wait-ToClose
