# One click: start everything, wait until it really answers, open the dashboard.
#
#   powershell -ExecutionPolicy Bypass -File Deployment\START.ps1
#
# Waits for the AI service to load Whisper and the voice model (first start
# can take a minute), then prints what is actually running.
$root = Split-Path $PSScriptRoot -Parent
$logs = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force $logs | Out-Null

Write-Host "Freeing ports 8001 / 5000 / 5173 ..."
foreach ($port in 8001, 5000, 5173) {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
}

if ((Get-Service MongoDB -ErrorAction SilentlyContinue).Status -ne "Running") {
    Write-Host "Starting MongoDB ..."
    Start-Service MongoDB -ErrorAction SilentlyContinue
}

Write-Host "Starting AI service (loads the speech and voice models) ..."
Start-Process -WorkingDirectory "$root\AI_Model" -FilePath "$root\AI_Model\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "service:app", "--port", "8001", "--host", "127.0.0.1" `
    -RedirectStandardOutput "$logs\ai.log" -RedirectStandardError "$logs\ai.err.log"

Write-Host "Starting backend ..."
Start-Process -WorkingDirectory "$root\Backend" -FilePath "node" -ArgumentList "server.js" `
    -RedirectStandardOutput "$logs\backend.log" -RedirectStandardError "$logs\backend.err.log"

Write-Host "Starting dashboard ..."
Start-Process -WorkingDirectory "$root\Frontend" -FilePath "cmd" `
    -ArgumentList "/c", "npm run dev > `"$logs\frontend.log`" 2>&1"

function Wait-Url($name, $url, $tries) {
    foreach ($i in 1..$tries) {
        try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null
              Write-Host "  $name OK"; return $true } catch { Start-Sleep 1 }
    }
    Write-Host "  $name FAILED - see $logs" -ForegroundColor Red
    return $false
}

# uvicorn and node bind IPv4; Vite binds IPv6. PS 5.1 does not fall back between them.
$ok  = Wait-Url "AI service " "http://127.0.0.1:8001/health" 180
$ok  = (Wait-Url "backend   " "http://127.0.0.1:5000/api/ai/health" 60) -and $ok
$ok  = (Wait-Url "dashboard " "http://localhost:5173" 60) -and $ok

if ($ok) {
    $h = Invoke-RestMethod "http://127.0.0.1:8001/health"
    Write-Host ""
    Write-Host "Ready." -ForegroundColor Green
    $where = if ($h.asr_device -eq "cuda") { "GPU" } else { "CPU" }
    Write-Host "  speech model : Whisper $($h.asr_model) on $where"
    Write-Host "  voice check  : $($h.speaker_verification)  ($($h.speaker_model))"
    Write-Host "  microphone   : $($h.mic)"
    Write-Host "  keywords     : $($h.keywords)"
    if ($h.keywords -eq 0) {
        Write-Host ""
        Write-Host "  No phrase enrolled yet - record one in the browser first." -ForegroundColor Yellow
    }
    Start-Process "http://localhost:5173"
} else {
    Write-Host ""
    Write-Host "Something did not start. Logs are in $logs" -ForegroundColor Red
}
