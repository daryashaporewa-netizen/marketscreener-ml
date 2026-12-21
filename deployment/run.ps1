# Запуск сервиса инференса на Windows (PowerShell 5.1+).
# Эквивалент deployment/run.sh. Шаги: venv -> зависимости -> .env -> сервис.
[CmdletBinding()]
param(
    [string]$EnvFile = "",
    [switch]$SetupOnly
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $RepoRoot

$VenvDir = Join-Path $RepoRoot ".venv"
$Py = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Py)) {
    Write-Host "создание venv: $VenvDir"
    python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "python -m venv завершился с кодом $LASTEXITCODE" }
}

Write-Host "установка зависимостей: requirements.lock.txt"
& $Py -m pip install --disable-pip-version-check --no-cache-dir -r "requirements.lock.txt"
if ($LASTEXITCODE -ne 0) { throw "pip install завершился с кодом $LASTEXITCODE" }

& $Py -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check сообщил конфликт версий" }

if ($EnvFile) {
    if (-not (Test-Path -LiteralPath $EnvFile)) { throw "файл окружения не найден: $EnvFile" }
    Write-Host "загрузка окружения: $EnvFile"
    foreach ($line in Get-Content -LiteralPath $EnvFile -Encoding UTF8) {
        $t = $line.Trim()
        if (-not $t -or $t.StartsWith("#")) { continue }
        $i = $t.IndexOf("=")
        if ($i -lt 1) { continue }
        $name = $t.Substring(0, $i).Trim()
        $value = $t.Substring($i + 1).Trim()
        [Environment]::SetEnvironmentVariable($name, $value, "Process")
    }
}

if ($SetupOnly) {
    Write-Host "окружение готово (-SetupOnly), сервис не запущен"
    return
}

Write-Host "запуск сервиса: python -m src.service.app"
& $Py -m src.service.app
exit $LASTEXITCODE
