# Launch the cross-platform Jarvis setup wizard on Windows.
# Usage:  .\setup.ps1            (guided)
#         .\setup.ps1 -Yes       (non-interactive)
#         .\setup.ps1 -Check     (health check only)
param(
    [switch]$Yes,
    [switch]$Check,
    [switch]$DryRun,
    [switch]$InstallSystem,
    [switch]$WithHyprland,
    [string]$LlmUrl,
    [string]$LlmApiKey,
    [string]$LlmModel,
    [string]$LangMode,
    [string]$WeatherCity,
    [string]$WeatherUnit,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path

function Find-Python {
    $candidates = @(
        @{ Cmd = "py"; Args = @("-3") },
        @{ Cmd = "python"; Args = @() },
        @{ Cmd = "python3"; Args = @() }
    )
    foreach ($c in $candidates) {
        $found = Get-Command $c.Cmd -ErrorAction SilentlyContinue
        if ($found) {
            try {
                & $c.Cmd @($c.Args + @("--version")) *> $null
                if ($LASTEXITCODE -eq 0) { return $c }
            } catch { }
        }
    }
    return $null
}

$py = Find-Python
if (-not $py) {
    Write-Host "Python 3.9+ was not found." -ForegroundColor Red
    Write-Host "Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and try again."
    exit 1
}

$wizardArgs = @()
if ($Yes) { $wizardArgs += "--yes" }
if ($Check) { $wizardArgs += "--check" }
if ($DryRun) { $wizardArgs += "--dry-run" }
if ($InstallSystem) { $wizardArgs += "--install-system" }
if ($WithHyprland) { $wizardArgs += "--with-hyprland" }
if ($LlmUrl) { $wizardArgs += @("--llm-url", $LlmUrl) }
if ($LlmApiKey) { $wizardArgs += @("--llm-api-key", $LlmApiKey) }
if ($LlmModel) { $wizardArgs += @("--llm-model", $LlmModel) }
if ($LangMode) { $wizardArgs += @("--lang-mode", $LangMode) }
if ($WeatherCity) { $wizardArgs += @("--weather-city", $WeatherCity) }
if ($WeatherUnit) { $wizardArgs += @("--weather-unit", $WeatherUnit) }
if ($Rest) { $wizardArgs += $Rest }

& $py.Cmd @($py.Args + @("$Dir\setup_wizard.py") + $wizardArgs)
exit $LASTEXITCODE
