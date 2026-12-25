param(
  [ValidateSet("quick","full")][string]$Mode = "quick",
  [ValidateSet("auto","cpu","xpu","cuda")][string]$ClassifierDevice = "auto",
  [ValidateSet("cpu","cuda","xpu","auto")][string]$DetectorDevice = "xpu",
  [switch]$RebuildData,
  [switch]$SkipTransfer,
  [switch]$SkipDetection,
  [int]$Epochs = 0
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (!(Test-Path -LiteralPath $python)) { throw "Existing .venv missing. Install the project Python environment first." }
function Run-Python { & $python @args; if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE): $args" } }
Run-Python -m safesite_lab.preflight
if ($RebuildData -or !(Test-Path -LiteralPath "data\safesite_v2\summary.json")) { Run-Python -m safesite_lab.data }
$cli=@("-m","safesite_lab.classify","--mode",$Mode,"--device",$ClassifierDevice)
if ($SkipTransfer) { $cli += "--skip-transfer" }
if ($Epochs -gt 0) { $cli += @("--epochs",$Epochs) }
Run-Python @cli
if (!$SkipDetection) {
  $cli=@("-m","safesite_lab.detect","--mode",$Mode,"--device",$DetectorDevice)
  if ($Epochs -gt 0) { $cli += @("--epochs",$Epochs) }
  try { Run-Python @cli } catch { Write-Warning "Detection incomplete: $_. Generating report with available measured results." }
}
Run-Python -m safesite_lab.report --mode $Mode
Write-Host "Open results/safesite_v2/report/$Mode/rapport.md"
