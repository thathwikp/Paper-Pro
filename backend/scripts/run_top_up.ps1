# Runs the library top-up locally and logs everything to data/logs/top_up_<timestamp>.log.
# Meant for Windows Task Scheduler, but can be run by hand:
#   powershell -NoProfile -ExecutionPolicy Bypass -File backend\scripts\run_top_up.ps1
# Re-running is safe: papers already in the database are skipped.
param([int]$TargetPerCell = 5, [switch]$DryRun)

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot

$LogDir = Join-Path $ProjectRoot "data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("top_up_{0}.log" -f (Get-Date -Format "yyyy-MM-dd_HHmm"))

# Titles contain characters like "Λ" that the Windows console encoding can't write (issues log #16)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# Keep the PC awake while this script runs (released automatically when it exits)
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
"=== Top-up started $(Get-Date) ===" | Out-File -FilePath $Log -Encoding utf8

# cmd /c merges stderr into the log without PowerShell wrapping each line as an error record
$DryRunFlag = if ($DryRun) { "--dry-run" } else { "" }
cmd /c "`"$Python`" -m backend.rag.build_library --target-per-cell $TargetPerCell $DryRunFlag >> `"$Log`" 2>&1"
$ExitCode = $LASTEXITCODE

cmd /c "`"$Python`" -m backend.scripts.corpus_stats >> `"$Log`" 2>&1"
"=== Top-up finished $(Get-Date), exit code $ExitCode ===" | Out-File -FilePath $Log -Append -Encoding utf8

[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
exit $ExitCode
