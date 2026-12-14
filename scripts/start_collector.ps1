# Starts the PeMS live feed collector as a detached, console-less process.
# Safe to run any time: it does nothing if it is already running. After a shutdown run it again;
# snapshots already saved in data_live\raw are kept.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\start_collector.ps1
$root = Split-Path $PSScriptRoot -Parent
$py = "C:\Users\emirc\venvs\adaptive\Scripts\pythonw.exe"
$running = Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -match "collect_pems\.py" }
if ($running) { "Collector is already running (pid $($running.ProcessId -join ', '))"; exit }
New-Item -ItemType Directory -Force "$root\data_live" | Out-Null
$cmd = "`"$py`" -u scripts\collect_pems.py --log data_live\collector.log"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $root}
"Started collector, pid $($r.ProcessId). Follow it in data_live\collector.log"
