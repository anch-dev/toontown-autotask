# Sample GPU engine utilization aggregated by (adapter LUID, engine type),
# optionally per process. The Intel iGPU vs NVIDIA split is what matters on
# this machine: capture/DWM composition live on the iGPU, the game render and
# YOLO on the NVIDIA card (see PERF_HANDOFF.md "GPU topology").
#
# Usage: .\probe_gpu_engines.ps1 [-Seconds 8] [-Label "phase"] [-PerProcess]
param(
    [int]$Seconds = 8,
    [string]$Label = "phase",
    [switch]$PerProcess
)

$samples = Get-Counter -Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples $Seconds
$agg = @{}
foreach ($s in $samples) {
    foreach ($c in $s.CounterSamples) {
        if ($c.CookedValue -le 0.01) { continue }
        if ($c.InstanceName -match 'pid_(\d+)_luid_0x[0-9a-fA-F]+_(0x[0-9a-fA-F]+).*engtype_(\w+)') {
            if ($PerProcess) {
                $key = "pid $($Matches[1]) $($Matches[3]) $($Matches[2])"
            } else {
                $key = "$($Matches[2])/$($Matches[3])"
            }
            if (-not $agg.ContainsKey($key)) { $agg[$key] = 0.0 }
            $agg[$key] += $c.CookedValue
        }
    }
}
Write-Output "== $Label (mean % over $Seconds s) =="
foreach ($entry in ($agg.GetEnumerator() | Sort-Object Value -Descending)) {
    $mean = $entry.Value / $Seconds
    if ($mean -lt 0.5) { continue }
    $suffix = ""
    if ($PerProcess) {
        $procId = ($entry.Key -split ' ')[1]
        $name = try { (Get-Process -Id $procId -ErrorAction Stop).ProcessName } catch { "?" }
        $suffix = " ($name)"
    }
    Write-Output ("{0}{1}: {2:N1}%" -f $entry.Key, $suffix, $mean)
}
