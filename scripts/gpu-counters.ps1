# Windows performance counters are adapter-wide. No PIDs, user names or registry paths are emitted.
$ErrorActionPreference = 'Stop'
$engine = New-Object System.Diagnostics.PerformanceCounterCategory 'GPU Engine'
$memory = New-Object System.Diagnostics.PerformanceCounterCategory 'GPU Adapter Memory'
$names = @(Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\DirectX' | ForEach-Object {
    Get-ItemProperty -LiteralPath $_.PSPath
} | Where-Object { $_.VendorId -eq 0x1002 -and $_.AdapterLuid } | ForEach-Object {
    'luid_0x{0:X8}_0x{1:X8}_phys_0' -f ($_.AdapterLuid -shr 32), ($_.AdapterLuid -band 0xFFFFFFFFL)
})
$available = @($memory.ReadCategory()['dedicated usage'].Keys | Where-Object { $_ -in $names })
if ($available.Count -ne 1) { throw "Expected exactly one active AMD adapter" }
$name = $available[0]
$previous = @{}
$start = [DateTime]::UtcNow
while (([DateTime]::UtcNow - $start).TotalHours -lt 3) {
    $current = @{}
    $sums = @{}
    $usage = $memory.ReadCategory()['dedicated usage'][$name].RawValue
    $values = $engine.ReadCategory()['running time'].Values
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    foreach ($v in $values) {
        $id = $v.InstanceName
        if ($id.IndexOf($name,[System.StringComparison]::OrdinalIgnoreCase) -lt 0) { continue }
        $sample = $v.Sample
        $current[$id] = $sample
        if ($previous.ContainsKey($id)) {
            $elapsed = $sample.TimeStamp100nSec - $previous[$id].TimeStamp100nSec
            $delta = $sample.RawValue - $previous[$id].RawValue
            if ($elapsed -gt 0 -and $delta -ge 0) {
                $key = $id.Substring($id.IndexOf('_eng_')).Split('_')[2]
                $sums[$key] += 100.0 * $delta / $elapsed
            }
        }
    }
    if ($sums.Count) {
        $max = [Math]::Min(100.0, [double](($sums.Values | Measure-Object -Maximum).Maximum))
        [Console]::WriteLine(('{0},{1},{2}' -f $now, [Math]::Round($max * 1000), $usage))
        [Console]::Out.Flush()
    }
    $previous = $current
    Start-Sleep -Milliseconds 115
}
