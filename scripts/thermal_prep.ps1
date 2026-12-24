param(
    [ValidateSet('enable', 'restore', 'status')]
    [string]$Action = 'status',
    [string]$Serial = 'R5CY204B9GB',
    [int]$Threshold = 50
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$backupPath = Join-Path $repoRoot 'results\.thermal_prep_backup.json'
$adbArgs = @()
if ($Serial) { $adbArgs += '-s', $Serial }

function Get-MaxThermalC {
    $out = & adb @adbArgs shell "cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null || true"
    $maxC = 0.0
    foreach ($line in $out) {
        $s = $line.Trim()
        if ($s -match '^\d+$') {
            $v = [double]$s
            if ($v -gt 1000) { $v = $v / 1000.0 }
            if ($v -ge 10 -and $v -le 120 -and $v -gt $maxC) { $maxC = $v }
        }
    }
    return [math]::Round($maxC, 1)
}

switch ($Action) {
    'enable' {
        if (-not (Test-Path $backupPath)) {
            $origThresh = (& adb @adbArgs shell "settings get global battery_protection_threshold").Trim()
            $origProt   = (& adb @adbArgs shell "settings get global protect_battery").Trim()
            $backupDir  = Split-Path -Parent $backupPath
            if (-not (Test-Path $backupDir)) { New-Item -ItemType Directory -Path $backupDir -Force | Out-Null }
            @{
                battery_protection_threshold = $origThresh
                protect_battery              = $origProt
            } | ConvertTo-Json | Set-Content -Path $backupPath -Encoding UTF8
            Write-Output "Saved original battery settings to $backupPath (threshold=$origThresh, protect=$origProt)"
        }
        & adb @adbArgs shell "settings put global battery_protection_threshold $Threshold"
        $curThresh = (& adb @adbArgs shell "settings get global battery_protection_threshold").Trim()
        $batt = & adb @adbArgs shell "dumpsys battery | grep -E 'level|status|USB powered|AC powered'"
        $maxC = Get-MaxThermalC
        Write-Output "Thermal prep ENABLED: battery_protection_threshold=$curThresh, max_thermal_c=${maxC}C"
        Write-Output $batt
    }
    'restore' {
        $restoreThresh = '80'
        $restoreProt = '0'
        if (Test-Path $backupPath) {
            $bk = Get-Content -Path $backupPath -Raw | ConvertFrom-Json
            if ($bk.battery_protection_threshold -and $bk.battery_protection_threshold -ne 'null') {
                $restoreThresh = [string]$bk.battery_protection_threshold
            }
            if ($bk.protect_battery -and $bk.protect_battery -ne 'null') {
                $restoreProt = [string]$bk.protect_battery
            }
        }
        & adb @adbArgs shell "settings put global battery_protection_threshold $restoreThresh; settings put global protect_battery $restoreProt"
        $curThresh = (& adb @adbArgs shell "settings get global battery_protection_threshold").Trim()
        $curProt   = (& adb @adbArgs shell "settings get global protect_battery").Trim()
        if (Test-Path $backupPath) { Remove-Item -Path $backupPath -Force }
        Write-Output "Thermal prep RESTORED: battery_protection_threshold=$curThresh, protect_battery=$curProt"
    }
    'status' {
        $curThresh = (& adb @adbArgs shell "settings get global battery_protection_threshold").Trim()
        $curProt   = (& adb @adbArgs shell "settings get global protect_battery").Trim()
        $batt = & adb @adbArgs shell "dumpsys battery | grep -E 'level|status|USB powered|AC powered|temperature'"
        $maxC = Get-MaxThermalC
        Write-Output "battery_protection_threshold=$curThresh, protect_battery=$curProt, max_thermal_c=${maxC}C"
        Write-Output $batt
    }
}
