param(
    [ValidateSet('start', 'stop', 'status', 'log')]
    [string]$Action = 'start',
    [string]$Serial = '',
    [string]$Experts = '',
    [string]$ExpertsT2 = '',
    [string]$DenseOverlay = '',
    [int]$ThinkingBudget = 0,
    [int]$Threads = 0,
    [int]$T2Mb = 0,
    [int]$VerifyM = 0,
    [int]$NpuPairs = -1,
    [double]$NpuRatio = -1.0,
    [double]$AceRel = -1.0,
    [int]$AceMinK = 0,
    [int]$TapMode = -1,
    [switch]$CsvDecode,
    [switch]$Usable,
    [switch]$M4
)

$adbArgs = @()
if ($Serial) {
    $adbArgs += '-s', $Serial
}

switch ($Action) {
    'start' {
        $expArg = if ($Experts) { " --experts $Experts" } else { '' }
        $t2ExpArg = if ($ExpertsT2) { " --experts-t2 $ExpertsT2" } else { '' }
        $overlayArg = if ($DenseOverlay) { " --dense-overlay $DenseOverlay" } else { '' }
        $thinkArg = if ($ThinkingBudget -gt 0) { " --thinking-budget $ThinkingBudget" } else { '' }
        $envPairs = if ($NpuPairs -ge 0) { "export Q4_NPU_MOE_PAIRS=$NpuPairs; " } else { '' }
        $envRatio = if ($NpuRatio -ge 0.0) { "export Q4_NPU_MOE_RATIO=$NpuRatio; " } else { '' }
        $tapArg = if ($TapMode -ge 0) { " --dflash2-tap-mode $TapMode" } else { '' }
        $csvArg = if ($CsvDecode) { ' --csv-decode' } else { '' }
        if ($Usable) {
            $presetArg = ' --usable'
        } else {
            $th = if ($Threads -gt 0) { $Threads } else { 6 }
            $t2 = if ($T2Mb -gt 0) { $T2Mb } else { 2560 }
            $vm = if ($VerifyM -gt 0) { $VerifyM } else { 6 }
            $presetArg = " --threads $th --t2-mb $t2 --verify-m $vm"
        }
        $m4Arg = if ($M4) {
            $aceRelVal = if ($AceRel -ge 0.0) { $AceRel } else { 0.55 }
            $aceRelArg = " --ace-rel $aceRelVal"
            $aceMinKArg = if ($AceMinK -gt 0) { " --ace-min-k $AceMinK" } else { '' }
            " --cecar --cecar-tau 2 --ace /data/local/tmp/qwen4/qwen4_ace.bin$aceRelArg$aceMinKArg --spec-tail-ram-only --max-ufs-miss 2 --evict"
        } else { '' }
        $cmd = "pkill -x qwen4_android 2>/dev/null || true; sleep 0.3; unset LD_LIBRARY_PATH; export ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'; ${envPairs}${envRatio}setsid nohup /data/local/tmp/qwen4_android --dir /data/local/tmp/qwen4 --dense qwen4_dense_q4.bin$expArg$t2ExpArg$overlayArg$thinkArg --npu --pin-perf-cores --io-threads 6 --spec-p 3 --cache-mb 2048$presetArg$m4Arg --npu-hc --npu-gemm-out --dflash2$tapArg$csvArg --max-seq 131072 --serve 8765 </dev/null >/data/local/tmp/hexa_srv.log 2>&1 &"
        & adb @adbArgs shell $cmd
        Start-Sleep -Seconds 2
        & adb @adbArgs forward tcp:8765 tcp:8765 | Out-Null
        & adb @adbArgs shell "cat /data/local/tmp/hexa_srv.log"
    }
    'stop' {
        & adb @adbArgs shell "/data/local/tmp/curl -sS --max-time 3 -X POST http://127.0.0.1:8765/v1/stop >/dev/null 2>&1 || true; sleep 0.3; pkill -x qwen4_android 2>/dev/null || true"
        Write-Output "Hexa server stopped."
    }
    'status' {
        & adb @adbArgs shell "pidof qwen4_android || echo 'NOT_RUNNING'"
        & adb @adbArgs shell "/data/local/tmp/curl -sS --max-time 5 http://127.0.0.1:8765/v1/status || true"
    }
    'log' {
        & adb @adbArgs shell "tail -n 40 /data/local/tmp/hexa_srv.log 2>/dev/null || echo 'No log'"
    }
}
