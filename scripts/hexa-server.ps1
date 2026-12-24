param(
    [ValidateSet('start', 'stop', 'status', 'log')]
    [string]$Action = 'start',
    [string]$Serial = '',
    [string]$Experts = '',
    [string]$ExpertsT2 = '',
    [string]$DenseOverlay = '',
    [int]$ThinkingBudget = 0,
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
        $presetArg = if ($Usable) {
            ' --usable'
        } else {
            ' --threads 6 --t2-mb 3328 --verify-m 5'
        }
        $m4Arg = if ($M4) {
            ' --cecar --cecar-tau 2 --ace /data/local/tmp/qwen4/qwen4_ace.bin --spec-tail-ram-only --max-ufs-miss 2 --evict'
        } else { '' }
        $cmd = "pkill -x qwen4_android 2>/dev/null || true; sleep 0.3; unset LD_LIBRARY_PATH; export ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'; setsid nohup /data/local/tmp/qwen4_android --dir /data/local/tmp/qwen4 --dense qwen4_dense_q4.bin$expArg$t2ExpArg$overlayArg$thinkArg --npu --pin-perf-cores --io-threads 6 --spec-p 3 --cache-mb 2048$presetArg$m4Arg --npu-hc --npu-gemm-out --dflash2 --max-seq 131072 --serve 8765 </dev/null >/data/local/tmp/hexa_srv.log 2>&1 &"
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
