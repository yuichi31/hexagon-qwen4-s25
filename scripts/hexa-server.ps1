param(
    [ValidateSet('start', 'stop', 'status', 'log')]
    [string]$Action = 'start',
    [string]$Serial = '',
    [string]$Experts = ''
)

$adbArgs = @()
if ($Serial) {
    $adbArgs += '-s', $Serial
}

switch ($Action) {
    'start' {
        $expArg = if ($Experts) { " --experts $Experts" } else { '' }
        $cmd = "killall qwen4_android 2>/dev/null || true; sleep 0.3; unset LD_LIBRARY_PATH; export ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'; setsid /data/local/tmp/qwen4_android --dir /data/local/tmp/qwen4 --dense qwen4_dense_q4.bin$expArg --npu --threads 6 --pin-perf-cores --io-threads 6 --spec-p 3 --cache-mb 2048 --t2-mb 3328 --npu-hc --npu-gemm-out --dflash2 --verify-m 5 --max-seq 131072 --serve 8765 </dev/null >/data/local/tmp/hexa_srv.log 2>&1 &"
        & adb @adbArgs shell $cmd
        Start-Sleep -Seconds 2
        & adb @adbArgs shell "cat /data/local/tmp/hexa_srv.log"
    }
    'stop' {
        & adb @adbArgs shell "killall qwen4_android 2>/dev/null || true"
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
