param(
    [switch]$SkipSkel,
    [switch]$SkipLib,
    [switch]$UseHmx,
    [switch]$BuildVerify,
    [string]$HexagonSdk = '',
    [int]$MaxSpills = 91
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if (-not (Test-Path 'build')) { New-Item -ItemType Directory -Path 'build' | Out-Null }

$clangDir = 'C:\msys64\clang64\bin'
$hexClang = Join-Path $clangDir 'clang.exe'
$hexDump  = Join-Path $clangDir 'llvm-objdump.exe'
$hexExtraFlags = @()
$hexExtraObjs  = @()
$hexTarget     = '--target=hexagon-unknown-none-elf'

# Auto-detect Qualcomm Hexagon SDK 6.2+ (required for v79 -mhmx / qurt_hmx)
$sdkCand = $null
if ($HexagonSdk) {
    $sdkCand = $HexagonSdk
} elseif ($env:HEXAGON_SDK_ROOT -and (Test-Path $env:HEXAGON_SDK_ROOT)) {
    $sdkCand = $env:HEXAGON_SDK_ROOT
} elseif (Test-Path 'C:\Qualcomm\Hexagon_SDK') {
    $sdkDir = Get-ChildItem 'C:\Qualcomm\Hexagon_SDK' -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^6\.' } | Sort-Object Name -Descending | Select-Object -First 1
    if ($sdkDir) { $sdkCand = $sdkDir.FullName }
}
if (-not $sdkCand) {
    $deskMatch = Get-ChildItem (Join-Path $env:USERPROFILE 'Desktop') -Directory -Filter 'Hexagon_SDK*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($deskMatch) {
        $inner = Get-ChildItem (Join-Path $deskMatch.FullName 'Hexagon_SDK') -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^6\.' } | Sort-Object Name -Descending | Select-Object -First 1
        if ($inner) { $sdkCand = $inner.FullName }
    }
}
$hexIncFlags = @()
if ($sdkCand) {
    $qClang = Get-ChildItem (Join-Path $sdkCand 'tools\HEXAGON_Tools') -Recurse -Filter 'hexagon-clang.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($qClang) {
        $qBin = $qClang.DirectoryName
        $qDump = Join-Path $qBin 'hexagon-llvm-objdump.exe'
        if (-not (Test-Path $qDump)) { $qDump = Join-Path $qBin 'llvm-objdump.exe' }
        if ($UseHmx) {
            $hexClang = $qClang.FullName
            if (Test-Path $qDump) { $hexDump = $qDump }
            $hexTarget = ''
            $hexExtraFlags += @('-mv79', '-mhmx', '-DQ4_HAS_HMX')
            $hexIncFlags += @(
                '-I', (Join-Path $sdkCand 'incs'),
                '-I', (Join-Path $sdkCand 'incs\stddef'),
                '-I', (Join-Path $sdkCand 'rtos\qurt\computev79\include\qurt'),
                '-I', (Join-Path $sdkCand 'rtos\qurt\computev79\include\posix'),
                '-I', (Join-Path $sdkCand 'libs\qhl_hmx\inc\qhblas_hmx'),
                '-I', (Join-Path $sdkCand 'libs\qhl_hvx\inc\internal')
            )
            $qhlHmxSrc = Join-Path $sdkCand 'libs\qhl_hmx\src\qhblas_hmx'
            $hmxAsm = Get-ChildItem $sdkCand -Recurse -Filter 'qurt_hmx_asm.o' -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match 'v79|v75|v73' } | Select-Object -First 1
            if ($hmxAsm) { $hexExtraObjs += $hmxAsm.FullName }
            Write-Output "=== Detected Qualcomm Hexagon SDK: $sdkCand (HMX ENABLED: $hexClang) ==="
        } else {
            Write-Output "=== Detected Qualcomm Hexagon SDK: $sdkCand (pass -UseHmx to enable HMX) ==="
        }
    }
}
if ($UseHmx -and ($hexExtraFlags -notcontains '-mhmx')) {
    throw "Qualcomm Hexagon SDK 6.2+ (hexagon-clang.exe) not found! Install QPM3 from https://softwarecenter.qualcomm.com and install Hexagon SDK 6.2+, or pass -HexagonSdk <path>."
}

$ndkRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk\ndk'
$ndkVer = Get-ChildItem $ndkRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
if (-not $ndkVer) { throw "No Android NDK found under $ndkRoot" }
$ndkBin   = Join-Path $ndkVer.FullName 'toolchains\llvm\prebuilt\windows-x86_64\bin'
$ndkClang = Join-Path $ndkBin 'clang.exe'
$hexLld   = Join-Path $ndkBin 'ld.lld.exe'
if (-not (Test-Path $ndkClang)) { throw "NDK clang not found: $ndkClang" }

$pyCheck = @"
import subprocess, sys
from collections import Counter
obj, dump, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = subprocess.check_output(
    [dump, "-d", "--mattr=+hvxv79,+hvx-length128b,+hvx-ieee-fp", obj],
    text=True,
)
cur = ""
sp = Counter()
for l in out.splitlines():
    if l.endswith(":"):
        cur = l.strip()
    if "vmem(r29" in l or "vmemu(r29" in l:
        sp[cur] += 1
tot = sum(sp.values())
print(f"BUILT_OBJ: {obj} | HVX_VMEM_R29={tot} (limit<={limit})")
for fn, cnt in sp.most_common(12):
    print(f"  {cnt:3d}  {fn}")
if tot > limit:
    print(f"ERROR: HVX_VMEM_R29={tot} exceeds limit {limit}!", file=sys.stderr)
    sys.exit(2)
"@

if (-not $SkipSkel) {
    Write-Output "=== Building Hexagon v79 skeleton ($(if ($UseHmx) { 'Qualcomm HMX' } else { 'native Windows clang HVX' })) ==="
    $env:PATH = "$clangDir;$env:PATH"
    $cArgs = @()
    if ($hexTarget) { $cArgs += $hexTarget; $cArgs += '-mcpu=hexagonv79' }
    $cArgs += @('-mhvx', '-mhvx-length=128b', '-mhvx-ieee-fp') + $hexExtraFlags + $hexIncFlags + @(
        '-O3', '-fPIC', '-ffreestanding', '-fno-builtin',
        '-include', 'src/hexagon_v79_qf32_compat.h',
        '-Wall', '-Wextra', '-c', 'src/qwen4_skel.c', '-o', 'build/qwen4_skel.o'
    )
    & $hexClang @cArgs
    if ($LASTEXITCODE -ne 0) { throw "Hexagon clang failed ($LASTEXITCODE)" }

    $qwenHmxObjs = @()
    if ($sdkCand -and $qClang) {
        $hmxCompiler = $qClang.FullName
        $hmxIncs = @(
            '-I', (Join-Path $sdkCand 'incs'),
            '-I', (Join-Path $sdkCand 'incs\stddef'),
            '-I', (Join-Path $sdkCand 'rtos\qurt\computev79\include\qurt'),
            '-I', (Join-Path $sdkCand 'rtos\qurt\computev79\include\posix'),
            '-I', (Join-Path $sdkCand 'libs\qhl_hmx\inc\qhblas_hmx'),
            '-I', (Join-Path $sdkCand 'libs\qhl_hvx\inc\internal')
        )
        $hmxSrcDir = Join-Path $sdkCand 'libs\qhl_hmx\src\qhblas_hmx'
        if ((Test-Path 'src/qwen4_hmx.c') -and (Test-Path $hmxSrcDir)) {
            Write-Output "=== Compiling separate HMX TU (src/qwen4_hmx.c + qhl_hmx) with Qualcomm SDK ==="
            $hArgs = @('-mv79', '-mhmx', '-mhvx', '-mhvx-length=128b', '-DQ4_HAS_HMX', '-O3', '-fPIC', '-ffreestanding', '-fno-builtin') + $hmxIncs + @('-Wall', '-Wextra', '-c', 'src/qwen4_hmx.c', '-o', 'build/qwen4_hmx.o')
            & $hmxCompiler @hArgs
            if ($LASTEXITCODE -ne 0) { throw "qwen4_hmx.c compile failed ($LASTEXITCODE)" }
            $qwenHmxObjs += 'build/qwen4_hmx.o'
            foreach ($qf in @('qhblas_hmx_matrix_matrix_mpy_ahf.c', 'qhblas_hmx_transfer_row_ahf.c', 'qhblas_hmx_transfer_column_ahf.c', 'qhblas_hmx_matrix_matrix_mpy_hf_sm.S')) {
                $qPath = Join-Path $hmxSrcDir $qf
                $qObj = Join-Path 'build' (($qf -replace '\.(c|S)$', '') + '.o')
                $qArgs = @('-mv79', '-mhmx', '-mhvx', '-mhvx-length=128b', '-O3', '-fPIC', '-ffreestanding', '-fno-builtin') + $hmxIncs + @('-c', $qPath, '-o', $qObj)
                & $hmxCompiler @qArgs
                if ($LASTEXITCODE -ne 0) { throw "qhl_hmx compile failed for $qf ($LASTEXITCODE)" }
                $qwenHmxObjs += $qObj
            }
        }
    }

    $lldArgs = @('-shared', '-T', 'src/hexagon_skel.lds', '-soname', 'libqwen4_skel.so', '-o', 'build/libqwen4_skel.so', 'build/qwen4_skel.o') + $qwenHmxObjs + $hexExtraObjs
    & $hexLld @lldArgs
    if ($LASTEXITCODE -ne 0) { throw "ld.lld failed ($LASTEXITCODE)" }

    $pyCheck | python - 'build/qwen4_skel.o' $hexDump $MaxSpills
    if ($LASTEXITCODE -ne 0) { throw "HVX spill check failed ($LASTEXITCODE)" }
    $soSize = (Get-Item 'build/libqwen4_skel.so').Length
    Write-Output "BUILT_SO: build/libqwen4_skel.so ($soSize bytes)"
}

if ($BuildVerify) {
    Write-Output "=== Building Hexagon v79 verify harness (Methods 0..7) ==="
    $vArgs = @()
    if ($hexTarget) { $vArgs += $hexTarget; $vArgs += '-mcpu=hexagonv79' }
    $vArgs += @('-mhvx', '-mhvx-length=128b', '-mhvx-ieee-fp') + $hexExtraFlags + $hexIncFlags + @(
        '-O3', '-fPIC', '-ffreestanding', '-fno-builtin',
        '-include', 'src/hexagon_v79_qf32_compat.h',
        '-Wall', '-Wextra', '-c', 'src/test_v79_verify_skel.c', '-o', 'build/test_v79_verify_skel.o'
    )
    & $hexClang @vArgs
    if ($LASTEXITCODE -ne 0) { throw "test_v79_verify_skel clang failed ($LASTEXITCODE)" }
    $qhlObjs = @()
    if ($UseHmx -and $qhlHmxSrc -and (Test-Path $qhlHmxSrc)) {
        $qhlFiles = @(
            'qhblas_hmx_matrix_matrix_mpy_ahf.c',
            'qhblas_hmx_transfer_row_ahf.c',
            'qhblas_hmx_transfer_column_ahf.c',
            'qhblas_hmx_matrix_matrix_mpy_hf_sm.S'
        )
        foreach ($qf in $qhlFiles) {
            $qPath = Join-Path $qhlHmxSrc $qf
            $qObj = Join-Path 'build' (($qf -replace '\.(c|S)$', '') + '.o')
            $qArgs = @('-mv79', '-mhmx', '-mhvx', '-mhvx-length=128b', '-O3', '-fPIC', '-ffreestanding', '-fno-builtin') + $hexIncFlags + @('-c', $qPath, '-o', $qObj)
            & $hexClang @qArgs
            if ($LASTEXITCODE -ne 0) { throw "qhl_hmx compile failed for $qf ($LASTEXITCODE)" }
            $qhlObjs += $qObj
        }
    }
    $vlldArgs = @('-shared', '-T', 'src/hexagon_skel.lds', '-soname', 'libtest_v79_verify_skel.so', '-o', 'build/libtest_v79_verify_skel.so', 'build/test_v79_verify_skel.o') + $qhlObjs + $hexExtraObjs
    & $hexLld @vlldArgs
    if ($LASTEXITCODE -ne 0) { throw "test_v79_verify_skel ld.lld failed ($LASTEXITCODE)" }
    $pyCheck | python - 'build/test_v79_verify_skel.o' $hexDump $MaxSpills
    if ($LASTEXITCODE -ne 0) { throw "test_v79_verify_skel HVX spill check failed ($LASTEXITCODE)" }
    Write-Output "BUILT_VERIFY_SO: build/libtest_v79_verify_skel.so ($((Get-Item 'build/libtest_v79_verify_skel.so').Length) bytes)"

    & $ndkClang "--target=aarch64-linux-android35" -O3 "-march=armv8.4-a+fp16+i8mm+dotprod+bf16" -Wall -Wextra `
        src/test_v79_verify.c -lm -ldl -o build/test_v79_verify
    if ($LASTEXITCODE -ne 0) { throw "test_v79_verify build failed ($LASTEXITCODE)" }
    Write-Output "BUILT_VERIFY_BIN: build/test_v79_verify ($((Get-Item 'build/test_v79_verify').Length) bytes)"
}

Write-Output "=== Building ARM64 qwen4_android (NDK $($ndkVer.Name)) ==="
& $ndkClang "--target=aarch64-linux-android35" -O3 "-march=armv8.4-a+fp16+i8mm+dotprod+bf16" -DQ4_HAS_HEXAGON_NPU -pthread `
    src/qwen4_engine.c -lm -ldl -o build/qwen4_android
if ($LASTEXITCODE -ne 0) { throw "qwen4_android build failed ($LASTEXITCODE)" }
Write-Output "BUILT_BIN: build/qwen4_android ($((Get-Item 'build/qwen4_android').Length) bytes)"

if (-not $SkipLib) {
    Write-Output "=== Building ARM64 libhexa_engine.so ==="
    & $ndkClang "--target=aarch64-linux-android35" -O3 "-march=armv8.4-a+fp16+i8mm+dotprod+bf16" -DQ4_HAS_HEXAGON_NPU -DHEXA_JNI_LIB -fPIC -shared -pthread `
        src/qwen4_engine.c -lm -ldl -llog -o build/libhexa_engine.so
    if ($LASTEXITCODE -ne 0) { throw "libhexa_engine.so build failed ($LASTEXITCODE)" }
    Write-Output "BUILT_LIB: build/libhexa_engine.so ($((Get-Item 'build/libhexa_engine.so').Length) bytes)"
}
