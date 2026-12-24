param(
    [switch]$SkipSkel,
    [switch]$SkipLib,
    [int]$MaxSpills = 91
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if (-not (Test-Path 'build')) { New-Item -ItemType Directory -Path 'build' | Out-Null }

$clangDir = 'C:\msys64\clang64\bin'
$hexClang = Join-Path $clangDir 'clang.exe'
$hexDump  = Join-Path $clangDir 'llvm-objdump.exe'

$ndkRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk\ndk'
$ndkVer = Get-ChildItem $ndkRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
if (-not $ndkVer) { throw "No Android NDK found under $ndkRoot" }
$ndkBin   = Join-Path $ndkVer.FullName 'toolchains\llvm\prebuilt\windows-x86_64\bin'
$ndkClang = Join-Path $ndkBin 'clang.exe'
$hexLld   = Join-Path $ndkBin 'ld.lld.exe'
if (-not (Test-Path $ndkClang)) { throw "NDK clang not found: $ndkClang" }

if (-not $SkipSkel) {
    Write-Output "=== Building Hexagon v79 skeleton (native Windows clang) ==="
    $env:PATH = "$clangDir;$env:PATH"
    & $hexClang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp `
        -O3 -fPIC -ffreestanding -fno-builtin `
        -include src/hexagon_v79_qf32_compat.h `
        -Wall -Wextra -c src/qwen4_skel.c -o build/qwen4_skel.o
    if ($LASTEXITCODE -ne 0) { throw "Hexagon clang failed ($LASTEXITCODE)" }

    & $hexLld -shared -T src/hexagon_skel.lds -soname libqwen4_skel.so -o build/libqwen4_skel.so build/qwen4_skel.o
    if ($LASTEXITCODE -ne 0) { throw "ld.lld failed ($LASTEXITCODE)" }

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
    $pyCheck | python - 'build/qwen4_skel.o' $hexDump $MaxSpills
    if ($LASTEXITCODE -ne 0) { throw "HVX spill check failed ($LASTEXITCODE)" }
    $soSize = (Get-Item 'build/libqwen4_skel.so').Length
    Write-Output "BUILT_SO: build/libqwen4_skel.so ($soSize bytes)"
}

Write-Output "=== Building ARM64 qwen4_android (NDK $($ndkVer.Name)) ==="
& $ndkClang "--target=aarch64-linux-android35" -O3 "-march=armv8.4-a+fp16+i8mm+dotprod+bf16" -DQ4_HAS_HEXAGON_NPU -pthread `
    src/qwen4_engine.c -lm -ldl -o build/qwen4_android
if ($LASTEXITCODE -ne 0) { throw "qwen4_android build failed ($LASTEXITCODE)" }
Write-Output "BUILT_BIN: build/qwen4_android ($((Get-Item 'build/qwen4_android').Length) bytes)"

if (-not $SkipLib) {
    Write-Output "=== Building ARM64 libhexa_engine.so ==="
    & $ndkClang "--target=aarch64-linux-android35" -O3 "-march=armv8.4-a+fp16+i8mm+dotprod+bf16" -DQ4_HAS_HEXAGON_NPU -DHEXA_LIB -fPIC -shared -pthread `
        src/qwen4_engine.c -lm -ldl -o build/libhexa_engine.so
    if ($LASTEXITCODE -ne 0) { throw "libhexa_engine.so build failed ($LASTEXITCODE)" }
    Write-Output "BUILT_LIB: build/libhexa_engine.so ($((Get-Item 'build/libhexa_engine.so').Length) bytes)"
}
