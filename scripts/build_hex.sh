#!/usr/bin/env bash
set -euo pipefail

SRC="${1:?usage: build_hex.sh <src.c> <out.o> <out.so> <soname>}"
OBJ="$2"
SO="$3"
SONAME="$4"

clang --version | head -n 1
clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp \
  -O3 -fPIC -ffreestanding -fno-builtin \
  -include src/hexagon_v79_qf32_compat.h \
  -Wall -Wextra -c "$SRC" -o "$OBJ"
ld.lld -shared -T src/hexagon_skel.lds -soname "$SONAME" -o "$SO" "$OBJ"

python3 - "$OBJ" <<'PY'
import subprocess, sys
from collections import Counter
obj = sys.argv[1]
out = subprocess.check_output(
    ["llvm-objdump", "-d", "--mattr=+hvxv79,+hvx-length128b,+hvx-ieee-fp", obj],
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
print(f"BUILT_OBJ: {obj} | HVX_VMEM_R29={tot}")
for fn, cnt in sp.most_common(12):
    print(f"  {cnt:3d}  {fn}")
PY
echo "BUILT_SO: $SO ($(stat -c%s "$SO") bytes)"
