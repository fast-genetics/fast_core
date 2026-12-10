#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run a key generator inside the pinned original of the GEMMA port: the authors' static
# binary of GEMMA 0.98.5 (GCC 7.5.0, GSL 2.6, OpenBLAS 0.3.9 with DYNAMIC_ARCH, glibc 2.31),
# with the Haswell kernels and one thread. The binary is static and not stripped, so a
# generator can be linked against the addresses of its routines and loaded into it:
#
#   inject.sh GENERATOR.c OUT [ARG]      needs gcc, ld, objcopy, gdb, curl; Linux x86-64 with AVX2 and FMA
#
# GENERATOR.c defines `void entry(void)` (see inj.h). It is compiled free-standing, linked
# at an address of its own with the binary's symbols (ld --just-symbols), copied into the
# process when it has reached main (so the C library and OpenBLAS are set up), and called.
# It writes $INJ_OUT and reads $INJ_ARG. The binary is downloaded once to
# ${GEMMA_PINNED:-~/.cache/fast_core/gemma-0.98.5} and checked by its SHA-256.
set -euo pipefail
SRC=$(readlink -f "$1"); OUT=$(readlink -f "$2"); ARG=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${GEMMA_PINNED:-$HOME/.cache/fast_core/gemma-0.98.5}
SHA=ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b
if [ ! -x "$BIN" ]; then
  mkdir -p "$(dirname "$BIN")"
  curl -sSfL https://github.com/genetics-statistics/GEMMA/releases/download/v0.98.5/gemma-0.98.5-linux-static-AMD64.gz | gunzip > "$BIN.part"
  mv "$BIN.part" "$BIN"; chmod +x "$BIN"
fi
echo "$SHA  $BIN" | sha256sum -c --quiet
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
cat > "$W/link.ld" <<'LD'
SECTIONS { . = 0x20000000; .text : { *(.text.entry) *(.text*) *(.rodata*) *(.data*) *(.bss*) *(COMMON) } /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) } }
LD
gcc -O1 -fno-builtin -ffreestanding -fno-pic -fno-stack-protector -fno-tree-loop-distribute-patterns -mcmodel=large -mno-red-zone \
    -ffp-contract=off -I"$HERE" -c "$SRC" -o "$W/g.o"
ld -T "$W/link.ld" --just-symbols="$BIN" "$W/g.o" -o "$W/g.elf"
objcopy -O binary "$W/g.elf" "$W/g.bin"
ENTRY=$(nm "$W/g.elf" | awk '$3 == "entry" { print "0x" $1 }')
cat > "$W/run.gdb" <<GDB
set pagination off
set confirm off
break main
run
call (long)mmap(0x20000000, 0x4000000, 7, 0x32, -1, 0)
restore $W/g.bin binary 0x20000000
call ((void(*)(void))$ENTRY)()
kill
quit
GDB
INJ_OUT="$OUT" INJ_ARG="$ARG" OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 gdb -q -batch -x "$W/run.gdb" "$BIN" > "$W/gdb.log" 2>&1 || { cat "$W/gdb.log"; exit 1; }
grep -E "SIG|Cannot|rror" "$W/gdb.log" && { cat "$W/gdb.log"; exit 1; } || true
test -s "$OUT"
