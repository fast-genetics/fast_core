# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# crates/base/src/fwrite_tables.rs from data.table's src/fwriteLookups.h (1.18.6.1; the file
# has not changed since 1.12.0): `expsig`, 2^(e - 1023) as a number in [1, 10) written with 41
# significant digits, which the C compiler rounds to the nearest double (as Python's float()
# does), and `exppow`, its power of ten.
#
#   python3 make_fwrite_tables.py <data.table source>/src/fwriteLookups.h > crates/base/src/fwrite_tables.rs
import re
import struct
import sys

text = open(sys.argv[1]).read()


def block(name):
    m = re.search(r"const (?:double|int) " + name + r"\[(\d+)\] = \{(.*?)\};", text, re.S)
    n = int(m.group(1))
    items = [s.strip() for s in m.group(2).split(",") if s.strip()]
    assert len(items) == n, (name, len(items), n)
    return items


expsig = [struct.unpack("<Q", struct.pack("<d", float(s)))[0] for s in block("expsig")]
exppow = [int(s) for s in block("exppow")]
assert len(expsig) == len(exppow) == 2048
print("// Generated from data.table's src/fwriteLookups.h (1.18.6.1) by validation/fread/make_fwrite_tables.py:")
print("// `expsig[e]`, 2^(e - 1023) as a double in [1, 10) (the bits of the literal rounded to nearest),")
print("// and `exppow[e]`, its power of ten. Do not edit.")
print()
print("const EXPSIG: [u64; 2048] = [")
for i in range(0, 2048, 4):
    print("    " + " ".join("0x%016x," % v for v in expsig[i:i + 4]))
print("];")
print()
print("const EXPPOW: [i16; 2048] = [")
for i in range(0, 2048, 16):
    print("    " + " ".join("%d," % v for v in exppow[i:i + 16]))
print("];")
