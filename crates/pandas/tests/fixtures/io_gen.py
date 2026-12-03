# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
"""Answer key of fast_pandas::io: what pandas 2.3.3 (C engine) makes of small tables.

    python io_gen.py OUTDIR

Writes OUTDIR/io_read.txt (read_csv cases), OUTDIR/io_write.txt (to_csv cases) and
OUTDIR/io_floats.txt (single numbers as text, parsed). Deterministic: every input is
built here from fixed rules and a seeded generator. Synthetic data only.

Encoding (shared with tests/io.rs): text is percent-encoded (every byte outside 0x21..0x7e,
and '%', as %XX), so that a record is a line of words separated by single spaces.
A value is: int64/uint64 decimal; float64 float.hex() ('nan', 'inf', '-inf'); bool T/F;
object s:<text> | i:<int> | u:<int> | f:<hex> | b:T | b:F. 'v*N' repeats v N times.
"""
import io
import random
import sys
import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")


def pct(b):
    if isinstance(b, str):
        b = b.encode("utf-8")
    return "".join(chr(c) if 0x21 <= c <= 0x7E and c != 0x25 else "%%%02X" % c for c in b)


def fhex(x):
    return float.hex(float(x))


def enc_obj(v):
    if isinstance(v, str):
        return "s:" + pct(v)
    if isinstance(v, (bool, np.bool_)):
        return "b:T" if v else "b:F"
    if isinstance(v, (int, np.integer)):
        if int(v) > 2**63 - 1:
            return "u:%d" % int(v)
        return "i:%d" % int(v)
    if isinstance(v, (float, np.floating)):
        return "f:" + fhex(v)
    raise TypeError(type(v))


def enc_col(s):
    dt = str(s.dtype)
    vals = s.tolist() if dt != "object" else list(s.values)
    if dt == "int64" or dt == "uint64":
        toks = ["%d" % int(v) for v in vals]
    elif dt == "float64":
        toks = [fhex(v) for v in vals]
    elif dt == "bool":
        toks = ["T" if v else "F" for v in vals]
    elif dt == "object":
        toks = [enc_obj(v) for v in vals]
    else:
        raise TypeError(dt)
    out = []  # run-length encoding
    i = 0
    while i < len(toks):
        j = i
        while j < len(toks) and toks[j] == toks[i]:
            j += 1
        out.append(toks[i] if j - i == 1 else "%s*%d" % (toks[i], j - i))
        i = j
    return dt, out


# ---------------------------------------------------------------------------------------
# generated inputs (rebuilt by the Rust test from the same rule)
def gen_table(ncols, nrows, sep, cell, sets):
    """Header c0..c{ncols-1}; every cell is `cell` with '{r}' replaced by the row number,
    except the (row, col) -> text pairs in `sets`."""
    sets = dict(((r, c), t) for r, c, t in sets)
    lines = [sep.join("c%d" % c for c in range(ncols))]
    for r in range(nrows):
        base = cell.replace("{r}", str(r))
        lines.append(sep.join(sets.get((r, c), base) for c in range(ncols)))
    return ("\n".join(lines) + "\n").encode()


def gen_spec(ncols, nrows, sep, cell, sets):
    words = ["GEN", str(ncols), str(nrows), pct(sep), pct(cell)]
    for r, c, t in sets:
        words += [str(r), str(c), pct(t)]
    return " ".join(words)


# ---------------------------------------------------------------------------------------
READ = []


def case(name, data, **kw):
    READ.append((name, data, None, kw))


def gcase(name, gen, **kw):
    READ.append((name, gen_table(*gen), gen_spec(*gen), kw))


WS = r"\s+"

# -- tokenizer, sep='\s+'
case("ws_basic", b"A B C\n1 2 3\n4 5 6\n", sep=WS)
case("ws_tabs_runs", b"A\t B \t\tC\n1 \t2\t\t3\n  4   5 6   \n", sep=WS)
case("ws_leading_trailing", b"  A B\n\t1 2\t\n 3 4 \n", sep=WS)
case("ws_crlf", b"A B\r\n1 2\r\n3 4\r\n", sep=WS)
case("ws_lone_cr", b"A B\r1 2\r3 4\r", sep=WS)
case("ws_cr_then_blank", b"A B\r 1 2\r\t3 4", sep=WS)
case("ws_blank_lines", b"\n\nA B\n\n1 2\n   \n\t\n3 4\n\n", sep=WS)
case("ws_no_final_newline", b"A B\n1 2\n3 4", sep=WS)
case("ws_no_final_newline_trailing_blank", b"A B\n1 2\n3 4  ", sep=WS)
case("ws_quotes", b'A B\n"x y" 2\n"q""r" 3\n"a"b 4\nc"d" 5\n', sep=WS)
case("ws_quote_open_eof", b'A B\n"x 2\n', sep=WS)
case("ws_too_few_fields", b"A B C\n1 2\n3\n4 5 6\n", sep=WS)
case("ws_too_many_fields_line3", b"A B\n1 2\n3 4 5\n", sep=WS)
case("ws_too_many_fields_after_blank", b"A B\n1 2\n\n\n3 4\n5 6 7\n", sep=WS)
case("ws_too_many_after_short", b"A B C\n1 2 3\n4\n5 6 7 8\n", sep=WS)
case("ws_header_only", b"A B C\n", sep=WS)
case("ws_header_only_no_newline", b"A B C", sep=WS)
case("ws_empty", b"", sep=WS)
case("ws_only_blank_lines", b"\n  \n\t\n", sep=WS)
case("ws_bom", b"\xef\xbb\xbfA B\n1 2\n", sep=WS)
case("ws_utf8", "SNP A\nrs1 é\n中 2\n".encode(), sep=WS)
case("ws_nul_byte", b"A B\n1 a\x00b\n2 c\n", sep=WS)
case("ws_header_none", b"1 2\n3 4\n", sep=WS, header=None)
case("ws_header_none_short", b"1 2 3\n4\n5 6\n", sep=WS, header=None)
case("ws_header_none_long", b"1 2\n3 4 5\n", sep=WS, header=None)
case("ws_dup_names", b"A A B A A.1\n1 2 3 4 5\n", sep=WS)
case("ws_dup_names2", b"A A.1 A\n1 2 3\n", sep=WS)
case("ws_dup_names3", b"A A A.1 A.1\n1 2 3 4\n", sep=WS)
case("ws_unnamed_header", b'A "" C\n1 2 3\n', sep=WS)

# -- default sep ','
case("csv_basic", b"A,B\n1,2\n3,4\n")
case("csv_empty_fields", b"A,B,C\n1,,3\n,,\n4,5,\n")
case("csv_spaces_kept", b"A,B\n 1 , x \n2,  y\n")
case("csv_leading_blank_line", b"A,B\n   x,1\n  ,2\n\t\n3,4\n")
case("csv_quoted", b'A,B\n"a,b",1\n"he said ""hi""",2\n"multi\nline",3\n')
case("csv_crlf", b"A,B\r\n1,2\r\n3,4\r\n")
case("csv_lone_cr", b"A,B\r1,2\r3,4")
case("csv_header_none_one_col", b"rs1\nrs2\nrs3\n", header=None)
case("csv_header_none_names", b"GENE1\nGENE2\n", header=None, names=["GENE"])
case("csv_header_none_two_cols", b"rs1,1\nrs2,2\n", header=None)
case("csv_too_many", b"A,B\n1,2\n3,4,5\n")
case("csv_blank_lines", b"A,B\n\n1,2\n\n\n3,4\n")
case("csv_print_snps_like", b"rs123\nrs456\n\nrs789", header=None)

# -- names / header / usecols
case("names_header_none", b"rs1 0.5\nrs2 1\n", sep=WS, header=None, names=["SNP", "ANNOT"])
case("names_header_none_short_line", b"rs1 0.5\nrs2\n", sep=WS, header=None, names=["SNP", "ANNOT"])
case("names_header_none_more_names", b"rs1\nrs2\n", sep=WS, header=None, names=["SNP", "ANNOT"])
case("names_header_none_too_many", b"rs1 1\nrs2 2 3\n", sep=WS, header=None, names=["SNP", "ANNOT"])
case("names_replace_header", b"A B\n1 2\n", sep=WS, header=0, names=["X", "Y"])
case("names_empty_file", b"", sep=WS, header=None, names=["SNP", "ANNOT"])
case("usecols_names", b"SNP A1 A2 Z N P\nrs1 A G 1.5 100 0.1\nrs2 C T -2 200 0.2\n", sep=WS,
     usecols=["SNP", "Z", "N"])
case("usecols_names_order", b"SNP A1 A2 Z N\nrs1 A G 1.5 100\n", sep=WS, usecols=["N", "SNP"])
case("usecols_names_missing", b"SNP A1 A2 N\nrs1 A G 100\n", sep=WS, usecols=["SNP", "Z", "N"])
case("usecols_names_missing_header_only", b"SNP N\n", sep=WS, usecols=["SNP", "Z"])
case("usecols_names_header_only", b"SNP Z N\n", sep=WS, usecols=["SNP", "Z"])
case("usecols_names_too_many_fields", b"A B C\n1 2 3\n4 5 6 7\n8 9\n", sep=WS, usecols=["A", "C"])
case("usecols_names_dup", b"A A B\n1 2 3\n", sep=WS, usecols=["A.1", "B"])
case("usecols_pos_names", b"1 rs1 0 100 A G\n1 rs2 0.5 200 C T\n", sep=WS, header=None,
     usecols=[0, 1, 2, 3], names=["CHR", "SNP", "CM", "BP"])
case("usecols_pos_noname", b"id1 x 3\nid2 y 4\n", sep=WS, header=None, usecols=[0])
case("usecols_pos_noname2", b"id1 x 3\nid2 y 4\n", sep=WS, header=None, usecols=[2, 0])
case("usecols_pos_header", b"A B C\n1 2 3\n", sep=WS, usecols=[1])
case("usecols_pos_out_of_range", b"A B\n1 2\n", sep=WS, usecols=[0, 5])
case("usecols_pos_out_of_range_none", b"1 2\n3 4\n", sep=WS, header=None, usecols=[2])

# -- NA values
case("na_default", b"A B C\nNA 1 x\nnan 2 NULL\n#N/A 3 None\n-NaN 4 n/a\n1.#QNAN 5 <NA>\n", sep=WS)
case("na_default_list_obj", ("S\n" + "\n".join(
    ["-1.#IND", "1.#QNAN", "1.#IND", "-1.#QNAN", "#N/A", "N/A", "n/a", "NA", "<NA>", "#NA",
     "NULL", "null", "NaN", "-NaN", "nan", "-nan", "None", "NAN", "na", "Nan", "none", "x"]) + "\n").encode(), sep=WS)
case("na_default_list_csv", b'S,T\n#N/A N/A,1\n"",2\n,3\n"NA",4\n')
case("na_dot", b"A B\n. 1\n2 .\n3 4\n", sep=WS, na_values=".")
case("na_dot_obj", b"A B\n. x\ny .\n", sep=WS, na_values=".")
case("na_dot_NA", b"A B C\n. NA x\n1 2 .\n", sep=WS, na_values=[".", "NA"])
case("na_numeric_str", b"A B\n-9 -9.0\n-9.00 1\n2 -9\n", sep=WS, na_values=["-9"])
case("na_numeric_1e3", b"A B\n1000 1e3\n1000.0 5\n", sep=WS, na_values=["1e3"])
case("na_inf", b"A B\ninf 1\nInfinity 2\n-inf 3\n", sep=WS, na_values=["inf"])
case("na_all", b"A B\nNA .\nnan NA\n", sep=WS, na_values=["."])
case("na_int_sentinel", b"A\n-9223372036854775808\nNA\n5\n", sep=WS)
case("na_int_min_no_na", b"A\n-9223372036854775808\n5\n", sep=WS)

# -- type inference
case("infer_ints", b"A B C D\n1 +2 -3 007\n-0 0 1 08\n", sep=WS)
case("infer_int_spaces_csv", b"A,B\n 1,2 \n3 , 4\n")
case("infer_floats", b"A B C D E F\n1.5 1e5 .5 5. -.5e-3 +1.0\n2 1E5 0.0 -0.0 1e-0 3\n", sep=WS)
case("infer_inf_nan", b"A B C D\ninf -inf Infinity -Infinity\n1 2 3 4\n+inf INF +Infinity iNfInItY\n", sep=WS)
case("infer_inf_variants_obj", b"A B\ninfinity -infinity\n1.0 inf\nInf -INF\n", sep=WS)
case("infer_hex_like", b"A B C\n0x10 1e 1d5\n1 2 3\n", sep=WS)
case("infer_int_overflow_uint", b"A\n9223372036854775808\n18446744073709551615\n", sep=WS)
case("infer_int_max", b"A B\n9223372036854775807 -9223372036854775808\n0 0\n", sep=WS)
case("infer_uint_overflow", b"A\n18446744073709551616\n1\n", sep=WS)
case("infer_uint_with_neg", b"A\n18446744073709551615\n-1\n", sep=WS)
case("infer_uint_with_na", b"A B\n18446744073709551615 1\nNA 2\n", sep=WS)
case("infer_overflow_then_float", b"A\n99999999999999999999\n1.5\n", sep=WS)
case("infer_float_then_overflow", b"A\n1.5\n99999999999999999999\n", sep=WS)
case("infer_bigint_alone", b"A\n123456789012345678901234567890\n", sep=WS)
case("infer_float_overflow", b"A B C\n1e308 1e309 1.8e308\n1 2 3\n", sep=WS)
case("infer_all_na", b"A B\nNA .\nNA .\n", sep=WS)
case("infer_all_na_dot", b"A B\nNA .\nNA .\n", sep=WS, na_values=".")
case("infer_bool", b"A B C D\nTrue FALSE true tRuE\nFalse TRUE false FaLsE\n", sep=WS)
case("infer_bool_na", b"A B\nTrue 1\nNA 2\n", sep=WS)
case("infer_bool_mixed", b"A B\nTrue 1\n1 0\n", sep=WS)
case("infer_bool_yes", b"A\nyes\nno\n", sep=WS)
case("infer_int_na_float", b"A B\n1 2\nNA 3\n4 .\n", sep=WS, na_values=".")
case("infer_bigint_na", b"A\n9007199254740993\nNA\n", sep=WS)
case("infer_strings", b"SNP A1\nrs1 A\nrs2 1\n3 G\n", sep=WS)
case("infer_mixed_garbage", b"A B C\n1 1.5 1.5.5\n2 1e5x --1\n", sep=WS)
case("infer_chr_like", b"CHR BP\n1 100\nX 200\n", sep=WS)
case("infer_empty_string_csv", b'A,B\n"",1\nx,2\n')

# -- dtype
SUMSTATS = b"SNP A1 A2 Z N\nrs1 A G 1.5 1000\nrs2 C T -2.25 2000.5\nrs3 G A NA 1500\n"
DTYPE = {"SNP": str, "Z": float, "N": float, "A1": str, "A2": str}
case("dtype_sumstats", SUMSTATS, sep=WS, na_values=".", usecols=["SNP", "Z", "N"], dtype=DTYPE)
case("dtype_sumstats_alleles", SUMSTATS, sep=WS, na_values=".", usecols=["SNP", "Z", "N", "A1", "A2"], dtype=DTYPE)
case("dtype_str_numbers", b"SNP Z N\n1 2 3\n007 1e5 NA\n", sep=WS, na_values=".", dtype=DTYPE)
case("dtype_float_ints", b"SNP Z N\nrs1 1 3\nrs2 9007199254740993 12345678901234567\n", sep=WS, dtype=DTYPE)
case("dtype_float_garbage", b"SNP Z N\nrs1 1.5 100\nrs2 abc 200\n", sep=WS, na_values=".", usecols=["SNP", "Z", "N"], dtype=DTYPE)
case("dtype_float_garbage_quote", b"SNP Z N\nrs1 1.5 100\nrs2 it's 200\n", sep=WS, dtype=DTYPE)
case("dtype_float_garbage_first", b"SNP Z N\nrs1 x 100\nrs2 y z\n", sep=WS, dtype=DTYPE)
case("dtype_float_overflow", b"SNP Z N\nrs1 1.5 100\nrs2 1e400 200\n", sep=WS, dtype=DTYPE)
case("dtype_float_overflow_na", b"SNP Z N\nrs1 NA 100\nrs2 1e400 200\n", sep=WS, dtype=DTYPE)
case("dtype_float_underscore", b"SNP Z N\nrs1 1_0 100\n", sep=WS, dtype=DTYPE)
case("dtype_float_NAN", b"SNP Z N\nrs1 NAN 100\n", sep=WS, dtype=DTYPE)
case("dtype_float_bool", b"SNP Z N\nrs1 True 100\nrs2 false 200\nrs3 NA 1\n", sep=WS, dtype=DTYPE)
case("dtype_float_uint_conflict", b"SNP Z N\nrs1 18446744073709551615 100\nrs2 NA 200\n", sep=WS, dtype=DTYPE)
case("dtype_float_bigint_overflow", b"SNP Z N\nrs1 99999999999999999999 100\nrs2 1.5 200\n", sep=WS, dtype=DTYPE)
case("dtype_float_bigint_overflow_na", b"SNP Z N\nrs1 99999999999999999999 100\nrs2 NA 200\n", sep=WS, dtype=DTYPE)
case("dtype_float_uint_only", b"SNP Z N\nrs1 18446744073709551615 100\n", sep=WS, dtype=DTYPE)
case("dtype_float_inf", b"SNP Z N\nrs1 inf -Infinity\n", sep=WS, dtype=DTYPE)
case("dtype_np_float64", b"A B C\n1 2 x\n3 NA y\n", sep=WS, na_values=[".", "NA"], dtype={"B": np.float64, "A": np.float64})
case("dtype_str_dup_names", b"SNP SNP Z\n1 2 3\n", sep=WS, dtype={"SNP": str})
case("dtype_header_only", b"SNP Z N\n", sep=WS, dtype=DTYPE)
case("dtype_header_only_usecols", b"SNP A1 Z N\n", sep=WS, usecols=["SNP", "Z"], dtype=DTYPE)
case("dtype_str_uint_conflict", b"SNP Z N\n18446744073709551615 1 1\nNA 2 2\n", sep=WS, dtype=DTYPE)

# -- LDSC-like tables
case("ldsc_ldscore", b"CHR\tSNP\tBP\tL2\n1\trs1\t100\t1.234\n1\trs2\t200\t-0.5\n", sep=WS, header=0, na_values=".")
case("ldsc_annot", b"CHR\tBP\tSNP\tCM\tbase\tANNOT\n1\t100\trs1\t0\t1\t0.5\n1\t200\trs2\t0.1\t1\t0\n", sep=WS, header=0, na_values=".")
case("ldsc_frq", b" CHR  SNP A1 A2 MAF NCHROBS\n 1 rs1 A G 0.25 1000\n 1 rs2 C T NA 0\n", sep=WS, header=0, na_values=".")
case("ldsc_bim", b"1\trs1\t0\t100\tA\tG\n1\trs2\t0.5\t200\tC\tT\n", sep=WS, header=None, usecols=[0, 1, 2, 3], names=["CHR", "SNP", "CM", "BP"])
case("ldsc_fam", b"F1 I1 0 0 1 -9\nF2 I2 0 0 2 -9\n", sep=WS, header=None, usecols=[1])
case("ldsc_cts", b"rs1 0.5\nrs2 1.5\n", sep=WS, na_values=".", header=None, names=["SNP", "ANNOT"])
case("ldsc_merge_alleles", b"SNP A1 A2\nrs1 A G\nrs2 . T\n", sep=WS, header=0, na_values=".")
case("ldsc_gene_coord", b"GENE CHR START END\nG1 1 100 200\nG2 X 300 400\n", sep=WS)

# -- chunked reading (iterator=True, chunksize=N)
case("chunks_types_change", b"A B C\n1 2 x\n3 4 y\n5 x 1\n7 1.5 2\nNA 8 3\n", sep=WS, chunksize=2)
case("chunks_exact", b"A B\n1 2\n3 4\n5 6\n7 8\n", sep=WS, chunksize=2)
case("chunks_bad_line_later", b"A B\n1 2\n3 4\n5 6 7\n", sep=WS, chunksize=2)
case("chunks_header_only", b"A B\n", sep=WS, chunksize=2)
case("chunks_munge", b"SNP A1 A2 P N BETA\nrs1 A G 0.01 100 0.5\nrs2 C T . 200 -1\nrs3 G A 1e-300 300 x\n",
     sep=WS, header=0, usecols=["SNP", "A1", "A2", "P", "N", "BETA"], na_values=[".", "NA"],
     chunksize=2, dtype={"BETA": np.float64})
case("chunks_munge_ok", b"SNP A1 A2 P N BETA\nrs1 A G 0.01 100 0.5\nrs2 C T . 200 -1\nrs3 G A 1e-300 300 2\n",
     sep=WS, header=0, usecols=["SNP", "P", "BETA"], na_values=[".", "NA"],
     chunksize=2, dtype={"BETA": np.float64})

# -- low_memory: internal chunks of buffer_lines rows (2**20 // width, rounded down to a
#    power of two, halved unless exact): a column is inferred per internal chunk
case("lowmem_off", b"A\n1\nx\n", sep=WS, low_memory=False)
gcase("lowmem_narrow_int_then_str", (2, 262150, " ", "1", [(262145, 1, "x")]), sep=WS, usecols=[1])
gcase("lowmem_narrow_int_then_str_off", (2, 262150, " ", "1", [(262145, 1, "x")]), sep=WS, usecols=[1], low_memory=False)
WIDE = [(5, 0, "NA"), (40, 1, "1.5"), (70, 2, "x"), (80, 3, "True"), (10, 4, "True"), (95, 4, "1.5"),
        (0, 5, "9007199254740993"), (1, 5, "12345678901234567"), (2, 5, "123456789012345678901"),
        (90, 5, "0.5"), (3, 6, "18446744073709551615"), (50, 6, "1.5"), (64, 7, "x"), (63, 7, "NA")]
gcase("lowmem_wide", (20000, 100, " ", "{r}", WIDE), sep=WS, usecols=list(range(8)))
gcase("lowmem_wide_off", (20000, 100, " ", "{r}", WIDE), sep=WS, usecols=list(range(8)), low_memory=False)
gcase("lowmem_wide_chunks", (20000, 100, " ", "{r}", WIDE), sep=WS, usecols=list(range(8)), chunksize=50)
gcase("lowmem_wide_names", (20000, 70, " ", "{r}", WIDE), sep=WS, usecols=["c0", "c1", "c2", "c7"])
gcase("lowmem_wide_dtype", (20000, 70, " ", "{r}", WIDE + [(66, 9, "z")]), sep=WS, usecols=["c2", "c8", "c9"],
      dtype={"c8": float, "c9": float})
# with low_memory, the row count of the tokenizer restarts with every piece, and the first
# row of a piece escapes the check of its number of fields: a row with one field too many
# there loses it; one row later it is an error (width 5000: pieces of 128 rows)
gcase("lowmem_extra_field_piece_start", (5000, 130, " ", "1", [(128, 4999, "1 2")]), sep=WS)
gcase("lowmem_extra_field_piece_second", (5000, 130, " ", "1", [(129, 4999, "1 2")]), sep=WS)
gcase("lowmem_extra_field_piece_start_off", (5000, 130, " ", "1", [(128, 4999, "1 2")]), sep=WS, low_memory=False)
# a line that starts with blanks across the 262144-byte read buffer (sep=','): the blanks
# in the earlier buffer are lost
gcase("buffer_boundary_blank_start", (1, 26220, ",", "aaaaaaaaa", [(26214, 0, "   abcdef")]), header=0)
gcase("buffer_boundary_blank_start2", (1, 26220, ",", "aaaaaaaaa", [(26213, 0, "   abcdef")]), header=0)


def read_record(name, data, gen, kw):
    out = ["CASE " + name]
    out.append(gen if gen is not None else "IN " + pct(data))
    opts = dict(kw)
    for k, v in opts.items():
        if k == "sep":
            out.append("OPT sep " + ("ws" if v == WS else pct(v)))
        elif k == "header":
            out.append("OPT header " + ("none" if v is None else str(v)))
        elif k == "names":
            out.append("OPT names " + " ".join(pct(x) for x in v))
        elif k == "usecols":
            if all(isinstance(x, int) for x in v):
                out.append("OPT usecols_pos " + " ".join(str(x) for x in v))
            else:
                out.append("OPT usecols_names " + " ".join(pct(x) for x in v))
        elif k == "na_values":
            v = [v] if isinstance(v, str) else v
            out.append("OPT na_values " + " ".join(pct(x) for x in v))
        elif k == "dtype":
            words = []
            for c, t in v.items():
                words += [pct(c), "str" if t is str else "float"]
            out.append("OPT dtype " + " ".join(words))
        elif k == "chunksize":
            out.append("OPT chunksize %d" % v)
        elif k == "low_memory":
            out.append("OPT low_memory %d" % int(v))
        else:
            raise KeyError(k)
    try:
        if "chunksize" in kw:
            it = pd.read_csv(io.BytesIO(data), iterator=True, **kw)
            for df in it:
                out += frame_lines(df)
        else:
            out += frame_lines(pd.read_csv(io.BytesIO(data), **kw))
    except Exception as e:  # noqa: BLE001 - the class and text are the answer
        out.append("ERR %s %s" % (type(e).__name__, pct(str(e))))
    out.append("END")
    return out


def frame_lines(df):
    out = ["FRAME %d" % len(df.columns)]
    for c in df.columns:
        dt, toks = enc_col(df[c])
        out.append("COL %s %s %d %s" % (pct(str(c)), dt, len(df), " ".join(toks)))
    return out


# ---------------------------------------------------------------------------------------
WRITE = []


def wcase(name, cols, **kw):
    WRITE.append((name, cols, kw))


nan = float("nan")
inf = float("inf")
FLOATS = [0.1, -0.0, 0.0, inf, -inf, nan, 1e16, 1e15, 123456789.123, 1e-5, 0.0001, 2.5, 0.0005, 0.0015,
          -0.0004, 1.0005, 1e300, 5e-324, 1.7976931348623157e308, 3.2e-08, 0.12345678901234568,
          1234.5, -1234.5, 0.9995, 2.675, 1e22, 1e23, 100.0, -1e-300]
wcase("float_repr", [("F", "float64", FLOATS)])
wcase("float_3f", [("F", "float64", FLOATS)], float_format="%.3f")
wcase("mixed_types", [("SNP", "object", ["rs1", "rs2", "rs3"]), ("CHR", "int64", [1, 22, -3]),
                      ("L2", "float64", [1.5, nan, -0.0]), ("B", "bool", [True, False, True])])
wcase("mixed_types_3f", [("SNP", "object", ["rs1", "rs2", "rs3"]), ("CHR", "int64", [1, 22, -3]),
                         ("L2", "float64", [1.5, nan, -0.0]), ("B", "bool", [True, False, True])],
      float_format="%.3f")
wcase("no_header", [("A", "int64", [1, 2]), ("B", "float64", [0.5, 0.25])], header=False)
wcase("columns_subset", [("A", "int64", [1, 2]), ("B", "float64", [0.5, 0.25]), ("C", "object", ["x", "y"])],
      columns=["C", "A"])
wcase("object_mixed", [("O", "object", [1, 1.5, "a", nan, True, False, -0.0, 1e16, 2**63, "", "1.0"])])
wcase("object_mixed_3f", [("O", "object", [1, 1.5, "a", nan, True, 0.123456])], float_format="%.3f")
wcase("quoting_tab", [("A", "object", ["x\ty", 'q"r', "n\nl", "c\rr", " s", "", "plain", "a,b"]),
                      ("B", "int64", [1, 2, 3, 4, 5, 6, 7, 8])])
wcase("quoting_comma", [("A", "object", ["x\ty", 'q"r', "n\nl", "a,b", "", "x"])], sep=",")
wcase("single_col_empty", [("A", "float64", [nan, 1.0, nan])])
wcase("single_col_empty_str", [("A", "object", ["", "x", nan])])
wcase("header_quoting", [("a,b", "int64", [1]), ('c"d', "int64", [2]), ("e\tf", "int64", [3])], sep="\t")
wcase("na_rep", [("A", "float64", [nan, 1.0]), ("B", "object", [nan, "x"]), ("C", "bool", [True, False])],
      na_rep="NA")
wcase("na_rep_3f", [("A", "float64", [nan, 1.0])], na_rep="NA", float_format="%.3f")
wcase("int_extremes", [("A", "int64", [-(2**63), 2**63 - 1, 0])])
wcase("uint", [("A", "uint64", [2**64 - 1, 0])])
wcase("empty_frame", [("A", "float64", []), ("B", "object", [])])
wcase("unicode", [("S", "object", ["é", "中文"])])
rnd = random.Random(7)
wcase("random_floats", [("X", "float64", [rnd.choice([rnd.gauss(0, 1), rnd.uniform(-1e6, 1e6), 10 ** rnd.uniform(-320, 308),
                                                      rnd.random() * 1e-3, round(rnd.uniform(0, 2), 3)]) for _ in range(3000)])])
wcase("random_floats_3f", [("X", "float64", [rnd.choice([rnd.gauss(0, 1), rnd.uniform(-1e6, 1e6), 10 ** rnd.uniform(-20, 20),
                                                         rnd.random() * 1e-3, round(rnd.uniform(0, 2), 4) + 0.0005]) for _ in range(3000)])],
      float_format="%.3f")


def build_frame(cols):
    d = {}
    for n, dt, vals in cols:
        if dt == "object":
            d[n] = pd.Series(np.array(vals, dtype=object), dtype=object)
        else:
            d[n] = pd.Series(np.array(vals, dtype=dt), dtype=dt)
    return pd.DataFrame(d)


def write_record(name, cols, kw):
    out = ["CASE " + name]
    df = build_frame(cols)
    for n, dt, vals in cols:
        _, toks = enc_col(df[n])
        out.append("COL %s %s %d %s" % (pct(n), dt, len(vals), " ".join(toks)))
    opts = {"sep": "\t", "index": False}
    opts.update(kw)
    for k, v in opts.items():
        if k == "index":
            continue
        if k == "columns":
            out.append("OPT columns " + " ".join(pct(x) for x in v))
        elif k == "header":
            out.append("OPT header %d" % int(v))
        else:
            out.append("OPT %s %s" % (k, pct(v)))
    out.append("OUT " + pct(df.to_csv(**opts)))
    out.append("END")
    return out


# ---------------------------------------------------------------------------------------
def float_tokens():
    r = random.Random(20251203)
    t = []
    fixed = ["3.2e-08", "1e-300", "5e-324", "2.5e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
             "4.9406564584124654e-324", "1e-320", "1e-310", "2.2250738585072014e-308",
             "2.2250738585072011e-308", "2.225073858507201e-308", "1.7976931348623157e308",
             "1.7976931348623158e308", "1.7976931348623159e308", "1.8e308", "1e308", "1e309", "1e-308",
             "1e-309", "1e-323", "1e-324", "1e-325", "1e-616", "1e-617", "1e-700", "1e-1000", "0.0512",
             "0.1", "0.2", "0.3", "1.0", "-1.0", "+1.0", "+.5", ".5", "-.5", "5.", "-5.", "+5.", "1e", "1e+",
             "1e-", "1E5", "1e05", "1e+05", "1.e5", ".e5", "e5", ".", "-", "+", "+-1", "--1", "1e5.5",
             "1.2.3", "0x1p3", "0x10", "1_000", "1,5", "inf", "-inf", "+inf", "Infinity", "-Infinity",
             "+Infinity", "INF", "iNf", "infinity", "INFINITY", "-INFINITY", "infinit", "infinityy",
             "nan", "NaN", "NAN", "-nan", "+nan", "1.#INF", "1.#IND", "NA", "N/A", "None", "null",
             "TRUE", "False", "true", "1d5", "1e5x", "00012", "-0", "-0.0", "+0", "0e0", "1e-0", "0e-400",
             "0e400", "0.0e999", "1e99999999999999999", "1e-99999999999999999", "1e999999999", "1e-999999999",
             "1e2147483647", "1e2147483648", "1e4294967296", "1e4294967306", "1e-4294967306",
             "12345678901234567", "123456789012345678", "1234567890123456789", "12345678901234567890",
             "9007199254740993", "9007199254740992", "9007199254740991", "18014398509481985",
             "9223372036854775807", "9223372036854775808", "-9223372036854775808", "-9223372036854775809",
             "18446744073709551615", "18446744073709551616", "0.000000000000000000000000000001",
             "100000000000000000000000000000000000000000000000000", "1" + "0" * 308, "1" + "0" * 309,
             "0." + "0" * 330 + "1", "0." + "0" * 300 + "1", "1" * 400, "1." + "1" * 400,
             " 1.5", "1.5 ", " 1.5 ", "\t2", "2\t", "1 5", "1e 5", "١", "1 ", "1.5e-07",
             "0.30000000000000004", "4.35", "4.345", "2.675", "1.0000000000000002", "0.9999999999999999",
             "123.456e-2", "123456.789e-300", "0.000123456e310", "9.999999999999999e22", "1e22", "1e23",
             "8.98846567431158e307", "4.940656458412e-324", "3e-324", "7e-324", "2.4e-324", "2.5e-324"]
    t += fixed
    # p-values
    for _ in range(12000):
        k = r.randint(1, 6)
        m = r.uniform(1, 10)
        e = r.choice([r.randint(1, 20), r.randint(1, 330)])
        t.append("%.*fe-%02d" % (k - 1, m, e))
    for _ in range(4000):
        t.append(repr(r.random() ** r.randint(1, 40)))
    for _ in range(3000):
        t.append("%.4g" % (r.random() * 10 ** -r.randint(0, 300)))
    # betas, z-scores, standard errors
    for _ in range(8000):
        x = r.gauss(0, 0.05)
        t.append(r.choice([repr(x), "%.6f" % x, "%.4f" % x, "%.5g" % x, "%.3e" % x, "%.17g" % x, "%.20f" % x]))
    # odds ratios
    for _ in range(4000):
        x = 1 + r.gauss(0, 0.1)
        t.append(r.choice(["%.4f" % x, "%.3f" % x, repr(x), "%.2f" % x]))
    # many digits
    for _ in range(6000):
        nd = r.randint(15, 45)
        ip = r.randint(0, nd)
        digits = "".join(r.choice("0123456789") for _ in range(nd))
        s = digits[:ip] + "." + digits[ip:]
        if r.random() < 0.5:
            s += "e%+d" % r.randint(-320, 310)
        if r.random() < 0.3:
            s = r.choice("+-") + s
        t.append(s)
    # integers of every size
    for _ in range(4000):
        nd = r.randint(1, 25)
        s = str(r.randint(10 ** (nd - 1), 10 ** nd - 1))
        t.append(r.choice(["", "-", "+"]) + s)
    # exponents near the limits
    for _ in range(4000):
        e = r.choice([r.randint(300, 310), r.randint(-330, -300), r.randint(-620, -600)])
        t.append("%s%se%d" % (r.choice(["1", "9.99", "4.9406564584124654", "2.2250738585072014", "1.7976931348623157", "123", "0.001"]),
                               "", e))
    # random shapes, including garbage
    alphabet = "0123456789.eE+-"
    for _ in range(6000):
        t.append("".join(r.choice(alphabet) for _ in range(r.randint(1, 8))))
    # sums of short decimals as a writer would print them
    for _ in range(3000):
        t.append(str(round(r.uniform(-100, 100), r.randint(0, 8))))
    out = []
    for s in t:
        if s.strip() == "" or any(ch in s for ch in ',"\n\r'):
            continue
        out.append(s)
    return out


def float_record(tok):
    b = tok.encode("utf-8")
    df = pd.read_csv(io.BytesIO(b"0.5\n" + b + b"\n"), header=None)
    s = df[0]
    if str(s.dtype) == "float64":
        a = fhex(s.iloc[1])
    else:
        a = "!"
    df = pd.read_csv(io.BytesIO(b + b"\n"), header=None)
    dt, toks = enc_col(df[0])
    return "%s %s %s %s" % (pct(b), a, dt, toks[0])


def main():
    outdir = sys.argv[1]
    lines = []
    for name, data, gen, kw in READ:
        lines += read_record(name, data, gen, kw)
    with open(outdir + "/io_read.txt", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    lines = []
    for name, cols, kw in WRITE:
        lines += write_record(name, cols, kw)
    with open(outdir + "/io_write.txt", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    toks = float_tokens()
    with open(outdir + "/io_floats.txt", "w", newline="\n") as f:
        for tok in toks:
            f.write(float_record(tok) + "\n")


if __name__ == "__main__":
    main()
