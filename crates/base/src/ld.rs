// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The loops of `long double` arithmetic that R runs over a vector of doubles: the sum, the
//! sum of the differences to a long double, the running sum stored as doubles, and the
//! product, each returning the 80-bit result. On x86-64 outside Windows they run on the x87
//! unit itself, with its control word set to 64-bit precision and rounding to nearest for the
//! loop (taken from susie_fast's src/ld80.rs, commit 824f2cb); everywhere else, and in
//! `portable`, the same arithmetic in integers (`F80`). The two give the same bits; the x87
//! loop is about 20 times faster. Windows starts a process with the x87 unit at 53 bits, which
//! the loop would set and restore, but its calling convention is not worth a second assembly.
use crate::f80::F80;

/// Σ x, from zero, in long double.
pub fn sum(x: &[f64]) -> F80 { pick!(sum(x)) }
/// Σ (x − s), each difference and the sum in long double.
pub fn sum_minus(x: &[f64], s: F80) -> F80 { pick!(sum_minus(x, s)) }
/// The running sum in long double, each partial sum stored in `out` as a double; returns the
/// last partial sum in long double.
pub fn cumsum(x: &[f64], out: &mut [f64]) -> F80 { pick!(cumsum(x, out)) }
/// Π x, from one, in long double (within the range of the 80-bit format).
pub fn prod(x: &[f64]) -> F80 { pick!(prod(x)) }

macro_rules! pick {
    ($name:ident($($arg:expr),*)) => {{
        #[cfg(all(target_arch = "x86_64", not(windows)))]
        { x87::$name($($arg),*) }
        #[cfg(not(all(target_arch = "x86_64", not(windows))))]
        { portable::$name($($arg),*) }
    }};
}
use pick;

/// The loops in integer arithmetic (`F80`), on every platform.
pub mod portable {
    use crate::f80::F80;
    pub fn sum(x: &[f64]) -> F80 { x.iter().fold(F80::ZERO, |s, &v| s.add(F80::from_f64(v))) }
    pub fn sum_minus(x: &[f64], s: F80) -> F80 { x.iter().fold(F80::ZERO, |t, &v| t.add(F80::from_f64(v).sub(s))) }
    pub fn cumsum(x: &[f64], out: &mut [f64]) -> F80 {
        assert_eq!(x.len(), out.len());
        let mut s = F80::ZERO;
        for (o, &v) in out.iter_mut().zip(x) { s = s.add(F80::from_f64(v)); *o = s.to_f64(); }
        s
    }
    pub fn prod(x: &[f64]) -> F80 { x.iter().fold(F80::from_f64(1.0), |s, &v| s.mul_x87(F80::from_f64(v))) }
}

/// The loops on the x87 unit.
#[cfg(all(target_arch = "x86_64", not(windows)))]
pub mod x87 {
    use crate::f80::F80;
    use std::arch::asm;

    /// An 80-bit value as the x87 unit stores it (`fstp tbyte`), padded to 16 bytes.
    #[repr(C, align(16))]
    struct Ld([u8; 16]);
    impl Ld {
        fn new() -> Ld { Ld([0; 16]) }
        fn of(v: F80) -> Ld { let (m, se) = v.to_x87(); let mut b = [0u8; 16]; b[..8].copy_from_slice(&m.to_le_bytes()); b[8..10].copy_from_slice(&se.to_le_bytes()); Ld(b) }
        fn get(&self) -> F80 { F80::from_x87(u64::from_le_bytes(self.0[..8].try_into().unwrap()), u16::from_le_bytes([self.0[8], self.0[9]])) }
    }
    /// The control word for the loops: every exception masked, 64-bit precision, to nearest.
    const CW: u16 = 0x037f;

    macro_rules! x87 {
        ($($body:tt)*) => {
            asm!($($body)*,
                out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                options(nostack))
        };
    }

    pub fn sum(x: &[f64]) -> F80 {
        if x.is_empty() { return F80::ZERO; }
        let mut out = Ld::new();
        let (mut saved, cw) = (0u16, CW);
        // SAFETY: reads x.len() doubles from x and writes 10 bytes to out; the control word is restored.
        unsafe {
            x87!(
                "fnstcw word ptr [{sv}]",
                "fldcw word ptr [{cw}]",
                "fldz",
                "2:",
                "fadd qword ptr [{p}]",
                "add {p}, 8",
                "dec {n}",
                "jnz 2b",
                "fstp tbyte ptr [{o}]",
                "fldcw word ptr [{sv}]",
                p = inout(reg) x.as_ptr() => _,
                n = inout(reg) x.len() => _,
                o = in(reg) out.0.as_mut_ptr(),
                sv = in(reg) &mut saved as *mut u16,
                cw = in(reg) &cw as *const u16
            );
        }
        out.get()
    }

    pub fn sum_minus(x: &[f64], s: F80) -> F80 {
        if x.is_empty() { return F80::ZERO; }
        let sv_in = Ld::of(s);
        let mut out = Ld::new();
        let (mut saved, cw) = (0u16, CW);
        // SAFETY: as in `sum`; s is read as 10 bytes.
        unsafe {
            x87!(
                "fnstcw word ptr [{sv}]",
                "fldcw word ptr [{cw}]",
                "fld tbyte ptr [{s}]",
                "fldz",
                "2:",
                "fld qword ptr [{p}]",
                "fsub st(0), st(2)",
                "faddp st(1), st(0)",
                "add {p}, 8",
                "dec {n}",
                "jnz 2b",
                "fstp tbyte ptr [{o}]",
                "fstp st(0)",
                "fldcw word ptr [{sv}]",
                p = inout(reg) x.as_ptr() => _,
                n = inout(reg) x.len() => _,
                s = in(reg) sv_in.0.as_ptr(),
                o = in(reg) out.0.as_mut_ptr(),
                sv = in(reg) &mut saved as *mut u16,
                cw = in(reg) &cw as *const u16
            );
        }
        out.get()
    }

    pub fn cumsum(x: &[f64], dst: &mut [f64]) -> F80 {
        assert_eq!(x.len(), dst.len());
        if x.is_empty() { return F80::ZERO; }
        let mut out = Ld::new();
        let (mut saved, cw) = (0u16, CW);
        // SAFETY: reads x.len() doubles from x and writes as many to dst, and 10 bytes to out.
        unsafe {
            x87!(
                "fnstcw word ptr [{sv}]",
                "fldcw word ptr [{cw}]",
                "fldz",
                "2:",
                "fadd qword ptr [{p}]",
                "fst qword ptr [{d}]",
                "add {p}, 8",
                "add {d}, 8",
                "dec {n}",
                "jnz 2b",
                "fstp tbyte ptr [{o}]",
                "fldcw word ptr [{sv}]",
                p = inout(reg) x.as_ptr() => _,
                d = inout(reg) dst.as_mut_ptr() => _,
                n = inout(reg) x.len() => _,
                o = in(reg) out.0.as_mut_ptr(),
                sv = in(reg) &mut saved as *mut u16,
                cw = in(reg) &cw as *const u16
            );
        }
        out.get()
    }

    pub fn prod(x: &[f64]) -> F80 {
        if x.is_empty() { return F80::from_f64(1.0); }
        let mut out = Ld::new();
        let (mut saved, cw) = (0u16, CW);
        // SAFETY: as in `sum`.
        unsafe {
            x87!(
                "fnstcw word ptr [{sv}]",
                "fldcw word ptr [{cw}]",
                "fld1",
                "2:",
                "fmul qword ptr [{p}]",
                "add {p}, 8",
                "dec {n}",
                "jnz 2b",
                "fstp tbyte ptr [{o}]",
                "fldcw word ptr [{sv}]",
                p = inout(reg) x.as_ptr() => _,
                n = inout(reg) x.len() => _,
                o = in(reg) out.0.as_mut_ptr(),
                sv = in(reg) &mut saved as *mut u16,
                cw = in(reg) &cw as *const u16
            );
        }
        out.get()
    }
}
