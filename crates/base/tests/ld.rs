// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The long double loops on the x87 unit against the same arithmetic in integers (`F80`): the
//! same 80 bits for sums, sums of differences, running sums and products of vectors with NA,
//! NaN, infinities, zeros and numbers of every size. On a platform without the x87 loops only
//! the portable ones run and this compares them with themselves.
use fast_base::f80::F80;
use fast_base::ld;

const NA: f64 = f64::from_bits(0x7ff0_0000_0000_07a2);
struct R(u64);
impl R {
    fn n(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn u(&mut self) -> f64 { (self.n() >> 11) as f64 / 9007199254740992.0 }
    fn val(&mut self, special: bool, big: bool) -> f64 {
        if special && self.n() % 40 == 0 { return [NA, f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, f64::from_bits(0x7ff4_0000_0000_0001)][(self.n() % 8) as usize]; }
        match self.n() % 5 {
            0 => (self.u() - 0.5) * 10f64.powi((self.n() % 40) as i32 - 20),
            1 => f64::from_bits((self.n() & 0x800f_ffff_ffff_ffff) | ((self.n() % 2046 + 1) << 52)),
            2 if big => if self.n() % 2 == 0 { 1e300 * (1.0 + self.u()) } else { 1e-300 * (1.0 + self.u()) },
            3 => f64::from_bits(self.n() & 0x800f_ffff_ffff_ffff),        // subnormal
            _ => ((self.n() % 2001) as f64 - 1000.0) * 0.1,
        }
    }
}
fn same(a: F80, b: F80) -> bool { a.to_x87() == b.to_x87() }

#[test]
fn x87_loops_equal_the_portable_ones() {
    let mut r = R(0x2545_F491_4F6C_DD1D);
    let (mut n, mut bad) = (0, 0);
    for case in 0..300_000 {
        let len = (r.n() % 70) as usize;
        let (special, big) = (case % 3 != 0, case % 5 == 0);
        let x: Vec<f64> = (0..len).map(|_| r.val(special, big)).collect();
        let s = F80::from_f64(r.val(false, false)).add(F80::from_f64(r.val(false, false) * 1e-17));
        let (mut o1, mut o2) = (vec![0.0; len], vec![0.0; len]);
        let checks = [
            ("sum", same(ld::sum(&x), ld::portable::sum(&x))),
            ("sum_minus", same(ld::sum_minus(&x, s), ld::portable::sum_minus(&x, s))),
            ("cumsum", same(ld::cumsum(&x, &mut o1), ld::portable::cumsum(&x, &mut o2)) && o1.iter().zip(&o2).all(|(a, b)| a.to_bits() == b.to_bits())),
            ("prod", same(ld::prod(&x), ld::portable::prod(&x))),
        ];
        for (name, ok) in checks {
            n += 1;
            if !ok { bad += 1; if bad <= 10 { eprintln!("{name} differs on {:?}", x.iter().map(|v| format!("{:016x}", v.to_bits())).collect::<Vec<_>>()); } }
        }
    }
    assert_eq!(bad, 0, "{bad} of {n} loops differ between the x87 unit and F80");
}
