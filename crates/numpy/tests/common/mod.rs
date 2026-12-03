// Helpers of the tests: Python's float.hex() back to a double, with every bit.
#![allow(dead_code)]
pub fn unhex(s: &str) -> f64 {
    match s { "nan" => return f64::NAN, "-nan" => return -f64::NAN, "inf" => return f64::INFINITY, "-inf" => return f64::NEG_INFINITY, _ => {} }
    let (neg, t) = match s.strip_prefix('-') { Some(t) => (true, t), None => (false, s) };
    let t = t.strip_prefix("0x").unwrap_or_else(|| panic!("not a hexadecimal double: {s}"));
    let (mant, exp) = t.split_once('p').unwrap();
    let exp: i64 = exp.parse().unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let mut m: u64 = u64::from_str_radix(int, 16).unwrap();
    let mut e = exp;
    for c in frac.chars() { m = m * 16 + c.to_digit(16).unwrap() as u64; e -= 4; }
    // m * 2^e, exactly: m has at most 53 significant bits
    let mut x = m as f64;
    while e > 0 { let k = e.min(1000); x *= 2f64.powi(k as i32); e -= k; }
    while e < 0 { let k = (-e).min(1000); x /= 2f64.powi(k as i32); e += k; }
    if neg { -x } else { x }
}
pub fn unhex_list(s: &str) -> Vec<f64> { s.split_whitespace().map(unhex).collect() }
pub fn same(a: f64, b: f64) -> bool { a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) }
pub fn fixture(name: &str) -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}
