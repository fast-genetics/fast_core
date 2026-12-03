// fast_numpy::text against Python 3.13 and NumPy 2.4.3 (tests/fixtures/text_gen.py).
mod common;
use common::*;
use fast_numpy::text::*;

#[test]
fn scalars() {
    let (mut n, mut bad) = (0, Vec::new());
    for line in fixture("text_scalars.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let x = unhex(f[0]);
        n += 1;
        let mut chk = |what: &str, got: String, want: &str| if got != want { bad.push(format!("{what}({}): '{got}' against '{want}'", f[1])); };
        chk("repr", repr_float(x), f[1]);
        chk("%.3f", fixed(x, 3), f[2]);
        chk("%.4f", fixed(x, 4), f[3]);
        chk("%.6f", fixed(x, 6), f[4]);
        chk("%.18e", exponential(x, 18), f[5]);
        chk("%.2e", exponential(x, 2), f[6]);
        chk("np.round 2", format!("{:?}", np_round(x, 2).to_bits()), &format!("{:?}", unhex(f[7]).to_bits()));
        chk("np.round 3", format!("{:?}", np_round(x, 3).to_bits()), &format!("{:?}", unhex(f[8]).to_bits()));
        if x.is_finite() { chk("round 3", format!("{:?}", py_round(x, 3).to_bits()), &format!("{:?}", unhex(f[9]).to_bits())); }
        chk("str(matrix)", array2string_2d(&[vec![x]], 4, 1000), f[10]);
        chk("str(float64)", repr_float(x), f[11]);
    }
    for b in bad.iter().take(30) { eprintln!("{b}"); }
    assert!(bad.is_empty(), "{} of the checks on {n} numbers differ", bad.len());
    eprintln!("text of {n} numbers identical to Python and NumPy");
}

#[test]
fn arrays() {
    let text = fixture("text_arrays.txt");
    let lines: Vec<&str> = text.lines().collect();
    let (mut i, mut n, mut bad) = (0, 0, Vec::new());
    while i < lines.len() {
        let h: Vec<&str> = lines[i].split(' ').collect();
        let (r, c): (usize, usize) = (h[1].parse().unwrap(), h[2].parse().unwrap());
        let v = unhex_list(lines[i + 1]);
        let k: usize = lines[i + 2].parse().unwrap();
        let want = lines[i + 3..i + 3 + k].join("\n");
        let rows: Vec<Vec<f64>> = (0..r).map(|a| v[a * c..(a + 1) * c].to_vec()).collect();
        let got = array2string_2d(&rows, 4, 1000);
        if got != want { bad.push(format!("array {r}x{c} (case {n}):\n got  {}\n want {}", &got[..got.len().min(300)], &want[..want.len().min(300)])); }
        n += 1;
        i += 3 + k;
    }
    for b in bad.iter().take(12) { eprintln!("{b}"); }
    assert!(bad.is_empty(), "{} of {n} arrays differ", bad.len());
    eprintln!("text of {n} arrays identical to NumPy");
}
