// crates/rstats/src/text.rs against R 4.3.3 (tests/fixtures/text_*.txt, made by text_gen.R), and
// merge_rows_with_repeats against R 4.5.2 (text_merge_dup.txt, made by text_merge_dup_gen.R),
// as_numeric against R 4.5.2 (text_as_numeric.tsv, made by text_as_numeric_gen.R).
use fast_rstats::text::{collate, format_real, merge_rows, merge_rows_with_repeats, order_chr, Key};
fn lines(f: &str) -> Vec<String> {
    std::fs::read_to_string(format!("{}/tests/fixtures/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap().lines().map(|s| s.to_string()).collect()
}
fn hex(s: &str) -> f64 {
    match s { "NA" | "NaN" => return f64::NAN, "Inf" => return f64::INFINITY, "-Inf" => return f64::NEG_INFINITY, _ => {} }
    let (neg, s) = match s.strip_prefix('-') { Some(r) => (true, r), None => (false, s) };
    let (m, e) = s.strip_prefix("0x").unwrap().split_once('p').unwrap();
    let (int, frac) = m.split_once('.').unwrap_or((m, ""));
    let mut v = u64::from_str_radix(int, 16).unwrap() as f64;
    for (i, c) in frac.chars().enumerate() { v += c.to_digit(16).unwrap() as f64 * 16f64.powi(-(i as i32 + 1)); }
    let x = v * 2f64.powi(e.parse::<i32>().unwrap().max(-1022)) * 2f64.powi((e.parse::<i32>().unwrap() + 1022).min(0));
    if neg { -x } else { x }
}

#[test]
fn order_of_names() {
    let x = lines("text_names.txt");
    let want: Vec<usize> = lines("text_names_order.txt").iter().map(|s| s.parse::<usize>().unwrap() - 1).collect();
    assert_eq!(x.len(), 11779);
    let got = order_chr(&x).unwrap();
    let bad = got.iter().zip(&want).position(|(a, b)| a != b);
    assert!(bad.is_none(), "first difference at place {bad:?}: {:?} against R's {:?}", bad.map(|i| &x[got[i]]), bad.map(|i| &x[want[i]]));
    let mut by_cmp: Vec<usize> = (0..x.len()).collect();
    by_cmp.sort_by(|&a, &b| collate(&x[a], &x[b]));
    assert_eq!(by_cmp, want, "collate and sort_key disagree");
}

#[test]
fn numbers_as_text() {
    let (mut n, mut bad) = (0, Vec::new());
    for l in lines("text_numbers.tsv") {
        let f: Vec<&str> = l.split('\t').collect();
        let x = if f[0] == "NA" { fast_base::NA_REAL } else { hex(f[0]) };
        for (digits, want) in [(15, f[1]), (5, f[2]), (7, f[3])] {
            n += 1;
            let got = if digits == 15 { fast_rstats::text::as_character(x) } else { format_real(x, digits) };
            if got != want && bad.len() < 10 { bad.push(format!("{} with {digits} digits: {got} against R's {want}", f[0])); }
            else if got != want { bad.push(String::new()); }
        }
    }
    assert_eq!(n, 3 * 41842);
    assert!(bad.is_empty(), "{} of {n} differ: {:?}", bad.len(), &bad[..bad.len().min(10)]);
}

#[test]
fn rows_of_merge() {
    let l = lines("text_merge.txt");
    let starts: Vec<usize> = (0..l.len()).filter(|&i| l[i].starts_with("CASE\t")).collect();
    assert_eq!(starts.len(), 60);
    for (c, &from) in starts.iter().enumerate() {
        let to = starts.get(c + 1).copied().unwrap_or(l.len());
        // the values of a line of this case: everything after its tag (an empty list is one empty field)
        let field = |tag: &str| -> Option<Vec<String>> {
            l[from + 1..to].iter().find(|s| s.split('\t').next() == Some(tag)).map(|s| s.split('\t').skip(1).map(|v| v.to_string()).collect())
        };
        let (a, b) = (field("A.snp").unwrap(), field("B.snp").unwrap());
        let position = |tag: &str| field(tag).map(|v| (v[0] == "integer", v[1..].iter().map(|s| hex(s)).collect::<Vec<f64>>()));
        let (pa, pb) = (position("A.position"), position("B.position"));
        let ints = |p: &Option<(bool, Vec<f64>)>| p.as_ref().map(|p| p.1.iter().map(|&x| x as i32).collect::<Vec<i32>>()).unwrap_or_default();
        let (ia, ib) = (ints(&pa), ints(&pb));
        let (mut kx, mut ky): (Vec<Key>, Vec<Key>) = (vec![Key::Chr(&a)], vec![Key::Chr(&b)]);
        if let (Some(p), Some(q)) = (&pa, &pb) {
            kx.push(if p.0 { Key::Int(&ia) } else { Key::Dbl(&p.1) });
            ky.push(if q.0 { Key::Int(&ib) } else { Key::Dbl(&q.1) });
        }
        let (gx, gy) = merge_rows(&kx, &ky, true).unwrap();
        let want = |tag: &str| field(tag).unwrap().iter().filter(|s| !s.is_empty()).map(|s| s.parse::<usize>().unwrap() - 1).collect::<Vec<usize>>();
        assert_eq!(gx, want("A.rows"), "{}: rows of the first table", l[from]);
        assert_eq!(gy, want("B.rows"), "{}: rows of the second table", l[from]);
    }
}

/// merge() by one character column with repeated keys and NA, R 4.5.2 (text_merge_dup.txt,
/// made by text_merge_dup_gen.R in the image of SAIGE 1.5.3): the rows of merge(sort = FALSE)
/// in their order, and, sorted stably by the row of the first table, those of merge() then
/// order() of that row.
#[test]
fn rows_of_merge_with_repeats() {
    let l = lines("text_merge_dup.txt");
    let starts: Vec<usize> = (0..l.len()).filter(|&i| l[i].starts_with("CASE\t")).collect();
    assert_eq!(starts.len(), 400);
    let (mut long, mut pairs) = (0, 0);
    for (c, &from) in starts.iter().enumerate() {
        let to = starts.get(c + 1).copied().unwrap_or(l.len());
        let field = |tag: &str| -> Vec<String> {
            let s = l[from + 1..to].iter().find(|s| s.split('\t').next() == Some(tag)).unwrap_or_else(|| panic!("{}: no {tag}", l[from]));
            s.split('\t').skip(1).map(|v| v.to_string()).collect()
        };
        let (a, b) = (field("X"), field("Y"));
        let key = |v: &[String]| -> Vec<Option<String>> { v.iter().map(|s| if s == "\\N" { None } else { Some(s.clone()) }).collect() };
        let (ka, kb) = (key(&a), key(&b));
        let (ra, rb): (Vec<Option<&str>>, Vec<Option<&str>>) = (ka.iter().map(|k| k.as_deref()).collect(), kb.iter().map(|k| k.as_deref()).collect());
        let (gx, gy) = merge_rows_with_repeats(&ra, &rb);
        let want = |tag: &str| field(tag).iter().filter(|s| !s.is_empty()).map(|s| s.parse::<usize>().unwrap() - 1).collect::<Vec<usize>>();
        assert_eq!(gx, want("X.rows"), "{}: rows of the first table", l[from]);
        assert_eq!(gy, want("Y.rows"), "{}: rows of the second table", l[from]);
        let mut o: Vec<usize> = (0..gx.len()).collect();
        o.sort_by_key(|&k| gx[k]);
        assert_eq!(o.iter().map(|&k| gx[k]).collect::<Vec<_>>(), want("X.saige"), "{}: SAIGE's order, first table", l[from]);
        assert_eq!(o.iter().map(|&k| gy[k]).collect::<Vec<_>>(), want("Y.saige"), "{}: SAIGE's order, second table", l[from]);
        if a.len() >= 9 { long += 1; }
        pairs += gx.len();
    }
    eprintln!("{} cases ({long} with 9 or more keys in the first table), {pairs} pairs", starts.len());
}

#[test]
fn as_numeric_() {
    let (mut n, mut bad) = (0usize, Vec::new());
    for l in lines("text_as_numeric.tsv") {
        let f: Vec<&str> = l.split('\t').collect();
        let bytes: Vec<u8> = (0..f[0].len() / 2).map(|i| u8::from_str_radix(&f[0][2 * i..2 * i + 2], 16).unwrap()).collect();
        let want = (u64::from_str_radix(f[1], 16).unwrap(), f[2] == "W");
        let got = fast_rstats::text::as_numeric(&bytes).map(|(v, w)| (v.to_bits(), w));
        n += 1;
        if got != Some(want) && bad.len() < 10 { bad.push(format!("{:?}: R {:016x} {}, port {got:x?}", String::from_utf8_lossy(&bytes), want.0, want.1)); }
    }
    eprintln!("as_numeric: {n} lines");
    assert!(n > 3000);
    assert!(bad.is_empty(), "{bad:#?}");
    assert_eq!(fast_rstats::text::as_numeric("1\u{a0}".as_bytes()), None);
}
