// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_rstats::serialize against R 4.5.2 (tests/fixtures/serialize_gen.R).
use fast_rstats::serialize::*;
use std::path::PathBuf;

fn fx(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn first_difference(a: &[u8], b: &[u8]) -> String {
    let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
    format!("lengths {} and {}, first difference at byte {i}: {:02x?} | {:02x?}", a.len(), b.len(), &a[i.saturating_sub(8)..(i + 8).min(a.len())], &b[i.saturating_sub(8)..(i + 8).min(b.len())])
}

/// The object `model` of serialize_gen.R, built from nothing.
fn model() -> Robj {
    let mut x = Robj::matrix(vec![1.0, 1.0, 1.0, 0.5, -2.0, 3.25], 3, 2);
    x.set_attr("dimnames", Robj::new(Value::List(vec![Robj::strs(&["1", "2", "3"]), Robj::strs(&["minus1", "x1"])])));
    x.set_attr("assign", Robj::int(vec![0, 1]));
    let obj = Robj::named_list(vec![
        ("V", Robj::real(vec![0.25, 0.125])),
        ("S_a", Robj::real(vec![0.5, -1.0]).with_attr("names", Robj::strs(&["minus1", "x1"]))),
    ])
    .with_attr("class", Robj::strs(&["SA_NULL"]));
    let empty = Robj::named_list(vec![]).with_attr("row.names", Robj::int(vec![])).with_attr("class", Robj::strs(&["data.frame"]));
    Robj::named_list(vec![
        ("theta", Robj::real(vec![1.0, 0.30859375])),
        ("coefficients", Robj::matrix(vec![-2.5], 1, 1)),
        ("converged", Robj::lgl(vec![true])),
        ("sampleID", Robj::strs(&["1a1", "1a2", "s\u{e9}"])),
        ("X", x),
        ("traitType", Robj::strs(&["binary"])),
        ("LOCO", Robj::lgl(vec![false])),
        ("obj", obj),
        ("nothing", Robj::null()),
        ("na", Robj::real(vec![NA_REAL, f64::NAN, f64::INFINITY, -0.0])),
        ("ints", Robj::int(vec![3, NA_INT, -7])),
        ("lg", Robj::new(Value::Lgl(vec![1, NA_INT, 0]))),
        ("chr_na", Robj::new(Value::Str(vec![Rstring::new("a"), Rstring::na()]))),
        ("empty", empty),
    ])
}

#[test]
fn every_object_is_written_back_as_r_wrote_it() {
    for name in ["model", "seq", "wrapped", "frame", "rownames", "nested", "long_names", "empty", "random"] {
        let bytes = fx(&format!("serialize_{name}.bin"));
        let (h, o) = read(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(h, Header::r452(), "{name}: header");
        let back = write(&h, &o);
        assert!(back == bytes, "{name}: {}", first_difference(&back, &bytes));
    }
}

#[test]
fn an_object_built_from_nothing_is_the_stream_of_r() {
    let bytes = fx("serialize_model.bin");
    let ours = write(&Header::r452(), &model());
    // R's NaN from the literal NaN has another payload than Rust's: compare after reading
    let (_, theirs) = read(&bytes).unwrap();
    let mut m = model();
    if let (Value::List(a), Value::List(b)) = (&mut m.value, &theirs.value) {
        // take R's bits for the vector that holds NaN
        a[9] = b[9].clone();
    }
    let ours2 = write(&Header::r452(), &m);
    assert!(ours2 == bytes, "{}", first_difference(&ours2, &bytes));
    assert_eq!(ours.len(), bytes.len());
}

#[test]
fn what_is_read_is_what_r_saved() {
    let (_, o) = read(&fx("serialize_model.bin")).unwrap();
    assert_eq!(o.names()[..3], ["theta", "coefficients", "converged"]);
    assert_eq!(o.get("theta").unwrap().as_real().unwrap(), &[1.0, 0.30859375]);
    assert_eq!(o.get("X").unwrap().dim(), Some((3, 2)));
    assert_eq!(o.get("sampleID").unwrap().as_strs().unwrap()[2].as_str(), Some("s\u{e9}"));
    assert_eq!(o.get("ints").unwrap().as_int().unwrap(), &[3, NA_INT, -7]);
    assert!(o.get("na").unwrap().as_real().unwrap()[0].to_bits() == NA_REAL.to_bits());
    assert_eq!(o.get("obj").unwrap().attr("class").unwrap().as_strs().unwrap()[0].as_str(), Some("SA_NULL"));
    let (_, s) = read(&fx("serialize_seq.bin")).unwrap();
    assert_eq!(s.get("a").unwrap().as_int().unwrap(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    assert_eq!(s.get("b").unwrap().as_int().unwrap().len(), 100000);
    assert_eq!(s.get("c").unwrap().as_int().unwrap(), &[5, 4, 3, 2]);
    let (_, w) = read(&fx("serialize_wrapped.bin")).unwrap();
    assert_eq!(w.get("sorted").unwrap().as_real().unwrap(), &[1.0, 2.0, 3.5]);
}

#[test]
fn files_of_save_and_save_rds() {
    let rda = fx("serialize_model.rda");
    let (h, objs) = read_rda(&rda).unwrap();
    assert_eq!(objs.len(), 1);
    assert_eq!(objs[0].0, "modglmm");
    assert!(rda_stream(&h, &objs) == gunzip(&rda).unwrap(), "the stream of save() is not written back");
    let (_, again) = read_rda(&write_rda(&h, &objs)).unwrap();
    assert!(rda_stream(&h, &again) == rda_stream(&h, &objs));
    let (h2, o) = read_rds(&fx("serialize_model.rds")).unwrap();
    assert!(write(&h2, &o) == gunzip(&fx("serialize_model.rds")).unwrap());
    let (_, two) = read_rda(&fx("serialize_two.rda")).unwrap();
    assert_eq!(two.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["two", "three"]);
    let two_rda = fx("serialize_two.rda");
    assert!(rda_stream(&Header::r452(), &two) == gunzip(&two_rda).unwrap());
    assert!(read(b"nonsense").is_err());
    assert!(read(&fx("serialize_model.bin")[..40]).is_err());
}
