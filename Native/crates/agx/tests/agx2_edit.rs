//! Fixed-length edits are checked against independent reference patches, not just self-round-trips.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod support;

use agx::isa::agx2_edit::Encoding;

fn bytes(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2));
    hex.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).expect("ASCII"), 16).expect("hex byte"))
        .collect()
}

#[test]
fn every_distinct_corpus_word_and_all_its_fields_round_trip_without_losing_unnamed_bits() {
    let words = support::words("g14s");
    for hex in words.keys() {
        let original = bytes(hex);
        let encoding = Encoding::from_bytes(&original).expect("recognised corpus word");
        assert_eq!(encoding.to_bytes(), original);
        let assignments: Vec<_> = encoding
            .descriptor()
            .merged
            .iter()
            .map(|field| (field.name, encoding.field(field.name).expect("declared field")))
            .collect();
        assert_eq!(encoding.with_fields(&assignments).expect("identity edit").to_bytes(), original, "{hex}");
    }
    assert_eq!(words.len(), 17_692);
}

#[test]
fn fixed_length_edits_match_the_reference_encoder_for_every_value_of_each_tested_float_field() {
    let golden = std::fs::read_to_string(support::corpus("g14s").join("edits.tsv")).expect("reference patches");
    let mut count = 0;
    for line in golden.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 4);
        let encoding = Encoding::from_bytes(&bytes(fields[0])).expect("original");
        let value = fields[2].parse().expect("field value");
        let edited = encoding.with_fields(&[(fields[1], value)]);
        let assignments: Vec<_> = encoding
            .descriptor()
            .merged
            .iter()
            .map(|field| {
                let value = if field.name == fields[1] { value } else { encoding.field(field.name).expect("field") };
                (field.name, value)
            })
            .collect();
        let assembled = Encoding::from_fields(encoding.descriptor().class, bytes(fields[0]).len(), &assignments);
        if fields[3] == "refused" {
            assert!(assembled.is_err(), "from fields: {line}");
            assert!(edited.is_err(), "{line}");
        } else {
            assert_eq!(support::hex(&edited.expect(line).to_bytes()), fields[3], "{line}");
            assert_eq!(support::hex(&assembled.expect(line).to_bytes()), fields[3], "from fields: {line}");
        }
        count += 1;
    }
    assert_eq!(count, 10_760, "reference patch coverage changed");
}

#[test]
fn edits_refuse_overflow_duplicates_growth_and_invalid_instruction_boundaries() {
    let original = bytes("2a81c0820300");
    let encoding = Encoding::from_bytes(&original).expect("fadd32");
    assert_eq!(encoding.field("B"), Some(0x38));
    assert_eq!(encoding.with_fields(&[("B", 0x48)]).expect("3.0 immediate").to_bytes(), bytes("2a81c0820001"));
    assert!(encoding.with_fields(&[("B", 256)]).is_err());
    assert!(encoding.with_fields(&[("Bm", 4)]).is_err());
    assert!(encoding.with_fields(&[("missing", 0)]).is_err());
    assert!(encoding.with_fields(&[("B", 1), ("B", 2)]).is_err());
    assert!(encoding.with_fields(&[("B", u128::MAX)]).is_err());
    assert_eq!(encoding.to_bytes(), original, "failed edits never mutate the original");
    assert!(Encoding::from_fields("missing", 6, &[]).is_err());
    assert!(Encoding::from_fields(encoding.descriptor().class, 5, &[]).is_err());
    assert!(Encoding::from_fields(encoding.descriptor().class, 6, &[]).is_err());
    let short = Encoding::from_bytes(&bytes("2a01c002")).expect("short fadd32");
    assert!(short.with_fields(&[("B", 0x48)]).is_err(), "a short instruction cannot gain extension bits");
    assert!(short.with_fields(&[("Bt", 1)]).is_err(), "bits past the end cannot be silently dropped");
    let remainder = Encoding::from_bytes(&bytes("2a81c08203c0")).expect("unnamed high bits");
    let edited = remainder.with_fields(&[("B", 0x48)]).expect("preserve unnamed bits");
    assert_eq!(edited.to_bytes(), bytes("2a81c08200c1"));
    for end in 0..original.len() {
        assert!(Encoding::from_bytes(&original[..end]).is_err());
    }
    let mut extra = original;
    extra.push(0);
    assert!(Encoding::from_bytes(&extra).is_err());
}

#[test]
fn arbitrary_bytes_and_field_values_never_panic() {
    let mut state = 0x4147_5832_4544_4954_u64;
    for length in 0..=14 {
        for _ in 0..1000 {
            let input: Vec<_> = (0..length)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state.to_le_bytes()[0]
                })
                .collect();
            if let Ok(encoding) = Encoding::from_bytes(&input) {
                assert_eq!(encoding.to_bytes(), input);
                for field in encoding.descriptor().merged {
                    for value in [0, 1, u128::from(state), u128::MAX] {
                        if let Ok(edited) = encoding.with_fields(&[(field.name, value)]) {
                            assert_eq!(edited.to_bytes().len(), input.len());
                            assert_eq!(edited.field(field.name), Some(value));
                            assert!(Encoding::from_bytes(&edited.to_bytes()).is_ok());
                        }
                    }
                }
            }
        }
    }
}
