//! The structural decoder against the reference, over every kernel Basalt ships, compiled for G14.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod support;

use std::fmt::Write as _;

use agx::isa::agx2::{Item, decode};

#[test]
fn every_kernel_splits_into_the_same_instructions_as_the_reference() {
    let streams = support::streams("g14s");
    let buffers = support::buffers("g14s");
    assert_eq!(buffers.len(), streams.len(), "a buffer without a golden, or a golden without a buffer");
    let mut failures = Vec::new();
    for (name, code) in &buffers {
        let expected = streams.get(name).expect("golden for buffer");
        let mut sequence = String::new();
        let mut instructions = 0;
        let mut padding = Vec::new();
        for item in decode(code) {
            match item {
                Item::Instruction(instruction) => {
                    instructions += 1;
                    let _ = write!(
                        sequence,
                        "{}:{}:{};",
                        instruction.offset, instruction.length, instruction.descriptor.name
                    );
                }
                Item::Padding { offset, length } => {
                    padding.push(format!("{offset}+{length}"));
                    let _ = write!(sequence, "{offset}:{length}:padding;");
                }
                Item::Unknown { offset } => {
                    let _ = write!(sequence, "{offset}:2:unknown;");
                }
            }
        }
        let hash = support::fnv1a(sequence.as_bytes());
        if hash != expected.hash || instructions != expected.instructions || padding.join(",") != expected.padding {
            failures.push(format!(
                "{name}: {instructions} instructions (want {}), hash {hash:016x} (want {:016x})",
                expected.instructions, expected.hash
            ));
        }
    }
    assert!(failures.is_empty(), "{} of {} kernels differ:\n{}", failures.len(), buffers.len(), failures.join("\n"));
}

#[test]
fn every_distinct_word_is_recognised_as_the_same_form_and_length() {
    let words = support::words("g14s");
    let mut seen = 0;
    for (_, code) in support::buffers("g14s") {
        for item in decode(&code) {
            let Item::Instruction(instruction) = item else { continue };
            let bytes = &code[instruction.offset..instruction.offset + instruction.length];
            let golden = words.get(&support::hex(bytes)).expect("every word is in the golden table");
            assert_eq!(golden.form, instruction.descriptor.name, "word {}", support::hex(bytes));
            assert_eq!(golden.length, instruction.length, "word {}", support::hex(bytes));
            seen += 1;
        }
    }
    assert!(seen > 40_000, "the corpus shrank to {seen} instructions");
}

#[test]
fn the_decoder_never_panics_on_arbitrary_bytes() {
    // A deterministic stream of hostile inputs: every length up to 64, and pseudo-random contents.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for length in 0..=64 {
        for _ in 0..200 {
            let bytes: Vec<u8> = (0..length)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state.to_le_bytes()[0]
                })
                .collect();
            let items = decode(&bytes);
            let covered: usize = items
                .iter()
                .map(|item| match item {
                    Item::Instruction(instruction) => instruction.length,
                    Item::Padding { length, .. } => *length,
                    Item::Unknown { .. } => 2,
                })
                .sum();
            assert!(covered >= bytes.len() && covered < bytes.len() + 12, "items cover {covered} of {length} bytes");
        }
    }
}
