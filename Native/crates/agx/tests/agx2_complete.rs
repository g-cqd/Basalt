//! Complete typed kernel bodies: independent I/O goldens, compiler controls and mechanical safety gates.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod support;

use agx::isa::agx2_io::Io;
use agx::isa::agx2_kernel::{BODY_BYTES, ENTRY_OFFSET, MAX_ELEMENTS};
use agx::isa::agx2_kernel_assembly::assemble;
use std::path::PathBuf;

fn source(name: &str) -> String {
    std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../kernels/agx2/complete/{name}.agx")),
    )
    .expect("complete source")
}

#[test]
fn typed_io_matches_every_independent_reference_case() {
    let table = std::fs::read_to_string(support::corpus("g14s").join("io.tsv")).expect("I/O goldens");
    let mut count = 0;
    for line in table.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<_> = line.split('\t').collect();
        let (register, base, index) =
            (fields[1].parse().expect("register"), fields[2].parse().expect("base"), fields[3].parse().expect("index"));
        let instruction = match fields[0] {
            "grid" => Io::GridX(register),
            "wait" => Io::WaitLoads,
            "stop" => Io::Stop,
            "load" => Io::Load32 { destination: register, base, index },
            "store" => Io::Store32 { source: register, base, index },
            other => panic!("unknown golden {other}"),
        };
        assert_eq!(support::hex(&instruction.encode().expect("canonical I/O").to_bytes()), fields[4], "{line}");
        count += 1;
    }
    assert_eq!(count, 1588);
    for instruction in [
        Io::GridX(128),
        Io::Load32 { destination: 128, base: 0, index: 1 },
        Io::Load32 { destination: 0, base: 128, index: 1 },
        Io::Store32 { source: 0, base: 2, index: 128 },
    ] {
        assert!(instruction.encode().is_err());
    }
}

#[test]
fn independently_constructed_control_matches_both_compilers_and_replaces_the_whole_entry() {
    let control = assemble(&source("control/axpy")).expect("typed control");
    assert_eq!(control.bytes().len(), BODY_BYTES);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hardware/handwritten");
    for machine in ["m1-26B5101f", "m2pro-26B5112a"] {
        let original = std::fs::read(root.join(machine).join("shell.text")).expect("compiler's complete text");
        assert_eq!(
            &original[ENTRY_OFFSET..],
            control.bytes(),
            "every compiler instruction is independently constructed"
        );
        for name in ["abs-affine-clip", "product-affine"] {
            let kernel = assemble(&source(name)).expect("complete typed kernel");
            let new = kernel.replace_entry(&original, &control).expect("exact entry replacement");
            assert_eq!(new.len(), original.len());
            assert_eq!(&new[..ENTRY_OFFSET], &[0; ENTRY_OFFSET]);
            assert_eq!(&new[ENTRY_OFFSET..], kernel.bytes());
            assert_ne!(new, original);
            let mut dirty = original.clone();
            dirty[0] = 1;
            assert!(kernel.replace_entry(&dirty, &control).is_err());
            assert!(kernel.replace_entry(&original[..original.len() - 1], &control).is_err());
            assert!(kernel.replace_entry(&new, &control).is_err(), "preimage is explicit");
        }
    }
}

#[test]
fn profile_rejects_pending_loads_protected_registers_discarded_aliases_and_unsafe_stores() {
    let valid = source("product-affine");
    for (old, new) in [
        (".abi xy_a_v1", ".abi unknown"),
        (".abi xy_a_v1", ".abi xy_a_v1 extra"),
        ("grid_x r1", "grid_x r0"),
        ("grid_x r1", ""),
        ("load_f32 r0, x, r1", "load_f32 r0, y, r1"),
        ("load_f32 r0, x, r1", "load_f32 r0, x, r1\nload_f32 r0, x, r1"),
        ("load_f32 r2, y, r1", ""),
        ("wait_loads", ""),
        ("wait_loads", "wait_loads\nwait_loads"),
        ("r0.cache", "r1.cache"),
        ("r0.cache", "r1l.cache"),
        ("r0.cache", "r3.cache"),
        ("r0.cache", "r0l.cache"), // full discard followed by only a partial write: high half is dead.
        ("u6", "u0"),
        ("u6", "u6l"),
        ("u6", "r2"),
        ("u6", "r2h"),
        ("u6", "r1h"),
        ("r0.discard, r2.discard", "r0.discard, r0"),
        ("fmadd32.long r0,", "fmadd32.long r2,"),
        ("store_f32 y, r1, r0", "store_f32 x, r1, r0"),
        ("store_f32 y, r1, r0", "store_f32 y, r0, r0"),
        ("store_f32 y, r1, r0", "store_f32 y, r1, r2"),
        ("store_f32 y, r1, r0", ""),
        ("stop", ""),
        ("stop", "stop\nstop"),
    ] {
        assert!(valid.contains(old), "mutation hits the source");
        assert!(assemble(&valid.replace(old, new)).is_err(), "reject {old} -> {new}");
    }
    // A repeated read is allowed when neither alias is discarded; all reads precede the writeback.
    let square = valid.replace("r0.discard, r2.discard", "r0, r0");
    assert!(assemble(&square).is_ok());
    let half_discard = valid.replace(
        "fmul32.long r0.cache, r0.discard, r2.discard\nfmadd32.long r0, r0.discard, u6, -1.5",
        "fmul32.long r0.cache, r2l.discard, 0.5\nfmadd32.long r0, r0.discard, u6, r2h",
    );
    assert_ne!(half_discard, valid);
    assert!(assemble(&half_discard).is_err(), "half discard conservatively invalidates its whole containing word");
    let short = valid.replace(
        "fmul32.long r0.cache, r0.discard, r2.discard\nfmadd32.long r0, r0.discard, u6, -1.5",
        "fadd16 r0l, 0, 0\nfmul16 r0h, 0, 0",
    );
    assert_ne!(short, valid);
    assert!(assemble(&short).is_err(), "no auto-padding to fit metadata");
    assert!(assemble("// no ABI").is_err());
}

#[test]
fn exact_launch_contract_refuses_mismatched_or_overflowing_dimensions() {
    let kernel = assemble(&source("product-affine")).expect("kernel");
    for n in [1, 3, 31, 32, 33, 63, 64, 65, 4095, 4096, 4097, MAX_ELEMENTS] {
        assert!(kernel.validate_launch(n, n * 4, n * 4, n).is_ok());
        assert!(kernel.validate_launch(n, n * 4, n * 4 - 1, n).is_err());
        assert!(kernel.validate_launch(n, n * 4, n * 4, n + 1).is_err());
    }
    for n in [0, MAX_ELEMENTS + 1, usize::MAX] {
        assert!(kernel.validate_launch(n, 0, 0, n).is_err());
    }
}

#[test]
fn arbitrary_kernel_text_and_corrupted_entry_sections_never_panic() {
    let valid = source("product-affine");
    for offset in 0..valid.len() {
        if valid.is_char_boundary(offset) {
            let _ = assemble(&valid[..offset]);
        }
    }
    let kernel = assemble(&valid).expect("kernel");
    let control = assemble(&source("control/axpy")).expect("control");
    let mut state = 0x4b45_524e_454c_3232_u64;
    for length in 0..256 {
        let bytes: Vec<_> = (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect();
        let _ = kernel.replace_entry(&bytes, &control);
        let text = String::from_utf8_lossy(&bytes);
        let _ = assemble(&text);
    }
}
