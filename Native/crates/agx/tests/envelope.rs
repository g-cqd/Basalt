//! Pinned-envelope emission: layout invariants, opaque-payload preservation and strict input scope.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod support;

use agx::bytes::Bytes;
use agx::container::{SliceKind, slices};
use agx::envelope::Envelope;
use agx::isa::agx2_kernel::{BODY_BYTES, ENTRY_OFFSET, Profile};
use agx::isa::agx2_kernel_assembly::assemble;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}
fn source(path: &str) -> String {
    std::fs::read_to_string(root().join(format!("../../kernels/agx2/{path}.agx"))).expect("source")
}
fn template(envelope: Envelope) -> Vec<u8> {
    let machine = if envelope == Envelope::G13g26B5101f { "m1-26B5101f" } else { "m2pro-26B5112a" };
    std::fs::read(root().join(format!("tests/hardware/complete/{machine}/envelope.metalar"))).expect("template")
}

#[test]
fn legacy_control_reemits_every_template_byte_and_its_precompiled_library() {
    let control = assemble(&source("complete/control/axpy")).expect("control");
    for envelope in [Envelope::G13g26B5101f, Envelope::G14s26B5112a] {
        let original = template(envelope);
        assert_eq!(envelope.emit(&control).expect("zero delta"), original);
        assert_eq!(Envelope::identify(&original), Some(envelope));
        assert_eq!(Envelope::named(envelope.name()), Some(envelope));
        let air =
            slices(&original).expect("slices").into_iter().find(|slice| slice.kind == SliceKind::Air).expect("library");
        assert_eq!(envelope.library().expect("precompiled library"), air.bytes.as_slice());
        assert!(envelope.library().expect("library").starts_with(b"MTLB"));
        for index in 0..original.len() {
            let mut corrupt = original.clone();
            corrupt[index] ^= 1;
            assert_eq!(Envelope::identify(&corrupt), None, "changed byte {index}");
        }
        for end in 0..original.len() {
            assert_eq!(Envelope::identify(&original[..end]), None);
        }
    }
    for name in ["m2", "g14s", "g15g-25G241", ""] {
        assert_eq!(Envelope::named(name), None);
    }
}

fn segment_sizes(bytes: Bytes<'_>) -> Vec<(String, u64, u64)> {
    let mut command = 32_usize;
    let mut segments = Vec::new();
    for _ in 0..bytes.u32_le(16, "commands").expect("count") {
        let kind = bytes.u32_le(command, "kind").expect("kind");
        let size = usize::try_from(bytes.u32_le(command + 4, "size").expect("size")).expect("size");
        if kind == 0x19 {
            segments.push((
                bytes.fixed_name(command + 8, 16, "name").expect("name"),
                bytes.u64_le(command + 32, "vmsize").expect("vmsize"),
                bytes.u64_le(command + 48, "filesize").expect("filesize"),
            ));
        }
        command += size;
    }
    segments
}

fn verify_air_ranges(image: &agx::macho::MachO<'_>, object: &agx::macho::MachO<'_>, bytes: Bytes<'_>) {
    // Independent range relationships: note-root spans must agree with actual parsed sections.
    let root_of = |name: &str| {
        usize::try_from(
            image.notes.iter().find(|note| note.owner == name).expect("note").bytes.u64_le(0, "root").expect("root"),
        )
        .expect("offset")
    };
    let compute = image.section("__TEXT", "__compute").expect("compute");
    let used = object.sections.iter().map(|section| section.offset + section.bytes.len()).max().expect("used end");
    assert_eq!(usize::try_from(bytes.u32_le(root_of("AIR_OBJECT") + 12, "span").expect("span")).expect("size"), used);
    let descriptor = image.section("__TEXT", "__descriptor").expect("descriptor");
    assert_eq!(
        bytes.u64_le(root_of("AIR_DESCRIPTOR") + 32, "descriptor offset").expect("offset"),
        u64::try_from(descriptor.offset).expect("offset")
    );
    let metallib = image.section("__TEXT", "__metallib").expect("metallib");
    assert_eq!(
        bytes.u64_le(root_of("AIR_METALLIB") + 16, "library offset").expect("offset"),
        u64::try_from(metallib.offset).expect("offset")
    );
    let reflection = image.section("__TEXT", "__reflection").expect("reflection");
    let mut span = 0x4000_0004_u32.to_le_bytes().to_vec();
    for value in [compute.offset, used, reflection.offset, reflection.bytes.len()] {
        span.extend(u32::try_from(value).expect("span value").to_le_bytes());
    }
    assert_eq!(
        bytes.as_slice().windows(span.len()).filter(|word| *word == span).count(),
        1,
        "duplicated object-span record relocated"
    );
}

fn verify_layout(envelope: Envelope, name: &str, expected_length: usize) {
    let kernel = assemble(&source(name)).expect("sized kernel");
    assert_eq!(kernel.profile(), Profile::Sized);
    assert_eq!(kernel.bytes().len(), expected_length);
    let original = template(envelope);
    let output = envelope.emit(&kernel).expect("packed image");
    let delta = ((ENTRY_OFFSET + expected_length + 15) & !15) - 112;
    assert_eq!(output.len(), original.len() + delta);
    let old_slices = slices(&original).expect("old slices");
    let new_slices = slices(&output).expect("new slices");
    assert_eq!(new_slices.len(), old_slices.len());
    for (old, new) in old_slices.iter().zip(&new_slices) {
        assert_eq!((new.cpu_type, new.cpu_subtype, new.offset), (old.cpu_type, old.cpu_subtype, old.offset));
        if old.kind != SliceKind::Gpu {
            assert_eq!(new.bytes.as_slice(), old.bytes.as_slice());
            continue;
        }
        assert_eq!(new.bytes.len(), old.bytes.len() + delta);
        assert_eq!(new.offset + new.bytes.len(), output.len());
        for (a, b) in segment_sizes(old.bytes).iter().zip(segment_sizes(new.bytes)) {
            let growth = if a.0 == "__TEXT" { u64::try_from(delta).expect("delta") } else { 0 };
            assert_eq!(b, (a.0.clone(), a.1 + growth, a.2 + growth));
        }
        let old_image = old.macho().expect("old outer");
        let new_image = new.macho().expect("new outer");
        for (a, b) in old_image.sections.iter().zip(&new_image.sections) {
            assert_eq!((&a.segment, &a.name), (&b.segment, &b.name));
            if a.name == "__compute" {
                assert_eq!(b.bytes.len(), a.bytes.len() + delta);
            } else {
                assert_eq!(b.bytes.as_slice(), a.bytes.as_slice(), "opaque outer payload {}", a.name);
            }
            let move_by = if matches!(a.name.as_str(), "__descriptor" | "__metallib") { delta } else { 0 };
            assert_eq!(b.offset, a.offset + move_by);
            assert_eq!(b.address, a.address + u64::try_from(move_by).expect("offset"));
        }
        let old_object = old_image.nested().expect("old object").remove(0).1;
        let new_object = new_image.nested().expect("new object").remove(0).1;
        assert_eq!(new_object.symbols, old_object.symbols, "symbol identities and entry values preserved");
        let holder = new_image.section("__TEXT", "__compute").expect("nested bytes");
        let nested = segment_sizes(holder.bytes);
        assert_eq!(
            nested,
            vec![(
                String::new(),
                0x340 + u64::try_from(delta).expect("delta"),
                0x340 + u64::try_from(delta).expect("delta")
            )]
        );
        for (a, b) in old_object.sections.iter().zip(&new_object.sections) {
            if a.name == "__text" {
                assert_eq!(b.offset, a.offset);
                assert_eq!(b.address, 0);
                assert_eq!(b.bytes.len(), ENTRY_OFFSET + expected_length);
                assert_eq!(&b.bytes.as_slice()[..ENTRY_OFFSET], &[0; ENTRY_OFFSET]);
                assert_eq!(&b.bytes.as_slice()[ENTRY_OFFSET..], kernel.bytes());
            } else {
                assert_eq!(b.offset, a.offset + delta);
                assert_eq!(b.address, a.address + u64::try_from(delta).expect("delta"));
                assert_eq!(b.bytes.as_slice(), a.bytes.as_slice(), "opaque inner payload {}", a.segment);
            }
        }
        verify_air_ranges(&new_image, &new_object, new.bytes);
    }
    assert!(
        kernel.replace_entry(&[0; ENTRY_OFFSET + BODY_BYTES], &kernel).is_err(),
        "legacy splice does not silently grow"
    );
}

#[test]
fn resized_images_preserve_opaque_payloads_and_relocate_every_exposed_range() {
    for envelope in [Envelope::G13g26B5101f, Envelope::G14s26B5112a] {
        for (name, length) in [("sized/affine-short", 40), ("sized/product-chain", 106), ("sized/fma-chain-max", 496)] {
            verify_layout(envelope, name, length);
        }
    }
}

#[test]
fn sized_profile_keeps_resource_gates_and_its_instruction_cap() {
    let valid = source("sized/product-chain");
    for (old, new) in
        [("grid_x r1", "grid_x r0"), ("wait_loads", ""), ("store_f32 y, r1, r0", "store_f32 x, r1, r0"), ("u6", "u0")]
    {
        assert!(assemble(&valid.replace(old, new)).is_err());
    }
    assert!(assemble(&valid.replace("xy_a_v2", "xy_a_v1")).is_err(), "v1 is still fixed-size");
    let maximum = source("sized/fma-chain-max");
    assert!(assemble(&maximum).is_ok());
    assert!(
        assemble(&maximum.replace("store_f32", "fadd32.long r0, r0.discard, 0.5\nstore_f32")).is_err(),
        "65 instructions"
    );
}
