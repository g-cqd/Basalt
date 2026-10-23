//! Explicit eight-word resource profile; no silent widening of either older ABI.
#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
use agx::bytes::Bytes;
use agx::envelope::Envelope;
use agx::isa::agx2_kernel_assembly::assemble;
fn source() -> String {
    std::fs::read_to_string(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../kernels/agx2/sized/bilinear-residual.agx"),
    )
    .expect("source")
}
fn u16_at(bytes: Bytes<'_>, offset: usize) -> u16 {
    u16::from_le_bytes(bytes.slice(offset, 2, "u16").expect("u16 bytes").try_into().expect("two bytes"))
}
fn field(bytes: Bytes<'_>, table: usize, index: usize) -> usize {
    let vtable = table - usize::try_from(bytes.u32_le(table, "vtable displacement").expect("vtable")).expect("offset");
    let length = usize::from(u16_at(bytes, vtable));
    assert!(4 + index * 2 + 2 <= length);
    let offset = usize::from(u16_at(bytes, vtable + 4 + index * 2));
    assert_ne!(offset, 0);
    table + offset
}
fn budget(metadata: Bytes<'_>) -> u32 {
    let root = usize::try_from(metadata.u32_le(0, "root").expect("root")).expect("root offset");
    let slot = field(metadata, root, 0);
    let table = slot + usize::try_from(metadata.u32_le(slot, "resource table").expect("resource")).expect("offset");
    metadata.u32_le(field(metadata, table, 0), "budget").expect("budget")
}
fn check_scratch_case(directory: &std::path::Path, fields: &[&str], x: &[u8], y: &[u8]) {
    let (label, name, n, a) =
        (fields[0], fields[1], fields[2].parse::<usize>().expect("count"), fields[3].parse::<f32>().expect("scalar"));
    assert_eq!((fields[4], fields[5]), ("guarded", "ok"));
    assert_eq!(fields[6], format!("{n} outputs"));
    let case = directory.join("cases").join(label);
    let after_x = std::fs::read(case.join("x.after.bin")).expect("post x");
    let mut expected_x = vec![0xa5; 256];
    expected_x.extend(&x[..n * 4]);
    expected_x.extend([0x3c; 256]);
    assert_eq!(after_x, expected_x);
    let after_y = std::fs::read(case.join("y.after.bin")).expect("post y");
    let actual =
        after_y.strip_prefix(&[0x5a; 256]).expect("y head guard").strip_suffix(&[0xc3; 256]).expect("y tail guard");
    assert_eq!(actual.len(), n * 4);
    let word = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().expect("word"));
    for ((x, y), v) in x[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(y[..n * 4].as_chunks::<4>().0.iter())
        .zip(actual.as_chunks::<4>().0.iter())
    {
        let (x, y) = (word(x), word(y));
        let mut sum = x + y;
        if name != "bilinear-residual" {
            let register = name.strip_prefix("bilinear-r").expect("variant").parse::<u16>().expect("register");
            sum += f32::from(register - 2) * 0.5;
        }
        assert_eq!(word(v).to_bits(), a.mul_add(x * y, sum).to_bits(), "{label}");
    }
}

#[test]
fn eight_word_profiles_execute_all_scratch_words_with_distinct_results_on_both_parts() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hardware");
    let mut total = 0;
    for (machine, envelope) in [("m1-26B5101f", Envelope::G13g26B5101f), ("m2pro-26B5112a", Envelope::G14s26B5112a)] {
        let directory = root.join("scratch").join(machine);
        assert_eq!(
            std::fs::read(directory.join("interface.metallib")).expect("library"),
            envelope.library().expect("retained library")
        );
        let x = std::fs::read(directory.join("x.bin")).expect("x");
        let y = std::fs::read(directory.join("y.bin")).expect("y");
        for (name, bytes) in [("x.bin", &x), ("y.bin", &y)] {
            assert_eq!(*bytes, std::fs::read(root.join("complete").join(machine).join(name)).expect("verified grid"));
        }
        for name in ["bilinear-residual", "bilinear-r3", "bilinear-r4", "bilinear-r5", "bilinear-r6"] {
            let captured = std::fs::read_to_string(directory.join(format!("{name}.agx"))).expect("source");
            if name == "bilinear-residual" {
                assert_eq!(captured, source(), "current source must match the live capture");
            }
            let kernel = assemble(&captured).expect("kernel");
            assert_eq!(kernel.register_word_budget(), 8);
            assert_eq!(kernel.bytes(), std::fs::read(directory.join(format!("{name}.bin"))).expect("body"));
            assert_eq!(
                envelope.emit(&kernel).expect("emit"),
                std::fs::read(directory.join(format!("{name}.metalar"))).expect("image")
            );
        }
        let table = std::fs::read_to_string(directory.join("cases.tsv")).expect("cases");
        let mut seen = std::collections::HashSet::new();
        for line in table.lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 7);
            let n = fields[2].parse::<usize>().expect("count");
            let a = fields[3].parse::<f32>().expect("a");
            assert!(seen.insert((fields[1], n, a.to_bits())));
            check_scratch_case(&directory, &fields, &x, &y);
            total += n;
        }
        let mut expected = std::collections::HashSet::new();
        for n in [1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65535, 65536] {
            expected.insert(("bilinear-residual", n, 1.5_f32.to_bits()));
        }
        for a in [0.0_f32, -1.5, 3.0] {
            expected.insert(("bilinear-residual", 33, a.to_bits()));
        }
        for name in ["bilinear-r3", "bilinear-r4", "bilinear-r5", "bilinear-r6"] {
            for a in [0.0_f32, 1.5, -1.5, 3.0] {
                expected.insert((name, 65, a.to_bits()));
            }
        }
        assert_eq!(seen, expected);
    }
    assert_eq!(total, 291_884);
}

#[test]
fn compiler_resource_field_tracks_the_independently_decoded_general_word_range() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/resources/compiler-32023-g14s");
    let table = std::fs::read_to_string(root.join("registers.tsv")).expect("goldens");
    let mut seen = Vec::new();
    for line in table.lines().filter(|line| !line.starts_with('#')) {
        let columns: Vec<_> = line.split('\t').map(|word| word.parse::<u32>().expect("integer")).collect();
        assert_eq!(columns.len(), 3);
        let (loads, highest, expected) = (columns[0], columns[1], columns[2]);
        let raw = std::fs::read(root.join(loads.to_string()).join("__GPU_METADATA-__compute.bin")).expect("metadata");
        assert_eq!(budget(Bytes::new(&raw)), expected);
        assert_eq!(expected, (highest + 4) & !3);
        seen.push(loads);
    }
    assert_eq!(seen, [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]);
}

#[test]
fn scratch_initialization_aliases_and_protected_words_are_checked() {
    let source = source();
    for register in 3..=7 {
        let kernel = assemble(&source.replace("r7", &format!("r{register}"))).expect("scratch word");
        assert_eq!(kernel.register_word_budget(), 8);
        assert_eq!(kernel.bytes().len(), 52);
    }
    let shortened = source.replace("fmul32.long r0, r0.discard, r2.discard\n", "");
    let scratch = assemble(&shortened).expect("46-byte scratch body");
    assert_eq!(scratch.bytes().len(), 46);
    let control = assemble(&shortened.replace("xy_a_v3", "xy_a_v1").replace("r7", "r2")).expect("four-word control");
    let mut code = vec![0; 64];
    code.extend(control.bytes());
    assert!(
        scratch.replace_entry(&code, &control).is_err(),
        "same-size legacy splice cannot adopt an eight-word resource requirement"
    );
    for abi in ["xy_a_v1", "xy_a_v2"] {
        assert!(assemble(&source.replace("xy_a_v3", abi)).is_err());
    }
    for invalid in [
        source.replace("r7", "r8"),
        source.replace("r7", "r1"),
        source.replace("r7, r0, r2", "r7, r7, r2"),
        source.replace("fmul32.long r0, r0.discard, r2.discard", "fmul32.long r0, r7.discard, r2.discard"),
        source.replace("fadd32.long r7, r0, r2", "fadd16.long r7l, r0l, r2l"),
    ] {
        assert!(assemble(&invalid).is_err(), "{invalid}");
    }
}
#[test]
fn only_the_explicit_scratch_profile_changes_the_resource_budget() {
    for envelope in [Envelope::G13g26B5101f, Envelope::G14s26B5112a] {
        let kernel = assemble(&source()).expect("kernel");
        let image = envelope.emit(&kernel).expect("image");
        assert_eq!(image.len(), 14032);
        let slices = agx::container::slices(&image).expect("slices");
        let gpu = slices.iter().find(|slice| slice.kind == agx::container::SliceKind::Gpu).expect("GPU");
        let objects = gpu.macho().expect("outer").nested().expect("nested");
        let metadata = objects[0].1.section("__GPU_METADATA", "__compute").expect("metadata");
        assert_eq!(budget(metadata.bytes), 8);
        let mut legacy = source().replace("xy_a_v3", "xy_a_v2");
        legacy = legacy.replace("r7", "r2");
        // r2 is initialized by the load and may be overwritten; this separate program fits the old bank.
        legacy = legacy.replace("fmul32.long r0, r0.discard, r2.discard", "fmul32.long r0, r0.discard, r2");
        let legacy = assemble(&legacy).expect("old-bank program");
        let old = envelope.emit(&legacy).expect("old image");
        let old_slices = agx::container::slices(&old).expect("old slices");
        let old_gpu = old_slices.iter().find(|s| s.kind == agx::container::SliceKind::Gpu).expect("GPU");
        let old_objects = old_gpu.macho().expect("outer").nested().expect("nested");
        let old_metadata = old_objects[0].1.section("__GPU_METADATA", "__compute").expect("old metadata");
        assert_eq!(budget(old_metadata.bytes), 4);
        let differences: Vec<_> = metadata
            .bytes
            .as_slice()
            .iter()
            .zip(old_metadata.bytes.as_slice())
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .collect();
        assert_eq!(differences.len(), 1);
        assert_eq!(*differences[0].1.0, 8);
        assert_eq!(*differences[0].1.1, 4);
    }
}
