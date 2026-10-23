//! File-output and checked-splice CLI tests. Each test owns and removes only its unique scratch directory.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).expect("clock").as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "basalt-agxasm-{}-{nonce}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).expect("new owned scratch");
        Self(directory)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_cli_emits_code_refuses_overwrite_and_never_creates_output_for_invalid_source() {
    let scratch = Scratch::new();
    let source = scratch.0.join("kernel.agx");
    let output = scratch.0.join("kernel.bin");
    std::fs::write(&source, "fadd32.long r0, r0.discard, 3.0\n").expect("source");
    let run = || Command::new(env!("CARGO_BIN_EXE_agxasm")).arg(&source).arg(&output).output().expect("assembler");
    assert!(run().status.success());
    assert_eq!(std::fs::read(&output).expect("code"), [0x2a, 0x81, 0xc0, 0x82, 0, 1]);
    assert!(!run().status.success());
    assert_eq!(std::fs::read(&output).expect("unchanged code"), [0x2a, 0x81, 0xc0, 0x82, 0, 1]);
    std::fs::remove_file(&output).expect("remove owned output");
    for invalid in [b"fadd32 r0, r0, 1.000000001".as_slice(), b"\xff", b"stop"] {
        std::fs::write(&source, invalid).expect("invalid source");
        let failed = run();
        assert_eq!(failed.status.code(), Some(1));
        assert!(!output.exists());
        assert_eq!(failed.stdout, [] as [u8; 0]);
        assert!(!String::from_utf8_lossy(&failed.stderr).contains("panicked"));
    }
}

#[test]
fn complete_kernel_cli_enforces_body_abi_launch_and_exact_entry_preimage() {
    let scratch = Scratch::new();
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = manifest.join("../../kernels/agx2/complete/product-affine.agx");
    let control = manifest.join("../../kernels/agx2/complete/control/axpy.agx");
    let original = manifest.join("tests/hardware/complete/m2pro-26B5112a/compiler.text");
    let body = scratch.0.join("body.bin");
    let result =
        Command::new(env!("CARGO_BIN_EXE_agxasm")).arg("kernel").arg(&source).arg(&body).output().expect("body");
    assert!(result.status.success());
    assert_eq!(std::fs::read(&body).expect("complete body").len(), 46);
    let patched = scratch.0.join("patched.text");
    let result = Command::new(env!("CARGO_BIN_EXE_agxasm"))
        .arg("kernel-splice")
        .arg(&original)
        .arg(control)
        .arg(&source)
        .arg(&patched)
        .output()
        .expect("whole entry splice");
    assert!(result.status.success());
    let bytes = std::fs::read(patched).expect("new code");
    assert_eq!(&bytes[64..], std::fs::read(body).expect("all typed instructions"));
    for (n, x, y, grid, valid) in [
        (33, 132, 132, 33, true),
        (33, 132, 132, 64, false),
        (33, 132, 128, 33, false),
        (0, 0, 0, 0, false),
        (65_537, 262_148, 262_148, 65_537, false),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_agxasm"))
            .arg("launch-check")
            .arg(&source)
            .args([n.to_string(), x.to_string(), y.to_string(), grid.to_string()])
            .output()
            .expect("launch check");
        assert_eq!(result.status.success(), valid);
    }
}

#[test]
fn pinned_archive_and_library_cli_support_sized_bodies_without_accepting_unknown_targets() {
    let scratch = Scratch::new();
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = manifest.join("../../kernels/agx2/sized/product-chain.agx");
    let output = scratch.0.join("image.metalar");
    let library = scratch.0.join("interface.metallib");
    let result = Command::new(env!("CARGO_BIN_EXE_agxasm"))
        .args(["pack", "g14s-26B5112a"])
        .arg(&source)
        .arg(&output)
        .output()
        .expect("pack");
    assert!(result.status.success());
    let kernel =
        agx::isa::agx2_kernel_assembly::assemble(&std::fs::read_to_string(&source).expect("source")).expect("kernel");
    assert_eq!(
        std::fs::read(&output).expect("image"),
        agx::envelope::Envelope::G14s26B5112a.emit(&kernel).expect("expected image")
    );
    let result = Command::new(env!("CARGO_BIN_EXE_agxasm"))
        .args(["library", "g14s-26B5112a"])
        .arg(&library)
        .output()
        .expect("library");
    assert!(result.status.success());
    assert!(std::fs::read(&library).expect("library").starts_with(b"MTLB"));
    let invalid = scratch.0.join("unknown.metalar");
    let result = Command::new(env!("CARGO_BIN_EXE_agxasm"))
        .args(["pack", "g15g-25G241"])
        .arg(&source)
        .arg(&invalid)
        .output()
        .expect("unknown target");
    assert!(!result.status.success());
    assert!(!invalid.exists());
    let result = Command::new(env!("CARGO_BIN_EXE_agxasm"))
        .arg("launch-check")
        .arg(&source)
        .args(["33", "132", "132", "33"])
        .output()
        .expect("sized launch");
    assert!(result.status.success());
    assert_eq!(String::from_utf8(result.stdout).expect("launch output").split_whitespace().next(), Some("xy_a_v2"));
}

#[test]
fn the_cli_splices_only_the_requested_complete_arithmetic_region() {
    let scratch = Scratch::new();
    let code = scratch.0.join("kernel.text");
    let expected = scratch.0.join("expected.bin");
    let source = scratch.0.join("replacement.agx");
    let output = scratch.0.join("new.text");
    let old = [0x2a, 0x81, 0xc0, 0x82, 3, 0];
    let mut original = vec![0; 64];
    original.extend(old);
    original.extend([0x88, 0]);
    std::fs::write(&code, &original).expect("original code");
    std::fs::write(&expected, old).expect("preimage");
    std::fs::write(&source, "fmul32.long r0, r0.discard, 0.5").expect("assembly");
    let result = Command::new(env!("CARGO_BIN_EXE_agxasm"))
        .arg("splice")
        .arg(&code)
        .arg("0x40")
        .arg(&expected)
        .arg(&source)
        .arg(&output)
        .output()
        .expect("splice");
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let new = std::fs::read(output).expect("patched code");
    assert_eq!(new.len(), original.len());
    assert_eq!(&new[..64], &original[..64]);
    assert_eq!(&new[70..], &original[70..]);
    assert_ne!(&new[64..70], old);
    assert_eq!(std::fs::read(code).expect("original untouched"), original);
}
