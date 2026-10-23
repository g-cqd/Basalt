//! CLI argument and from-scratch encoding coverage; malformed input must be refused without panic.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

use std::process::Command;

fn tool(arguments: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_agxword")).args(arguments).output().expect("agxword process")
}

#[test]
fn the_cli_inspects_patches_and_encodes_the_hardware_verified_instruction() {
    let inspected = tool(&["2a81c0820300"]);
    assert!(inspected.status.success());
    assert!(String::from_utf8(inspected.stdout).expect("text").contains("B=0x38"));
    let patched = tool(&["2a81c0820300", "B=0x48"]);
    assert!(patched.status.success());
    assert_eq!(patched.stdout, b"2a81c0820001\n");
    let assembled = tool(&[
        "--assemble",
        "FAdd32InstructionDesc",
        "6",
        "Dt=2",
        "S=0",
        "D=0",
        "At=11",
        "Am=0",
        "A=0",
        "Bt=0",
        "Bm=0",
        "B=0x48",
    ]);
    assert!(assembled.status.success());
    assert_eq!(assembled.stdout, patched.stdout);
}

#[test]
fn malformed_cli_input_is_an_error_not_a_panic_or_partial_output() {
    for arguments in [
        vec![],
        vec!["0"],
        vec!["ø0"],
        vec!["😀"],
        vec!["zz"],
        vec!["00000000000000000000000000"],
        vec!["2a81c0820300", "B=-1"],
        vec!["2a81c0820300", "B=256"],
        vec!["2a81c0820300", "B=1", "B=2"],
        vec!["2a81c0820300", "missing=0"],
        vec!["2a81c0820300", "B"],
        vec!["--assemble", "missing", "6"],
        vec!["--assemble", "FAdd32InstructionDesc", "5"],
        vec!["--assemble", "FAdd32InstructionDesc", "6"],
    ] {
        let output = tool(&arguments);
        assert_eq!(output.status.code(), Some(1), "{arguments:?}");
        assert!(output.stdout.is_empty(), "no partial instruction emitted for {arguments:?}");
        let error = String::from_utf8(output.stderr).expect("error text");
        assert!(error.starts_with("agxword:"));
        assert!(!error.contains("panicked"));
    }
}
