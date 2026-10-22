//! Reading the golden corpus. Panics are the test failure mechanism here, so the crate's panic lints are
//! relaxed for test support only.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects, dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;

/// The corpus directory for one architecture.
pub fn corpus(architecture: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/corpus").join(architecture)
}

/// Every code buffer, by name, sorted.
pub fn buffers(architecture: &str) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<_> = std::fs::read_dir(corpus(architecture))
        .expect("corpus directory")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "text"))
        .map(|path| {
            let name = path.file_stem().expect("stem").to_string_lossy().into_owned();
            (name, std::fs::read(&path).expect("buffer"))
        })
        .collect();
    out.sort();
    out
}

/// One row of `words.tsv`.
pub struct Word {
    pub length: usize,
    pub form: String,
    pub text: String,
}

/// `words.tsv`, keyed by the instruction's bytes in hex.
pub fn words(architecture: &str) -> HashMap<String, Word> {
    let table = std::fs::read_to_string(corpus(architecture).join("words.tsv")).expect("words.tsv");
    table
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut columns = line.splitn(4, '\t');
            let key = columns.next().expect("word").to_owned();
            let length = columns.next().expect("length").parse().expect("length is a number");
            let form = columns.next().expect("form").to_owned();
            let text = columns.next().unwrap_or("").to_owned();
            (key, Word { length, form, text })
        })
        .collect()
}

/// One row of `streams.tsv`.
pub struct Stream {
    pub instructions: usize,
    pub padding: String,
    pub hash: u64,
}

/// `streams.tsv`, keyed by buffer name.
pub fn streams(architecture: &str) -> HashMap<String, Stream> {
    let table = std::fs::read_to_string(corpus(architecture).join("streams.tsv")).expect("streams.tsv");
    table
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let columns: Vec<&str> = line.split('\t').collect();
            (
                columns[0].to_owned(),
                Stream {
                    instructions: columns[1].parse().expect("count"),
                    padding: columns[2].to_owned(),
                    hash: u64::from_str_radix(columns[3], 16).expect("hash"),
                },
            )
        })
        .collect()
}

/// FNV-1a over 64 bits, the hash `tools/golden_agx2.py` writes.
pub fn fnv1a(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325_u64, |value, byte| (value ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3))
}

/// Lowercase hex.
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}
