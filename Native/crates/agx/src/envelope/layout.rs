//! Exact relocation plan for the two shipped 14016-byte envelopes, not a general metadata schema.

use super::malformed;
use crate::Error;
use crate::bytes::Bytes;

const GPU: usize = 0x13f0;
const OBJECT: usize = GPU + 0x780;
pub(super) const TEXT_START: usize = OBJECT + 0x2b0;
pub(super) const OLD_ALLOCATION: usize = 112;
// Original __GPU_METADATA payload + resource-table field 0, before any allocation shift.
pub(super) const RESOURCE_FIELD0: Patch = Patch { offset: OBJECT + 0x320 + 0xb4, width: Width::Le32, expected: 4 };

#[derive(Clone, Copy)]
pub(super) enum Width {
    Le32,
    Le64,
    Be32,
}

pub(super) struct Patch {
    pub offset: usize,
    pub width: Width,
    pub expected: u64,
}

impl Patch {
    pub(super) fn write(&self, bytes: &mut [u8], value: u64) -> Result<(), Error> {
        let view = Bytes::new(bytes);
        let (actual, encoded): (u64, Vec<u8>) = match self.width {
            Width::Le32 => (
                u64::from(view.u32_le(self.offset, "relocation preimage")?),
                u32::try_from(value).map_err(|_| malformed("32-bit relocation overflow"))?.to_le_bytes().to_vec(),
            ),
            Width::Be32 => (
                u64::from(view.u32_be(self.offset, "relocation preimage")?),
                u32::try_from(value).map_err(|_| malformed("32-bit relocation overflow"))?.to_be_bytes().to_vec(),
            ),
            Width::Le64 => (view.u64_le(self.offset, "relocation preimage")?, value.to_le_bytes().to_vec()),
        };
        if actual != self.expected {
            return Err(malformed(format!("relocation preimage changed at {:#x}", self.offset)));
        }
        let end = self.offset.checked_add(encoded.len()).ok_or_else(|| malformed("relocation offset overflow"))?;
        bytes
            .get_mut(self.offset..end)
            .ok_or_else(|| malformed("relocation leaves template"))?
            .copy_from_slice(&encoded);
        Ok(())
    }
}

use Width::{Be32, Le32, Le64};

pub(super) const TEXT_SIZE: Patch = Patch { offset: OBJECT + 0x90, width: Le64, expected: 110 };

/// All fields grow by the same 16-byte-aligned allocation delta. Offsets refer to the original image.
pub(super) const GROWTH_FIELDS: &[Patch] = &[
    Patch { offset: 0x28, width: Be32, expected: 0x22d0 }, // Final fat GPU slice size.
    Patch { offset: GPU + 0x1c8, width: Le64, expected: 0x1d10 }, // Outer __TEXT vmsize.
    Patch { offset: GPU + 0x1d8, width: Le64, expected: 0x1d10 }, // Outer __TEXT filesize.
    Patch { offset: GPU + 0x268, width: Le64, expected: 0x630 }, // __compute section size.
    Patch { offset: GPU + 0x2b0, width: Le64, expected: 0xdb0 }, // __descriptor address.
    Patch { offset: GPU + 0x2c0, width: Le32, expected: 0xdb0 }, // __descriptor file offset.
    Patch { offset: GPU + 0x300, width: Le64, expected: 0xf40 }, // __metallib address.
    Patch { offset: GPU + 0x310, width: Le32, expected: 0xf40 }, // __metallib file offset.
    Patch { offset: GPU + 0x400, width: Le64, expected: 0xf40 }, // Observed AIR metallib location.
    Patch { offset: GPU + 0x460, width: Le64, expected: 0xdb0 }, // Observed AIR descriptor location.
    Patch { offset: GPU + 0x484, width: Le32, expected: 0x628 }, // Observed AIR object span.
    Patch { offset: GPU + 0x5a8, width: Le32, expected: 0x628 }, // Duplicated span inside opaque hash records.
    Patch { offset: OBJECT + 0x40, width: Le64, expected: 0x340 }, // Nested segment vmsize.
    Patch { offset: OBJECT + 0x50, width: Le64, expected: 0x340 }, // Nested segment filesize.
    Patch { offset: OBJECT + 0xd8, width: Le64, expected: 0x70 },
    Patch { offset: OBJECT + 0xe8, width: Le32, expected: 0x320 },
    Patch { offset: OBJECT + 0x128, width: Le64, expected: 0x1c8 },
    Patch { offset: OBJECT + 0x138, width: Le32, expected: 0x4b0 },
    Patch { offset: OBJECT + 0x178, width: Le64, expected: 0x1c8 },
    Patch { offset: OBJECT + 0x188, width: Le32, expected: 0x4b0 },
    Patch { offset: OBJECT + 0x1c8, width: Le64, expected: 0x1c8 },
    Patch { offset: OBJECT + 0x1d8, width: Le32, expected: 0x5a0 },
    Patch { offset: OBJECT + 0x218, width: Le64, expected: 0x1c8 },
    Patch { offset: OBJECT + 0x228, width: Le32, expected: 0x5c8 },
    Patch { offset: OBJECT + 0x250, width: Le32, expected: 0x478 }, // Symbol table file offset.
    Patch { offset: OBJECT + 0x258, width: Le32, expected: 0x498 }, // String table file offset.
];

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;

    #[test]
    fn every_relocation_requires_its_captured_preimage_before_writing() {
        for patch in GROWTH_FIELDS.iter().chain([&TEXT_SIZE, &RESOURCE_FIELD0]) {
            let mut bytes = super::super::M2.to_vec();
            bytes[patch.offset] ^= 1;
            let before = bytes.clone();
            assert!(patch.write(&mut bytes, patch.expected + 16).is_err());
            assert_eq!(bytes, before, "failed preimage check must not write");
        }
    }

    #[test]
    fn truncated_ranges_overflowing_values_and_offsets_are_errors() {
        for width in [Width::Le32, Width::Be32, Width::Le64] {
            let patch = Patch { offset: 0, width, expected: 0 };
            assert!(patch.write(&mut [0; 3], 0).is_err());
            if !matches!(width, Width::Le64) {
                assert!(patch.write(&mut [0; 8], u64::MAX).is_err());
            }
            let patch = Patch { offset: usize::MAX, width, expected: 0 };
            assert!(patch.write(&mut [0; 8], 0).is_err());
        }
    }
}
