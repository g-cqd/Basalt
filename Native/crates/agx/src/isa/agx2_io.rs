//! Typed scalar device I/O and completion for the first AGX2 elementwise kernel profile.
//! Only group-0, unsigned register indices, one raw 32-bit element and no extra shift are exposed.

use super::agx2_edit::Encoding;
use super::agx2_operand::error;
use crate::Error;

/// The restricted I/O operations. General/uniform indices count 32-bit registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Io {
    /// Read `thread_position_in_grid.x` (special register 80) into a general 32-bit register.
    GridX(u16),
    /// Multiply a grid index by four without signed overflow under the vector launch bound.
    ScaleIndex4(u16),
    /// Four consecutive raw words; same unsigned index*4 addressing as Load32.
    Load128 {
        /// First of four consecutive destination words.
        destination: u16,
        /// Uniform pointer-pair base.
        base: u16,
        /// General word-index register.
        index: u16,
    },
    /// Store four consecutive raw words.
    Store128 {
        /// First of four consecutive source words.
        source: u16,
        /// Uniform pointer-pair base.
        base: u16,
        /// General word-index register.
        index: u16,
    },
    /// Load one raw 32-bit value from uniform pointer pair plus unsigned index * 4.
    Load32 {
        /// General destination register.
        destination: u16,
        /// First 32-bit uniform register of the pointer pair.
        base: u16,
        /// General 32-bit element index register.
        index: u16,
    },
    /// Four-word load with hardware index*16 addressing; register index is not clobbered.
    Load128Native {
        /// First destination word.
        destination: u16,
        /// Uniform pointer pair.
        base: u16,
        /// Unscaled general lane index.
        index: u16,
    },
    /// Four-word store with hardware index*16 addressing.
    Store128Native {
        /// First source word.
        source: u16,
        /// Uniform pointer pair.
        base: u16,
        /// Unscaled general lane index.
        index: u16,
    },
    /// Wait for the exposed group-0 load pattern. Not a general scoreboard/barrier API.
    WaitLoads,
    /// Store one raw 32-bit value using the same restricted address mode.
    Store32 {
        /// General source register.
        source: u16,
        /// First 32-bit uniform register of the pointer pair.
        base: u16,
        /// General 32-bit element index register.
        index: u16,
    },
    /// End the kernel.
    Stop,
}

impl Io {
    /// Encode canonical fields without copying any compiler-produced instruction bytes.
    ///
    /// # Errors
    /// Refuses indices outside the exposed field ranges. This primitive does not prove that a register
    /// is declared, initialized or safe to address; the complete-kernel profile adds those checks.
    pub fn encode(self) -> Result<Encoding, Error> {
        match self {
            Self::GridX(register) if register < 128 => Encoding::from_fields(
                "MovFromSrInstructionDesc",
                4,
                &[("D", u128::from(register) << 1), ("Dt", 2), ("SR", 80)],
            ),
            Self::GridX(_) => Err(error("grid-index destination is out of range")),
            Self::ScaleIndex4(register) if register < 128 => Encoding::from_fields(
                "IAddInstructionDesc",
                8,
                &[
                    ("S", 0),
                    ("N", 0),
                    ("Dt", 2),
                    ("D", u128::from(register) << 1),
                    ("At", 0),
                    ("As", 0),
                    ("A", 0),
                    ("Bt", 9),
                    ("Bs", 0),
                    ("B", u128::from(register) << 1),
                    ("s", 2),
                ],
            ),
            Self::ScaleIndex4(_) => Err(error("scaled index register is out of range")),
            Self::Load128 { destination, base, index } => memory(false, destination, base, index, 15),
            Self::Store128 { source, base, index } => memory(true, source, base, index, 15),
            Self::Load128Native { destination, base, index } => {
                memory(false, destination, base, index, 15)?.with_fields(&[("s", 2)])
            }
            Self::Store128Native { source, base, index } => {
                memory(true, source, base, index, 15)?.with_fields(&[("s", 2)])
            }
            Self::WaitLoads => Encoding::from_fields("WaitInstructionDesc", 2, &[("i", 0)]),
            Self::Stop => Encoding::from_fields("StopInstructionDesc", 2, &[]),
            Self::Load32 { destination, base, index } => memory(false, destination, base, index, 1),
            Self::Store32 { source, base, index } => memory(true, source, base, index, 1),
        }
    }
}

fn memory(store: bool, register: u16, base: u16, index: u16, mask: u128) -> Result<Encoding, Error> {
    if register >= 128 || base >= 128 || index >= 128 || (mask == 15 && register > 124) {
        return Err(error("device-I/O register or uniform-pointer pair is out of range"));
    }
    let mut fields = vec![
        ("g", 0),
        ("F", 2),
        ("mask", mask),
        ("Rt", 1),
        ("R", u128::from(register) << 1),
        ("At", 1),
        ("A", u128::from(base) << 1),
        ("Ot", 0),
        ("O", u128::from(index) << 1),
        ("Ou", 1),
        ("s", 0),
    ];
    let class = if store {
        // Preserve the observed zero value; the complete meaning of this store-order field is unknown.
        fields.push(("u6", 0));
        "DeviceStoreInstructionDesc"
    } else {
        "DeviceLoadInstructionDesc"
    };
    Encoding::from_fields(class, 8, &fields)
}
