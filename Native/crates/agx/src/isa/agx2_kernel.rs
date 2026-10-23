//! Complete machine-code bodies for one explicit, compiler-envelope-scoped AGX2 ABI.
//! The body is authored through typed instructions; pipeline metadata is still supplied by Metal.

use super::agx2_arithmetic::Arithmetic;
use super::agx2_io::Io;
use super::agx2_operand::{Hint, Register, Value, error};
use crate::Error;

/// Exact executable-body budget of the legacy `xy_a_v1` code splice.
pub const BODY_BYTES: usize = 46;
/// Bounded executable-body limit for the variable-size profile; resources remain unchanged.
pub const MAX_BODY_BYTES: usize = 512;

/// Focused code/resource policy. Pointer bindings stay fixed; scratch capacity is explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Legacy fixed-size, equal-length code splice.
    Fixed,
    /// Variable-size body for the pinned-envelope emitter, not arbitrary metadata.
    Sized,
    /// Sized body with r3...r7 scratch and an eight-word resource declaration.
    Scratch,
    /// Literal-only unary map; only x is loaded.
    Map,
    /// Literal-only four-word map, index scaled by four, eight-word register budget.
    Map4,
}

impl Profile {
    /// Assembly ABI identifier.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "xy_a_v1",
            Self::Sized => "xy_a_v2",
            Self::Scratch => "xy_a_v3",
            Self::Map => "xy_map_v1",
            Self::Map4 => "xy_map4_v1",
        }
    }
}
/// Entry offset in this profile's single-function, all-zero-padded code section.
pub const ENTRY_OFFSET: usize = 64;
/// The initial profile's maximum one-dimensional dispatch count.
pub const MAX_ELEMENTS: usize = 65_536;
/// Maximum words of one map buffer: 64 MiB, below unsigned 32-bit offset/index limits.
pub const MAX_MAP_WORDS: usize = 1 << 24;

/// A typed complete-kernel instruction. Memory and completion are explicit, not injected opaque bytes.
#[derive(Debug, Clone, PartialEq)]
pub enum Instruction {
    /// Device I/O, index, wait or completion.
    Io(Io),
    /// Typed floating-point arithmetic.
    Arithmetic(Arithmetic),
}

/// A validated body with the shared x/y/a resource ABI: pointers u0/u1 and u2/u3, scalar u6, index r1.
#[derive(Debug, Clone)]
pub struct Kernel {
    bytes: Vec<u8>,
    profile: Profile,
}

impl Kernel {
    /// Validate and encode the complete body. Source order must explicitly include index, both loads,
    /// load wait, arithmetic, one y store and stop. No instructions may follow stop.
    ///
    /// # Errors
    /// Refuses resource/phase violations, uninitialized/pending/discarded reads (including half-register
    /// aliases), index-register clobbering, ambiguous discarded aliases, unsafe stores or body growth.
    pub fn new(instructions: &[Instruction]) -> Result<Self, Error> {
        Self::with_profile(Profile::Fixed, instructions)
    }

    /// Validate a complete body under an explicit code/resource policy with fixed pointer bindings.
    ///
    /// # Errors
    /// The same liveness errors as `new`; sized bodies have 512-byte/64-instruction caps. Only Scratch
    /// permits r3...r7, with a matching eight-word resource declaration.
    pub fn with_profile(profile: Profile, instructions: &[Instruction]) -> Result<Self, Error> {
        if instructions.len() > 64 {
            return Err(error("too many instructions for the focused kernel profile"));
        }
        let limit = if profile == Profile::Fixed { BODY_BYTES } else { MAX_BODY_BYTES };
        let mut state = State::default();
        let mut bytes = Vec::new();
        for instruction in instructions {
            match instruction {
                Instruction::Io(io) => {
                    state.io(*io, profile)?;
                    bytes.extend(io.encode()?.to_bytes());
                }
                Instruction::Arithmetic(arithmetic) => {
                    state.arithmetic(arithmetic, profile)?;
                    bytes.extend(arithmetic.encode()?.to_bytes());
                }
            }
            if bytes.len() > limit {
                return Err(error("kernel exceeds the metadata envelope's code budget"));
            }
        }
        if state.phase != Phase::Stopped || (profile == Profile::Fixed && bytes.len() != BODY_BYTES) {
            return Err(error("kernel must stop and meet its declared code-size policy; no hidden padding"));
        }
        Ok(Self { bytes, profile })
    }

    /// General-register words declared by this profile, including the protected index word.
    #[must_use]
    pub fn register_word_budget(&self) -> u32 {
        if matches!(self.profile, Profile::Scratch | Profile::Map4) { 8 } else { 4 }
    }

    /// The code/resource policy selected by the source ABI declaration.
    #[must_use]
    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// Complete executable body, excluding any section padding or pipeline metadata.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Replace this profile's complete executable entry, retaining neither opaque prologue nor epilogue.
    /// The caller supplies a separately assembled control as an exact compiler-code precondition.
    ///
    /// # Errors
    /// Refuses a different section layout, nonzero prefix, changed preimage or any code growth. This
    /// operates on an extracted code section, not metadata or a general Metal archive.
    pub fn replace_entry(&self, code: &[u8], control: &Self) -> Result<Vec<u8>, Error> {
        let end = ENTRY_OFFSET.saturating_add(BODY_BYTES);
        if self.register_word_budget() != 4
            || control.register_word_budget() != 4
            || self.bytes.len() != BODY_BYTES
            || control.bytes.len() != BODY_BYTES
            || code.len() != end
            || code.get(..ENTRY_OFFSET).is_none_or(|prefix| prefix.iter().any(|&byte| byte != 0))
            || code.get(ENTRY_OFFSET..end) != Some(control.bytes())
        {
            return Err(error("code does not match the scoped xy_a_v1 control entry/layout"));
        }
        let mut output = vec![0; ENTRY_OFFSET];
        output.extend(self.bytes());
        Ok(output)
    }

    /// Check an exact one-dimensional launch against the two independently sized float32 buffers.
    /// No rounding up of thread counts and no empty submissions are allowed by this initial profile.
    ///
    /// # Errors
    /// Refuses overflow, mismatched/undersized buffers, zero/oversized dispatches and grid/count mismatch.
    pub fn validate_launch(
        &self,
        elements: usize,
        x_bytes: usize,
        y_bytes: usize,
        grid_width: usize,
    ) -> Result<(), Error> {
        let words = if self.profile == Profile::Map4 { 4 } else { 1 };
        let bytes = elements
            .checked_mul(words)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| error("launch byte count overflow"))?;
        let maximum = match self.profile {
            Profile::Map => MAX_MAP_WORDS,
            Profile::Map4 => MAX_MAP_WORDS / 4,
            _ => MAX_ELEMENTS,
        };
        if elements == 0 || elements > maximum || elements != grid_width || x_bytes != bytes || y_bytes != bytes {
            return Err(error(
                "x/y/a profiles require equal exact float32 buffers and a matching 1D grid of 1...65536",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Phase {
    #[default]
    Index,
    Loads,
    Compute,
    Stored,
    Stopped,
}

#[derive(Default)]
struct State {
    phase: Phase,
    loads: u8,
    scaled: bool,
    native: bool,
    live: u16,
    arithmetic_count: usize,
}

impl State {
    fn io(&mut self, io: Io, profile: Profile) -> Result<(), Error> {
        match (self.phase, io) {
            (Phase::Index, Io::GridX(1)) => self.phase = Phase::Loads,
            (Phase::Loads, Io::ScaleIndex4(1)) if profile == Profile::Map4 && self.loads == 0 && !self.scaled => {
                self.scaled = true;
            }
            (Phase::Loads, Io::Load128 { destination: 4, base: 0, index: 1 })
                if profile == Profile::Map4 && self.scaled && self.loads == 0 =>
            {
                self.loads = 1;
            }
            (Phase::Loads, Io::Load128Native { destination: 4, base: 0, index: 1 })
                if profile == Profile::Map4 && !self.scaled && self.loads == 0 =>
            {
                self.loads = 1;
                self.native = true;
            }
            (Phase::Loads, Io::Load32 { destination, base, index: 1 }) if profile != Profile::Map4 => {
                let bit = match (destination, base) {
                    (0, 0) => 1,
                    (2, 2) if profile != Profile::Map => 2,
                    _ => return Err(error("load violates x/y/a register/buffer bindings")),
                };
                if self.loads & bit != 0 {
                    return Err(error("duplicate or overlapping load"));
                }
                self.loads |= bit;
            }
            (Phase::Loads, Io::WaitLoads)
                if self.loads == if matches!(profile, Profile::Map | Profile::Map4) { 1 } else { 3 } =>
            {
                self.live = match profile {
                    Profile::Map => 3,
                    Profile::Map4 => 0xff00,
                    _ => 0b11_0011,
                }; // r0l/r0h and r2l/r2h, now available after wait.
                self.phase = Phase::Compute;
            }
            (Phase::Compute, Io::Store128 { source: 4, base: 2, index: 1 })
                if profile == Profile::Map4
                    && !self.native
                    && self.arithmetic_count > 0
                    && self.live & 0xff00 == 0xff00 =>
            {
                self.phase = Phase::Stored;
            }
            (Phase::Compute, Io::Store128Native { source: 4, base: 2, index: 1 })
                if profile == Profile::Map4
                    && self.native
                    && self.arithmetic_count > 0
                    && self.live & 0xff00 == 0xff00 =>
            {
                self.phase = Phase::Stored;
            }
            (Phase::Compute, Io::Store32 { source: 0, base: 2, index: 1 })
                if profile != Profile::Map4 && self.arithmetic_count > 0 && self.live & 3 == 3 =>
            {
                self.phase = Phase::Stored;
            }
            (Phase::Stored, Io::Stop) => self.phase = Phase::Stopped,
            _ => return Err(error("invalid I/O order, pending load, unsafe store or instruction after stop")),
        }
        Ok(())
    }

    fn arithmetic(&mut self, instruction: &Arithmetic, profile: Profile) -> Result<(), Error> {
        if self.phase != Phase::Compute {
            return Err(error("arithmetic requires the explicit completed load wait"));
        }
        let destination = general_masks(instruction.destination.register, profile)?.0;
        let (mut reads, mut discarded) = (0_u16, 0_u16);
        for source in &instruction.sources {
            let (mask, discard_scope) = match source.value {
                Value::Literal(_) => (0, 0),
                Value::Register(Register::Uniform32(6)) if !matches!(profile, Profile::Map | Profile::Map4) => (0, 0),
                Value::Register(register) => general_masks(register, profile)?,
            };
            if self.live & mask != mask {
                return Err(error("read from an uninitialized or discarded register alias"));
            }
            if discarded & mask != 0 || (source.hint == Hint::Discard && reads & discard_scope != 0) {
                return Err(error("overlapping source aliases with discard hints are outside this profile"));
            }
            reads |= mask;
            if source.hint == Hint::Discard {
                // Half-register discard granularity is not established: conservatively kill both
                // halves of the containing 32-bit register, not merely the explicitly read half.
                discarded |= discard_scope;
            }
        }
        // All source reads precede destination writes. A discarded source may be overwritten here.
        self.live = (self.live & !discarded) | destination;
        self.arithmetic_count = self.arithmetic_count.saturating_add(1);
        Ok(())
    }
}

fn general_masks(register: Register, profile: Profile) -> Result<(u16, u16), Error> {
    let allowed = |word| {
        if profile == Profile::Map4 {
            (4..=7).contains(&word)
        } else {
            matches!(word, 0 | 2) || (profile == Profile::Scratch && (3..=7).contains(&word))
        }
    };
    let (index, full) = match register {
        Register::General32(word) if allowed(word) => (word.saturating_mul(2), true),
        Register::General16(index) if allowed(index / 2) => (index, false),
        _ => {
            return Err(error(
                "arithmetic register is outside the declared profile; r1 and address uniforms are protected",
            ));
        }
    };
    let scope = 3_u16.checked_shl(u32::from(index & !1)).ok_or_else(|| error("register mask overflow"))?;
    let reads = if full {
        scope
    } else {
        1_u16.checked_shl(u32::from(index)).ok_or_else(|| error("register mask overflow"))?
    };
    Ok((reads, scope))
}
