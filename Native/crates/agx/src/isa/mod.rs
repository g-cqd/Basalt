//! AGX instruction sets.
//!
//! [`agx2`] is the G13/G14 set (M1, M2). Its structural table is generated from the reference disassembler
//! and every decoding is held to that reference by golden tests over Basalt's own compiled kernels.

pub mod agx2;
pub mod agx2_arithmetic;
pub mod agx2_assembly;
pub mod agx2_block;
pub mod agx2_dense;
pub mod agx2_edit;
pub mod agx2_immediate;
pub mod agx2_io;
pub mod agx2_kernel;
pub mod agx2_kernel_assembly;
pub mod agx2_operand;
mod agx2_table;
pub mod agx3;
pub mod table;

pub use agx2_table::SOURCE_COMMIT as AGX2_SOURCE_COMMIT;
