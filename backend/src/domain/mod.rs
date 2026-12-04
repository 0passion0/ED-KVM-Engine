//! Domain module exporting errors, value objects, and DTO schemas.

pub mod error;
pub mod types;

pub use error::{EdkvmError, EdkvmResult};
pub use types::*;
