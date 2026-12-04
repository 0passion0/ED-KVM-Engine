//! Core mathematical primitives (zero external I/O).

pub mod crc;
pub mod fhrr;
pub mod sheaf;
pub mod torus_index;
pub mod ttt_memory;

pub use crc::{CalibrationPoint, ConformalRiskController, SerializedCrc};
pub use fhrr::{
    fnv1a32, wrap_phase, FhrrEncodedState, FhrrEncoder, FhrrSerializedState, Mulberry32,
};
pub use sheaf::{CellularSheafEngine, DiffusionResult, ObstructionResult, SerializedSheaf};
pub use torus_index::{TorusLshHnswIndex, TorusSearchHit, TorusSearchResult};
pub use ttt_memory::{
    DomainShardedTttMemory, SerializedDomainShardedTtt, SerializedTttShard, SurpriseTttMemory,
    TenantLoraAdapter, TttForwardResult, TttUpdateOptions, TttUpdateReport, PUBLIC_NAMESPACE,
};
