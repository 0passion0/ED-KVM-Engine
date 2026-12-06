//! Core mathematical primitives (zero external I/O).

pub mod crc;
pub mod dense_embedder;
pub mod fhrr;
pub mod sheaf;
pub mod torus_index;
pub mod ttt_memory;
pub mod wtinylfu;

pub use crc::{
    calibrate_conditional_hit_threshold, evaluate_conditional_hit_bound, CalibrationPoint,
    ConditionalCrcStatus, ConditionalHitCrcBound, ConditionalHitCrcController,
    ConformalRiskController, HitRoutePath, SerializedCrc,
};
pub use dense_embedder::{
    dense_cosine_similarity, lift_dense_to_torus, project_external_embedding,
    update_dense_centroid, LightweightDenseEmbedder, DENSE_EMBED_DIM,
};
pub use fhrr::{
    fnv1a32, wrap_phase, FhrrEncodedState, FhrrEncoder, FhrrSerializedState, Mulberry32,
};
pub use sheaf::{CellularSheafEngine, DiffusionResult, ObstructionResult, SerializedSheaf};
pub use torus_index::{TorusLshHnswIndex, TorusSearchHit, TorusSearchResult};
pub use ttt_memory::{
    DomainShardedTttMemory, SerializedDomainShardedTtt, SerializedTttShard, SurpriseTttMemory,
    TenantLoraAdapter, TttForwardResult, TttUpdateOptions, TttUpdateReport, PUBLIC_NAMESPACE,
};
pub use wtinylfu::{AdmissionOutcome, CountMinSketch4, LifecycleStats, WTinyLfuPolicy};
