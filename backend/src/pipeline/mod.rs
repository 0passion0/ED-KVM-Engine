//! Core 5-stage ED-KVM query processing pipeline modules.

pub mod decoder;
pub mod engine;
pub mod judge;
pub mod parser;
pub mod tech_qa;

pub use decoder::LocalDualTrackDecoder;
pub use engine::{
    AnalogyDiagnostics, CheckpointSaveSummary, DeferredEvolutionJob, EdkvmEngine,
    ProcessQueryOptions, QaIngestSummary,
};
pub use judge::IntelligenceJudge;
pub use parser::{ParsedSemantics, QueryParser};
