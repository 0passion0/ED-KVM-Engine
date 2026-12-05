//! Core 5-stage ED-KVM query processing pipeline modules.

pub mod dag;
pub mod decoder;
pub mod engine;
pub mod epistemic;
pub mod fusion;
pub mod guard;
pub mod judge;
pub mod neuro_symbolic;
pub mod parser;
pub mod resilience;
pub mod shared_cache;
pub mod singleflight;
pub mod tech_qa;

pub use dag::{
    atomize_full_response, CausalDagDecomposer, CausalDagEdge, CausalDagNode, CausalQueryDag,
    DependencyEdgeKind, VoIConfig, VoIDecision, VoIDeltaRouter,
};
pub use decoder::LocalDualTrackDecoder;
pub use engine::{
    process_query_decoupled, AnalogyDiagnostics, CheckpointSaveSummary, ConcurrencyTelemetry,
    DeferredEvolutionJob, EdkvmEngine, ProcessQueryOptions, QaIngestSummary, WAL_FILENAME,
};
pub use epistemic::{
    assess_epistemic_scope, decontextualize_followup, decouple_content_and_style,
    temporal_decay_weight, CacheTier, EpistemicAssessment, TemporalHalfLife,
};
pub use fusion::{DualTrackFusionEngine, FusedAnswer};
pub use guard::{RequestScope, SecurityGuard};
pub use judge::IntelligenceJudge;
pub use parser::{ParsedSemantics, QueryParser};
pub use resilience::{
    retry_with_backoff, ApiKeyAuthenticator, BreakerState, CircuitBreaker, CircuitBreakerSnapshot,
    TokenBucketLimiter,
};
pub use shared_cache::{
    canonical_cache_key, extract_symbolic_fingerprint, verify_symbolic_equivalence,
    AdminStatsSnapshot, InterrogativeType, SharedGatewayOutcome, SharedKvGateway,
    SymbolicFingerprint, SymbolicGuardVerdict,
};
pub use singleflight::{
    FlightTicket, InFlightSignature, LeaderGuard, SemanticSingleflight, SingleflightPayload,
    SingleflightStats,
};
