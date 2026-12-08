//! Core ED-KVM query processing pipeline modules (Phase 6: Zero-Lexicon Pure Math & Neural Kernel).

pub mod dag;
pub mod decoder;
pub mod engine;
pub mod epistemic;
pub mod fusion;
pub mod guard;
pub mod judge;
pub mod latent_probes;
pub mod neuro_symbolic;
pub mod parser;
pub mod reranker;
pub mod resilience;
pub mod roi_gate;
pub mod shared_cache;
pub mod singleflight;
pub mod subword_math;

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
pub use guard::{
    canonical_json_string, canonicalize_json_value, compute_canonical_trajectory_key,
    compute_soft_risk_vector, evaluate_hard_vetoes, extract_symbolic_fingerprint,
    rebind_fresh_tool_call_ids, sha256_hex, verify_symbolic_equivalence, HardVetoReason,
    L2WriteRejectionReason, RequestScope, RiskFusionWeights, SecurityGuard, SoftRiskVector,
    SymbolicFingerprint, SymbolicGuardVerdict, WriteAdmissionGuard, WriteAdmissionVerdict,
};
pub use judge::IntelligenceJudge;
pub use latent_probes::{LatentProbeScores, LatentProbes, OnlineDriftHalfLifeTracker};
pub use parser::{ParsedSemantics, QueryParser, TopicAtom};
pub use reranker::{CrossEncoderScore, GreyZoneReranker, RerankerConfig, RerankerStats};
pub use resilience::{
    retry_with_backoff, ApiKeyAuthenticator, BreakerState, CircuitBreaker, CircuitBreakerSnapshot,
    TokenBucketLimiter,
};
pub use roi_gate::{
    estimate_grey_zone_hit_prob, infer_model_pricing_usd_per_1m, CostAwareRoiGate, RoiGateConfig,
    RoiGateDecision, RoiGateStats,
};
pub use shared_cache::{
    canonical_cache_key, AdminStatsSnapshot, DagNodeDiagnostic, DagPreviewDiagnostics,
    EvalOracleEntry, RejectionBreakdown, SharedGatewayOutcome, SharedKvGateway, SharedStreamPlan,
    SharedStreamSubscription,
};
pub use singleflight::{
    FlightTicket, InFlightSignature, SemanticSingleflight, SingleflightEvent, SingleflightPayload,
    SingleflightStats,
};
pub use subword_math::SparseToken;
