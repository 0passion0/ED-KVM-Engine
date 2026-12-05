//! Adversarial, QA Generalization, and Precision/Recall/F1 Verification Benchmarks.

pub mod concurrency_suite;
pub mod cosine_baseline;
pub mod eval_suite;
pub mod hardening_suite;
pub mod hybrid_semantic_suite;
pub mod precision_suite;
pub mod qa_eval;
pub mod v2_algo_suite;
pub mod v4_scale_suite;
pub mod zero_shot_suite;

pub use concurrency_suite::{
    run_concurrency_benchmark, ConcurrencyBenchmarkReport, DelayedOracleAdapter,
};
pub use cosine_baseline::CosineSemanticCacheBaseline;
pub use eval_suite::{adversarial_benchmark_cases, run_adversarial_benchmark};
pub use hardening_suite::{
    run_hardening_benchmark, HardeningBenchmarkReport, HardeningCaseResult, HardeningDimension,
    HardeningDimensionSummary,
};
pub use hybrid_semantic_suite::{run_hybrid_semantic_benchmark, HybridSemanticBenchmarkReport};
pub use precision_suite::{
    long_engineering_80_questions, long_engineering_qa_list, production_stress_pairs,
    run_precision_benchmark, PrecisionBenchmarkReport, PrecisionCaseGroup,
};
pub use qa_eval::{
    default_qa_question_list, default_qa_seed_list, normalize_qa_inputs, run_custom_qa_evaluation,
    QaEvalReport, QaPairInput, QaQuestionInput,
};
pub use v2_algo_suite::{run_v2_algo_benchmark, AlgoV2BenchmarkReport};
pub use v4_scale_suite::{run_v4_scale_benchmark, ScaleMemoryV4Report};
pub use zero_shot_suite::{run_zero_shot_benchmark, ZeroShotBenchmarkReport};
