//! Adversarial, QA Generalization, and Precision/Recall/F1 Verification Benchmarks.

pub mod cosine_baseline;
pub mod eval_suite;
pub mod precision_suite;
pub mod qa_eval;

pub use cosine_baseline::CosineSemanticCacheBaseline;
pub use eval_suite::{adversarial_benchmark_cases, run_adversarial_benchmark};
pub use precision_suite::{
    long_engineering_80_questions, long_engineering_qa_list, production_stress_pairs,
    run_precision_benchmark, PrecisionBenchmarkReport, PrecisionCaseGroup,
};
pub use qa_eval::{
    default_qa_question_list, default_qa_seed_list, normalize_qa_inputs, run_custom_qa_evaluation,
    QaEvalReport, QaPairInput, QaQuestionInput,
};
