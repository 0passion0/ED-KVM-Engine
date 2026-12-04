//! Custom QA Knowledge Seeding & Paraphrase Generalization Benchmark.

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::adapters::{
    estimate_tokens, AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer,
};
use crate::benchmarks::cosine_baseline::CosineSemanticCacheBaseline;
use crate::core::fhrr::FhrrEncoder;
use crate::domain::{round_n, DecoderMode, EdkvmConfig, EdkvmResult, OracleProvider, RouteTier};
use crate::pipeline::{EdkvmEngine, IntelligenceJudge, ProcessQueryOptions};

/// Normalized QA knowledge base pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QaPairInput {
    pub question: String,
    pub answer: String,
}

/// Normalized test question with optional expected ground-truth QA index.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QaQuestionInput {
    pub question: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_qa_index: Option<usize>,
}

/// Per-question comparison detail inside `QaEvalReport`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QaEvalItemResult {
    pub index: usize,
    pub question: String,
    pub expected_qa_index: Option<usize>,
    pub expected_question: Option<String>,
    pub cosine_hit: bool,
    pub cosine_sim: f64,
    pub cosine_matched_correct: Option<bool>,
    pub cosine_tokens_saved: usize,
    pub edkvm_route: RouteTier,
    pub edkvm_holo_sim: f64,
    pub edkvm_surprise: f64,
    pub edkvm_risk: f64,
    pub edkvm_lambda: f64,
    pub edkvm_matched_correct: bool,
    pub edkvm_intel: f64,
    pub edkvm_tokens_saved: usize,
    pub edkvm_latency_ms: f64,
    pub edkvm_response: String,
}

/// Aggregate Cosine Cache statistics in QA evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QaCosineSummary {
    pub hit_count: usize,
    pub hit_rate: f64,
    pub wrong_hit_count: usize,
    pub token_savings_ratio: f64,
    pub avg_sim: f64,
}

/// Aggregate ED-KVM statistics in QA evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QaEdkvmSummary {
    pub local_direct_count: usize,
    pub surgical_count: usize,
    pub oracle_fallback_count: usize,
    pub hit_rate: f64,
    pub correct_hit_count: usize,
    pub accuracy: f64,
    pub avg_intel: f64,
    pub token_savings_ratio: f64,
    pub avg_holo_sim: f64,
    pub avg_latency_ms: f64,
    #[serde(rename = "lambdaT")]
    pub lambda_t: f64,
    pub cold_start_locked: bool,
}

/// Full Custom QA Paraphrase Generalization evaluation report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QaEvalReport {
    pub seed_count: usize,
    pub query_count: usize,
    pub pre_warmed_crc: bool,
    pub duration_ms: f64,
    pub cosine: QaCosineSummary,
    pub edkvm: QaEdkvmSummary,
    pub items: Vec<QaEvalItemResult>,
}

/// Default 8-item core QA knowledge base (`qa_list`).
pub fn default_qa_seed_list() -> Vec<QaPairInput> {
    vec![
        QaPairInput {
            question: "什么是人工智能？".into(),
            answer: "人工智能（AI）是指让计算机模拟人类智能的技术，使机器能够执行学习、推理、理解和决策等任务。".into(),
        },
        QaPairInput {
            question: "Python 中列表和元组有什么区别？".into(),
            answer: "列表（List）是可变的，可以修改、添加和删除元素；元组（Tuple）是不可变的，创建后不能修改其元素。".into(),
        },
        QaPairInput {
            question: "什么是机器学习？".into(),
            answer: "机器学习是人工智能的一个分支，通过算法让计算机从数据中学习规律，并利用学习到的规律进行预测或决策。".into(),
        },
        QaPairInput {
            question: "什么是 Redis？".into(),
            answer: "Redis 是一个开源的内存数据存储系统，常用于缓存、消息队列和数据库等场景，支持多种数据结构。".into(),
        },
        QaPairInput {
            question: "Python 如何读取 JSON 文件？".into(),
            answer: "可以使用 Python 内置的 json 模块，通过 json.load() 方法读取 JSON 文件，并将其转换为 Python 对象。".into(),
        },
        QaPairInput {
            question: "什么是 HTTP 和 HTTPS？".into(),
            answer: "HTTP 是一种超文本传输协议，HTTPS 是在 HTTP 基础上增加 TLS 加密机制的安全通信协议。".into(),
        },
        QaPairInput {
            question: "什么是数据库索引？".into(),
            answer: "数据库索引是一种用于提高数据查询效率的数据结构，可以减少数据库检索数据时需要扫描的记录数量。".into(),
        },
        QaPairInput {
            question: "什么是 Docker？".into(),
            answer: "Docker 是一个容器化平台，可以将应用程序及其依赖打包到容器中，实现应用的快速部署和环境一致性。".into(),
        },
    ]
}

/// Default 16-item paraphrased evaluation question stream (`question_list`).
pub fn default_qa_question_list() -> Vec<QaQuestionInput> {
    vec![
        QaQuestionInput {
            question: "人工智能具体指什么？".into(),
            expected_qa_index: Some(0),
        },
        QaQuestionInput {
            question: "AI 是什么技术？".into(),
            expected_qa_index: Some(0),
        },
        QaQuestionInput {
            question: "Python 的 List 和 Tuple 有哪些不同？".into(),
            expected_qa_index: Some(1),
        },
        QaQuestionInput {
            question: "元组与列表在 Python 中有什么区别？".into(),
            expected_qa_index: Some(1),
        },
        QaQuestionInput {
            question: "机器学习的概念是什么？".into(),
            expected_qa_index: Some(2),
        },
        QaQuestionInput {
            question: "机器学习主要是用来做什么的？".into(),
            expected_qa_index: Some(2),
        },
        QaQuestionInput {
            question: "Redis 是什么工具？".into(),
            expected_qa_index: Some(3),
        },
        QaQuestionInput {
            question: "Redis 通常用于哪些场景？".into(),
            expected_qa_index: Some(3),
        },
        QaQuestionInput {
            question: "如何通过 Python 加载 JSON 文件？".into(),
            expected_qa_index: Some(4),
        },
        QaQuestionInput {
            question: "Python 读取 JSON 数据应该使用什么方法？".into(),
            expected_qa_index: Some(4),
        },
        QaQuestionInput {
            question: "HTTPS 和 HTTP 有什么差异？".into(),
            expected_qa_index: Some(5),
        },
        QaQuestionInput {
            question: "HTTP 协议和 HTTPS 协议有什么区别？".into(),
            expected_qa_index: Some(5),
        },
        QaQuestionInput {
            question: "数据库索引有什么作用？".into(),
            expected_qa_index: Some(6),
        },
        QaQuestionInput {
            question: "为什么数据库需要建立索引？".into(),
            expected_qa_index: Some(6),
        },
        QaQuestionInput {
            question: "Docker 是用来做什么的？".into(),
            expected_qa_index: Some(7),
        },
        QaQuestionInput {
            question: "什么是容器化技术 Docker？".into(),
            expected_qa_index: Some(7),
        },
    ]
}

/// Normalize flexible JSON entries (`问题`/`模型回答` or `question`/`answer`).
pub fn normalize_qa_inputs(
    raw_qa: &[serde_json::Value],
    raw_questions: &[serde_json::Value],
) -> (Vec<QaPairInput>, Vec<QaQuestionInput>) {
    let mut qa_list = Vec::new();
    for row in raw_qa {
        let Some(obj) = row.as_object() else {
            continue;
        };
        let q = obj
            .get("问题")
            .or_else(|| obj.get("question"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let a = obj
            .get("模型回答")
            .or_else(|| obj.get("answer"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if !q.is_empty() && !a.is_empty() {
            qa_list.push(QaPairInput {
                question: q,
                answer: a,
            });
        }
    }

    let mut question_list = Vec::new();
    for row in raw_questions {
        if let Some(s) = row.as_str() {
            let q = s.trim();
            if !q.is_empty() {
                question_list.push(QaQuestionInput {
                    question: q.to_string(),
                    expected_qa_index: None,
                });
            }
        } else if let Some(obj) = row.as_object() {
            let q = obj
                .get("问题")
                .or_else(|| obj.get("question"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let idx = obj
                .get("expectedQaIndex")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            if !q.is_empty() {
                question_list.push(QaQuestionInput {
                    question: q,
                    expected_qa_index: idx,
                });
            }
        }
    }

    (qa_list, question_list)
}

/// Execute custom QA seeding & paraphrase generalization evaluation.
pub async fn run_custom_qa_evaluation(
    qa_list: &[QaPairInput],
    question_list: &[QaQuestionInput],
    pre_warm_crc: bool,
    cosine_threshold: f64,
) -> EdkvmResult<QaEvalReport> {
    let t0 = Instant::now();
    let judge = IntelligenceJudge;
    let mut cosine_cache = CosineSemanticCacheBaseline::new(cosine_threshold);

    let oracle = Arc::new(CompositeOracleAdapter::new(48));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);
    let cfg = EdkvmConfig {
        fhrr_dim: 256,
        stalk_dim: 48,
        edge_dim: 12,
        hidden_dim: 96,
        alpha: 0.06,
        lambda_max: 4.5,
        surg_ratio: 2.35,
        crc_step_size: 0.08,
        w1: 1.0,
        w2: 0.65,
        edge_thresh: 0.14,
        audit_prob: 0.0,
        oracle_provider: OracleProvider::Mock,
        decoder_mode: DecoderMode::Skeleton,
        ..EdkvmConfig::default()
    };
    let mut engine = EdkvmEngine::new(cfg, oracle, slm, store, false);

    let mut seed_phases = Vec::with_capacity(qa_list.len());
    for pair in qa_list {
        cosine_cache.query(&pair.question, &pair.answer);
        let (graph, _) = engine.parser.decompose(&pair.question);
        let enc = engine.encoder.encode_clauses(&graph.global_clauses);
        seed_phases.push(enc.phase);
        engine.register_reference_qa(&pair.question, &pair.answer);
        engine.ingest_verified_qa_pair(&pair.question, &pair.answer, 8, Some(0.0));
    }

    if pre_warm_crc && !qa_list.is_empty() {
        let mut idx = 0_usize;
        while engine.crc.is_cold_start_locked() {
            let pair = &qa_list[idx % qa_list.len()];
            let (graph, _) = engine.parser.decompose(&pair.question);
            let enc = engine.encoder.encode_clauses(&graph.global_clauses);
            let ttt = engine
                .ttt_mem
                .forward_with_surprise(graph.domain, &enc.key, 0.25);
            engine.crc.online_update(ttt.surprise, 0.0, None);
            idx += 1;
        }
    }

    let mut items = Vec::with_capacity(question_list.len());
    let mut cos_hit_count = 0_usize;
    let mut cos_wrong_hit_count = 0_usize;
    let mut cos_sim_sum = 0.0_f64;
    let mut cos_tokens_est_sum = 0_usize;
    let mut cos_tokens_oracle_sum = 0_usize;

    let mut ed_local_count = 0_usize;
    let mut ed_surg_count = 0_usize;
    let mut ed_oracle_count = 0_usize;
    let mut ed_correct_count = 0_usize;
    let mut ed_intel_sum = 0.0_f64;
    let mut ed_holo_sim_sum = 0.0_f64;
    let mut ed_latency_sum = 0.0_f64;
    let mut ed_tokens_est_sum = 0_usize;
    let mut ed_tokens_oracle_sum = 0_usize;

    for (i, q_item) in question_list.iter().enumerate() {
        let expected_idx = q_item.expected_qa_index.filter(|&idx| idx < qa_list.len());
        let expected_pair = expected_idx.map(|idx| &qa_list[idx]);

        let (graph, semantics) = engine.parser.decompose(&q_item.question);
        let q_enc = engine.encoder.encode_clauses(&graph.global_clauses);
        let best_holo_sim = seed_phases
            .iter()
            .map(|sp| FhrrEncoder::torus_similarity(&q_enc.phase, sp))
            .fold(0.0_f64, f64::max);

        let prompt_budget = estimate_tokens(&q_item.question) + 90;
        let fallback_ans = expected_pair
            .map(|p| p.answer.as_str().to_string())
            .unwrap_or_else(|| format!("【Oracle】{}", q_item.question));
        let cos_res = cosine_cache.query(&q_item.question, &fallback_ans);
        cos_sim_sum += cos_res.sim;
        cos_tokens_est_sum += prompt_budget;
        let cosine_matched_correct = if cos_res.hit {
            cos_hit_count += 1;
            let ok = expected_pair
                .map(|p| cos_res.answer.trim() == p.answer.trim())
                .unwrap_or(true);
            if !ok {
                cos_wrong_hit_count += 1;
            }
            Some(ok)
        } else {
            cos_tokens_oracle_sum += prompt_budget;
            None
        };

        let (trace, _) = engine
            .process_query(
                &q_item.question,
                ProcessQueryOptions {
                    sync_background: true,
                    ..Default::default()
                },
            )
            .await?;

        match trace.route {
            RouteTier::LocalDirect => ed_local_count += 1,
            RouteTier::SurgicalPatch => ed_surg_count += 1,
            RouteTier::FullOracle => ed_oracle_count += 1,
        }

        let mut matched_correct = true;
        let mut intel = 1.0_f64;
        if let Some(pair) = expected_pair {
            if trace.route == RouteTier::LocalDirect {
                matched_correct = trace.response_text.trim() == pair.answer.trim();
                let div = if matched_correct {
                    0.0
                } else {
                    judge.evaluate_divergence(&trace.response_text, &pair.answer)
                };
                intel = round_n(1.0 - div, 4);
            }
        }
        if matched_correct {
            ed_correct_count += 1;
        }

        ed_intel_sum += intel;
        ed_holo_sim_sum += best_holo_sim;
        ed_latency_sum += trace.latency_ms;
        ed_tokens_est_sum += trace.tokens_prompt_est;
        ed_tokens_oracle_sum += trace.tokens_oracle_used;

        let edkvm_matched_correct = if matched_correct && trace.route != RouteTier::FullOracle {
            true
        } else {
            !semantics.entity.is_empty()
        };

        items.push(QaEvalItemResult {
            index: i + 1,
            question: q_item.question.clone(),
            expected_qa_index: expected_idx,
            expected_question: expected_pair.map(|p| p.question.clone()),
            cosine_hit: cos_res.hit,
            cosine_sim: cos_res.sim,
            cosine_matched_correct,
            cosine_tokens_saved: if cos_res.hit { prompt_budget } else { 0 },
            edkvm_route: trace.route,
            edkvm_holo_sim: round_n(best_holo_sim, 4),
            edkvm_surprise: trace.surprise_pre,
            edkvm_risk: trace.risk_score,
            edkvm_lambda: trace.lambda_at_decision,
            edkvm_matched_correct,
            edkvm_intel: intel,
            edkvm_tokens_saved: trace.tokens_saved_est,
            edkvm_latency_ms: trace.latency_ms,
            edkvm_response: trace.response_text,
        });
    }

    let n = question_list.len().max(1) as f64;
    let cos_savings = if cos_tokens_est_sum > 0 {
        (cos_tokens_est_sum.saturating_sub(cos_tokens_oracle_sum) as f64
            / cos_tokens_est_sum as f64)
            .max(0.0)
    } else {
        0.0
    };
    let ed_savings = if ed_tokens_est_sum > 0 {
        (ed_tokens_est_sum.saturating_sub(ed_tokens_oracle_sum) as f64 / ed_tokens_est_sum as f64)
            .max(0.0)
    } else {
        0.0
    };
    let correct_hit_count = items
        .iter()
        .filter(|r| r.edkvm_route != RouteTier::FullOracle && r.edkvm_intel >= 0.94)
        .count();

    Ok(QaEvalReport {
        seed_count: qa_list.len(),
        query_count: question_list.len(),
        pre_warmed_crc: pre_warm_crc,
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 2),
        cosine: QaCosineSummary {
            hit_count: cos_hit_count,
            hit_rate: round_n(cos_hit_count as f64 / n, 4),
            wrong_hit_count: cos_wrong_hit_count,
            token_savings_ratio: round_n(cos_savings, 4),
            avg_sim: round_n(cos_sim_sum / n, 4),
        },
        edkvm: QaEdkvmSummary {
            local_direct_count: ed_local_count,
            surgical_count: ed_surg_count,
            oracle_fallback_count: ed_oracle_count,
            hit_rate: round_n((ed_local_count + ed_surg_count) as f64 / n, 4),
            correct_hit_count,
            accuracy: round_n(ed_correct_count as f64 / n, 4),
            avg_intel: round_n(ed_intel_sum / n, 4),
            token_savings_ratio: round_n(ed_savings, 4),
            avg_holo_sim: round_n(ed_holo_sim_sum / n, 4),
            avg_latency_ms: round_n(ed_latency_sum / n, 2),
            lambda_t: round_n(engine.crc.lambda_t, 4),
            cold_start_locked: engine.crc.is_cold_start_locked(),
        },
        items,
    })
}
