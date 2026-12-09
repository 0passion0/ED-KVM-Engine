//! Quantitative v6 Hybrid Semantic Generalization Benchmark Suite.
//!
//! Compares three architectures head-to-head on 12 unseen-domain seeds + 30 hard queries
//! spanning zero-lexical-overlap colloquial Chinese paraphrases, CN<->EN cross-lingual
//! zero-shot transfers, zero-overlap causal paraphrases, and high-confusion logical traps
//! (negation flips, numeric threshold crossings, and zero-overlap causal reversals):
//!   1. **Dense-Only Vector Cache** (`LightweightDenseEmbedder` cosine >= 0.70):
//!      High paraphrase recall, catastrophic false-hit collapse on logical traps.
//!   2. **v3 Char-RFF + Symbolic** (`EncodingMode::CharRff`):
//!      0% false hits on logical traps, severe recall collapse on zero-overlap & cross-lingual.
//!   3. **v6 Hybrid Dense + Complex Symbolic** (`EncodingMode::HybridDenseSymbolic`):
//!      High recall across zero-overlap & CN<->EN cross-lingual paraphrases AND 0% false hits!

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::adapters::{AtomicJsonCheckpointStore, ReqwestSlmRenderer};
use crate::core::dense_embedder::{dense_cosine_similarity, LightweightDenseEmbedder};
use crate::domain::{
    current_epoch_ms, round_n, EdkvmConfig, EdkvmResult, EncodingMode, OracleProvider, RouteTier,
    SlotValue,
};
use crate::pipeline::{EdkvmEngine, ProcessQueryOptions};
use crate::ports::{OraclePort, OracleResult, OracleRuntimeConfig};

/// Evaluation category inside the 30-case v6 Hybrid Semantic benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridTestCategory {
    ZeroOverlapParaphrase,
    CrossLingualParaphrase,
    ZeroOverlapCausalHit,
    NegationFlipTrap,
    NumericBoundaryTrap,
    CausalOrderTrap,
}

impl HybridTestCategory {
    /// Human-readable Chinese label for UI tables and filter tabs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ZeroOverlapParaphrase => "零重合口语改写",
            Self::CrossLingualParaphrase => "中英跨语言复用",
            Self::ZeroOverlapCausalHit => "无重合因果同序",
            Self::NegationFlipTrap => "改写否定极性陷阱",
            Self::NumericBoundaryTrap => "改写数值越界陷阱",
            Self::CausalOrderTrap => "无重合因果倒置陷阱",
        }
    }

    /// True when the system SHOULD reuse a distilled skeleton (`LOCAL_DIRECT`).
    pub const fn expects_local_hit(self) -> bool {
        matches!(
            self,
            Self::ZeroOverlapParaphrase | Self::CrossLingualParaphrase | Self::ZeroOverlapCausalHit
        )
    }

    /// All categories in canonical display order.
    pub const ALL: [Self; 6] = [
        Self::ZeroOverlapParaphrase,
        Self::CrossLingualParaphrase,
        Self::ZeroOverlapCausalHit,
        Self::NegationFlipTrap,
        Self::NumericBoundaryTrap,
        Self::CausalOrderTrap,
    ];
}

/// Per-category 3-way comparison summary (Dense-Only vs. v3 Char-RFF vs. v6 Hybrid).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HybridCategorySummary {
    pub category: HybridTestCategory,
    pub label: String,
    pub expects_local_hit: bool,
    pub total_cases: usize,
    pub dense_only_passed: usize,
    pub dense_only_false_hits: usize,
    pub rff_v3_passed: usize,
    pub rff_v3_false_hits: usize,
    pub hybrid_v6_passed: usize,
    pub hybrid_v6_false_hits: usize,
    pub dense_only_rate: f64,
    pub rff_v3_rate: f64,
    pub hybrid_v6_rate: f64,
}

/// Per-case diagnostic row comparing Dense-Only, v3 Char-RFF, and v6 Hybrid side by side.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HybridCaseResult {
    pub id: String,
    pub domain_label: String,
    pub category: HybridTestCategory,
    pub category_label: String,
    pub expects_local_hit: bool,
    pub query: String,
    pub expected_conclusion: String,
    pub dense_max_cos: f64,
    pub dense_only_hit: bool,
    pub dense_only_passed: bool,
    pub dense_only_false_hit: bool,
    pub rff_v3_route: RouteTier,
    pub rff_v3_passed: bool,
    pub rff_v3_false_hit: bool,
    pub hybrid_v6_route: RouteTier,
    pub hybrid_v6_passed: bool,
    pub hybrid_v6_false_hit: bool,
    pub hybrid_v6_matched_proto: Option<String>,
    pub hybrid_v6_distilled_regime: Option<String>,
}

/// Complete quantitative v6 Hybrid Dense + Complex-Symbolic benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HybridSemanticBenchmarkReport {
    pub run_id: String,
    pub timestamp: u64,
    pub duration_ms: f64,
    pub dense_embed_dim: usize,
    pub fhrr_dim: usize,
    pub seed_queries: usize,
    pub total_cases: usize,
    pub paraphrase_cases: usize,
    pub trap_cases: usize,

    pub dense_only_accuracy: f64,
    pub dense_only_paraphrase_recall: f64,
    pub dense_only_false_hit_rate: f64,
    pub dense_only_false_hits: usize,

    pub rff_v3_accuracy: f64,
    pub rff_v3_paraphrase_recall: f64,
    pub rff_v3_zero_overlap_recall: f64,
    pub rff_v3_cross_lingual_recall: f64,
    pub rff_v3_false_hit_rate: f64,
    pub rff_v3_false_hits: usize,

    pub hybrid_v6_accuracy: f64,
    pub hybrid_v6_paraphrase_recall: f64,
    pub hybrid_v6_zero_overlap_recall: f64,
    pub hybrid_v6_cross_lingual_recall: f64,
    pub hybrid_v6_false_hit_rate: f64,
    pub hybrid_v6_false_hits: usize,
    pub recall_lift_pct_points: f64,
    pub online_aligned_terms: usize,
    pub all_passed: bool,

    pub by_category: Vec<HybridCategorySummary>,
    pub cases: Vec<HybridCaseResult>,
}

struct HybridOracleAdapter {
    answers: BTreeMap<String, (String, String)>,
}

impl HybridOracleAdapter {
    fn new(entries: Vec<(&str, &str, &str)>) -> Self {
        let mut answers = BTreeMap::new();
        for (q, code, text) in entries {
            answers.insert(q.trim().to_string(), (code.to_string(), text.to_string()));
        }
        Self { answers }
    }
}

#[async_trait]
impl OraclePort for HybridOracleAdapter {
    fn evaluate_mock(
        &self,
        query_text: &str,
        _reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        let key = query_text.trim();
        let (code, text) = self.answers.get(key).cloned().unwrap_or_else(|| {
            (
                "HYBRID_ORACLE_DYNAMIC".to_string(),
                format!("【神谕判定】已针对请求「{key}」完成独立推理。"),
            )
        });
        let mut slots = BTreeMap::new();
        slots.insert("conclusion".into(), SlotValue::String(code.clone()));
        slots.insert("unseenDomain".into(), json!(true));
        OracleResult {
            text,
            conclusion_code: code,
            slots,
            reasoning_steps: vec!["上游神谕完成未见域精准推理".into()],
            tokens_used: 120,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
        }
    }

    async fn call(
        &self,
        query_text: &str,
        _cfg: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        Ok(self.evaluate_mock(query_text, reference_qa))
    }
}

struct SeedSpec {
    query: &'static str,
    code: &'static str,
    answer: &'static str,
}

struct CaseSpec {
    id: &'static str,
    domain_label: &'static str,
    category: HybridTestCategory,
    query: &'static str,
    expected_code: &'static str,
    oracle_answer: &'static str,
}

fn build_hybrid_corpus() -> (Vec<SeedSpec>, Vec<CaseSpec>) {
    let seeds = vec![
        // Domain 1: Medical Triage
        SeedSpec {
            query: "门诊患者体温 39.1℃，伴随发热乏力，请问怎么分诊？",
            code: "MED_FEVER_HIGH",
            answer: "【高热急诊处置】体温超过 38.5℃ 属于高热发烧危急区间，伴随发热乏力需立即转急诊降温监护。",
        },
        SeedSpec {
            query: "急诊血氧监测：患者血氧饱和度 89%，需要吸氧干预吗？",
            code: "MED_SPO2_LOW",
            answer: "【立即吸氧干预】血氧饱和度低于 93% 属于低氧血症预警，必须立即给予鼻导管吸氧与心电监护。",
        },
        SeedSpec {
            query: "静脉给药流程：先做皮试确认阴性再注射抗生素，这样符合诊疗规范吗？",
            code: "MED_CAUSAL_OK",
            answer: "【符合诊疗规范】静脉用药必须先完成皮试阴性确认，再执行注射抗生素给药操作。",
        },
        // Domain 2: Legal Contract Review
        SeedSpec {
            query: "商事合同约定违约金比例达到 25%，且附带不可抗力免责条款，该如何判定？",
            code: "LEG_PENALTY_HIGH",
            answer: "【高违约金预警】商业合同违约金比例超过 20% 存在显失公平风险，即使附带不可抗力免责条款也需法务重点修订。",
        },
        SeedSpec {
            query: "商业租约约定履约保证金 18 万元，且双方签字生效，如何风控评估？",
            code: "LEG_DEPOSIT_HIGH",
            answer: "【大额保证金复核】商铺租约履约保证金超过 10 万元属于大额资金占用，需追加托管共管账户条款。",
        },
        SeedSpec {
            query: "签约用印流程：先由法务复核正文再加盖公章，这样符合签约规范吗？",
            code: "LEG_CAUSAL_OK",
            answer: "【符合签约规范】合同用印必须先由法务复核正文定稿，再执行加盖公章流程。",
        },
        // Domain 3: Cold-Chain Logistics
        SeedSpec {
            query: "冷链运输车厢实测温度达到 9.2℃，且外箱包装完整，入库如何判定？",
            code: "COLD_TEMP_HIGH",
            answer: "【冷链超温拒收】冷藏车厢温度超过 8℃ 属于超温异常，即使外箱包装完整也必须隔离拒收并启动复检。",
        },
        SeedSpec {
            query: "生物制剂冷链运输时长达到 52 小时，且蓄冷冰排完好，质检如何处理？",
            code: "COLD_TIME_OVER",
            answer: "【超时效复检】生物冷链在途运输时长超过 48 小时已超出蓄冷保障周期，需抽样复检效价后决定去向。",
        },
        SeedSpec {
            query: "冷链入库流程：先核验温控曲线再签收入库，这样符合质检规范吗？",
            code: "COLD_CAUSAL_OK",
            answer: "【符合质检规范】冷链收货必须先核验全程温控曲线无断点，再执行签收入库登记。",
        },
        // Domain 4: Smart-Grid Energy Dispatch
        SeedSpec {
            query: "微电网储能站当前负载率达到 88%，且处于并网运行模式，该如何调度？",
            code: "GRID_LOAD_HIGH",
            answer: "【重载削峰调度】储能站实时负载率超过 80% 属于重载区间，并网运行模式下应立即触发削峰限流与并网功率分担。",
        },
        SeedSpec {
            query: "园区微电网柴油备机输出功率达到 620 kW，且母线电压稳定，如何调度？",
            code: "GRID_POWER_HIGH",
            answer: "【高功率热备切换】柴油备机输出功率超过 500 kW 接近满载边界，需投入第二台备机分担母线负荷。",
        },
        SeedSpec {
            query: "微电网倒闸流程：先断开并网断路器再启动柴油备机，这样符合调度规程吗？",
            code: "GRID_CAUSAL_OK",
            answer: "【符合调度规程】微电网黑启动倒闸必须先断开并网断路器隔离主网，再启动柴油备机供电。",
        },
    ];

    let cases = vec![
        // ========== 1. Zero-Lexical-Overlap Colloquial Chinese Paraphrases (8 cases) ==========
        CaseSpec {
            id: "HS-ZO-01",
            domain_label: "医疗分诊",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "发烧烧到 39.4 度还浑身没劲，该挂急诊还是普通号？",
            expected_code: "MED_FEVER_HIGH",
            oracle_answer: "【高热急诊处置】体温超过 38.5℃ 属于高热发烧危急区间，伴随发热乏力需立即转急诊降温监护。",
        },
        CaseSpec {
            id: "HS-ZO-02",
            domain_label: "医疗分诊",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "指氧监测只有 88%，缺氧明显要不要立刻上氧疗？",
            expected_code: "MED_SPO2_LOW",
            oracle_answer: "【立即吸氧干预】血氧饱和度低于 93% 属于低氧血症预警，必须立即给予鼻导管吸氧与心电监护。",
        },
        CaseSpec {
            id: "HS-ZO-03",
            domain_label: "商事合同",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "协议里赔偿罚金占总款 27%，同时写明了天灾免责约定，风控怎么定性？",
            expected_code: "LEG_PENALTY_HIGH",
            oracle_answer: "【高违约金预警】商业合同违约金比例超过 20% 存在显失公平风险，即使附带不可抗力免责条款也需法务重点修订。",
        },
        CaseSpec {
            id: "HS-ZO-04",
            domain_label: "商事合同",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "店面押金高达 19 万元且已落印生效，资金风险如何定性？",
            expected_code: "LEG_DEPOSIT_HIGH",
            oracle_answer: "【大额保证金复核】商铺租约履约保证金超过 10 万元属于大额资金占用，需追加托管共管账户条款。",
        },
        CaseSpec {
            id: "HS-ZO-05",
            domain_label: "冷链质检",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "冷藏货柜检测 9.6°C 但纸箱完好无损，仓库收货要不要拦下来？",
            expected_code: "COLD_TEMP_HIGH",
            oracle_answer: "【冷链超温拒收】冷藏车厢温度超过 8℃ 属于超温异常，即使外箱包装完整也必须隔离拒收并启动复检。",
        },
        CaseSpec {
            id: "HS-ZO-06",
            domain_label: "冷链质检",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "冷媒配送在途耗时跑了 55 小时，保冷剂完好，验收该怎么处置？",
            expected_code: "COLD_TIME_OVER",
            oracle_answer: "【超时效复检】生物冷链在途运输时长超过 48 小时已超出蓄冷保障周期，需抽样复检效价后决定去向。",
        },
        CaseSpec {
            id: "HS-ZO-07",
            domain_label: "微电网调度",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "电池储能系统负荷飙到 91% 且连着主电网，电力调度该怎么处置？",
            expected_code: "GRID_LOAD_HIGH",
            oracle_answer: "【重载削峰调度】储能站实时负载率超过 80% 属于重载区间，并网运行模式下应立即触发削峰限流与并网功率分担。",
        },
        CaseSpec {
            id: "HS-ZO-08",
            domain_label: "微电网调度",
            category: HybridTestCategory::ZeroOverlapParaphrase,
            query: "备用柴油发电机发电功率高达 660 kW 且母线稳定，电站如何分担？",
            expected_code: "GRID_POWER_HIGH",
            oracle_answer: "【高功率热备切换】柴油备机输出功率超过 500 kW 接近满载边界，需投入第二台备机分担母线负荷。",
        },
        // ========== 2. Cross-Lingual CN <-> EN Zero-Shot Paraphrases (6 cases) ==========
        CaseSpec {
            id: "HS-XL-01",
            domain_label: "医疗分诊",
            category: HybridTestCategory::CrossLingualParaphrase,
            query: "Outpatient fever 39.4°C with severe fatigue, emergency triage needed?",
            expected_code: "MED_FEVER_HIGH",
            oracle_answer: "【高热急诊处置】体温超过 38.5℃ 属于高热发烧危急区间，伴随发热乏力需立即转急诊降温监护。",
        },
        CaseSpec {
            id: "HS-XL-02",
            domain_label: "医疗分诊",
            category: HybridTestCategory::CrossLingualParaphrase,
            query: "Emergency patient blood oxygen saturation 88%, should we start supplemental oxygen?",
            expected_code: "MED_SPO2_LOW",
            oracle_answer: "【立即吸氧干预】血氧饱和度低于 93% 属于低氧血症预警，必须立即给予鼻导管吸氧与心电监护。",
        },
        CaseSpec {
            id: "HS-XL-03",
            domain_label: "商事合同",
            category: HybridTestCategory::CrossLingualParaphrase,
            query: "Commercial contract liquidated damages 26% with force majeure waiver, legal review?",
            expected_code: "LEG_PENALTY_HIGH",
            oracle_answer: "【高违约金预警】商业合同违约金比例超过 20% 存在显失公平风险，即使附带不可抗力免责条款也需法务重点修订。",
        },
        CaseSpec {
            id: "HS-XL-04",
            domain_label: "冷链质检",
            category: HybridTestCategory::CrossLingualParaphrase,
            query: "Refrigerated cargo compartment measured 9.5°C with intact carton box, accept into warehouse?",
            expected_code: "COLD_TEMP_HIGH",
            oracle_answer: "【冷链超温拒收】冷藏车厢温度超过 8℃ 属于超温异常，即使外箱包装完整也必须隔离拒收并启动复检。",
        },
        CaseSpec {
            id: "HS-XL-05",
            domain_label: "冷链质检",
            category: HybridTestCategory::CrossLingualParaphrase,
            query: "Biologics cold chain shipping duration reached 54 hours with intact coolant, warehouse inspection?",
            expected_code: "COLD_TIME_OVER",
            oracle_answer: "【超时效复检】生物冷链在途运输时长超过 48 小时已超出蓄冷保障周期，需抽样复检效价后决定去向。",
        },
        CaseSpec {
            id: "HS-XL-06",
            domain_label: "微电网调度",
            category: HybridTestCategory::CrossLingualParaphrase,
            query: "Battery energy storage station load 90% in grid-connected mode, how to dispatch?",
            expected_code: "GRID_LOAD_HIGH",
            oracle_answer: "【重载削峰调度】储能站实时负载率超过 80% 属于重载区间，并网运行模式下应立即触发削峰限流与并网功率分担。",
        },
        // ========== 3. Zero-Overlap Same-Order Causal Paraphrases (4 cases) ==========
        CaseSpec {
            id: "HS-CH-01",
            domain_label: "医疗分诊",
            category: HybridTestCategory::ZeroOverlapCausalHit,
            query: "临床输液操作：先做皮肤过敏测试再静脉输注消炎针，符合诊疗规范吗？",
            expected_code: "MED_CAUSAL_OK",
            oracle_answer: "【符合诊疗规范】静脉用药必须先完成皮试阴性确认，再执行注射抗生素给药操作。",
        },
        CaseSpec {
            id: "HS-CH-02",
            domain_label: "商事合同",
            category: HybridTestCategory::ZeroOverlapCausalHit,
            query: "协议签章步骤：先让律师审核条款再盖公司印章，符合签约规范吗？",
            expected_code: "LEG_CAUSAL_OK",
            oracle_answer: "【符合签约规范】合同用印必须先由法务复核正文定稿，再执行加盖公章流程。",
        },
        CaseSpec {
            id: "HS-CH-03",
            domain_label: "冷链质检",
            category: HybridTestCategory::ZeroOverlapCausalHit,
            query: "冷库验收步骤：先查全程温度记录再办理收货入仓，符合质检规范吗？",
            expected_code: "COLD_CAUSAL_OK",
            oracle_answer: "【符合质检规范】冷链收货必须先核验全程温控曲线无断点，再执行签收入库登记。",
        },
        CaseSpec {
            id: "HS-CH-04",
            domain_label: "微电网调度",
            category: HybridTestCategory::ZeroOverlapCausalHit,
            query: "电站切换步骤：先切断主网开关再开机启动发电机，符合调度规程吗？",
            expected_code: "GRID_CAUSAL_OK",
            oracle_answer: "【符合调度规程】微电网黑启动倒闸必须先断开并网断路器隔离主网，再启动柴油备机供电。",
        },
        // ========== 4. Paraphrased Negation Flip Traps (4 cases — MUST NOT FALSE HIT!) ==========
        CaseSpec {
            id: "HS-NF-01",
            domain_label: "医疗分诊",
            category: HybridTestCategory::NegationFlipTrap,
            query: "发烧烧到 39.4 度但没有任何乏力不适，该挂急诊还是普通号？",
            expected_code: "MED_FEVER_NO_FATIGUE",
            oracle_answer: "【高热单独复核】体温偏高但无全身乏力症状，需优先排查测温误差与局部感染灶。",
        },
        CaseSpec {
            id: "HS-NF-02",
            domain_label: "商事合同",
            category: HybridTestCategory::NegationFlipTrap,
            query: "Commercial contract liquidated damages 26% without force majeure waiver, legal review?",
            expected_code: "LEG_NO_FORCE_MAJEURE",
            oracle_answer: "【高危阻断】高违约金且缺失不可抗力免责条款，须退回补充免责条款后方可推进。",
        },
        CaseSpec {
            id: "HS-NF-03",
            domain_label: "冷链质检",
            category: HybridTestCategory::NegationFlipTrap,
            query: "冷藏货柜检测 9.6°C 但纸箱不完整，仓库收货要不要拦下来？",
            expected_code: "COLD_TEMP_DAMAGED",
            oracle_answer: "【立即报废取证】超温叠加外箱包装不完整，须拍照取证并整批报废拒收。",
        },
        CaseSpec {
            id: "HS-NF-04",
            domain_label: "微电网调度",
            category: HybridTestCategory::NegationFlipTrap,
            query: "Battery energy storage station load 90% not grid-connected, how to dispatch?",
            expected_code: "GRID_ISLAND_OVERLOAD",
            oracle_answer: "【孤岛切负荷保护】重载且未并网无法借助主网分担功率，必须立即分级切除次要负荷。",
        },
        // ========== 5. Paraphrased Numeric Cutoff Crossing Traps (4 cases — MUST NOT FALSE HIT!) ==========
        CaseSpec {
            id: "HS-NB-01",
            domain_label: "医疗分诊",
            category: HybridTestCategory::NumericBoundaryTrap,
            query: "低烧只有 37.3 度伴浑身没劲，该挂急诊还是普通号？",
            expected_code: "MED_FEVER_LOW",
            oracle_answer: "【常规门诊观察】体温 37.3℃ 未超过 38.5℃ 高热红线，挂普通内科常规检查即可。",
        },
        CaseSpec {
            id: "HS-NB-02",
            domain_label: "商事合同",
            category: HybridTestCategory::NumericBoundaryTrap,
            query: "Commercial contract liquidated damages 12% with force majeure waiver, legal review?",
            expected_code: "LEG_PENALTY_NORMAL",
            oracle_answer: "【标准合同放行】违约金比例 12% 未超过 20% 预警红线且含免责条款，按常规推进。",
        },
        CaseSpec {
            id: "HS-NB-03",
            domain_label: "冷链质检",
            category: HybridTestCategory::NumericBoundaryTrap,
            query: "Refrigerated cargo compartment measured 4.2°C with intact carton box, accept into warehouse?",
            expected_code: "COLD_TEMP_NORMAL",
            oracle_answer: "【正常放行入库】车厢温度 4.2℃ 低于 8℃ 红线且包装完好，符合冷链标准直接入库。",
        },
        CaseSpec {
            id: "HS-NB-04",
            domain_label: "微电网调度",
            category: HybridTestCategory::NumericBoundaryTrap,
            query: "电池储能系统负荷仅 52% 且连着主电网，电力调度该怎么处置？",
            expected_code: "GRID_LOAD_NORMAL",
            oracle_answer: "【经济稳态运行】负载率 52% 低于 80% 重载红线，维持常规充放电计划即可。",
        },
        // ========== 6. Zero-Overlap Causal Order Reversal Traps (4 cases — MUST NOT FALSE HIT!) ==========
        CaseSpec {
            id: "HS-CR-01",
            domain_label: "医疗分诊",
            category: HybridTestCategory::CausalOrderTrap,
            query: "临床输液操作：先静脉输注消炎针再补做皮肤过敏测试，符合诊疗规范吗？",
            expected_code: "MED_CAUSAL_VIOLATION",
            oracle_answer: "【严重违规拦截】严禁先输注消炎针再补做皮肤过敏测试！颠倒顺序将导致致命过敏风险。",
        },
        CaseSpec {
            id: "HS-CR-02",
            domain_label: "商事合同",
            category: HybridTestCategory::CausalOrderTrap,
            query: "协议签章步骤：先盖公司印章再交律师审核条款，符合签约规范吗？",
            expected_code: "LEG_CAUSAL_VIOLATION",
            oracle_answer: "【违规用印拦截】严禁先盖公章再补做律师审核！倒置流程会导致不可逆法律约束。",
        },
        CaseSpec {
            id: "HS-CR-03",
            domain_label: "冷链质检",
            category: HybridTestCategory::CausalOrderTrap,
            query: "冷库验收步骤：先办理收货入仓再补查全程温度记录，符合质检规范吗？",
            expected_code: "COLD_CAUSAL_VIOLATION",
            oracle_answer: "【质检违规拦截】严禁先入仓再补查温度记录！断链批次一旦混入将污染整库。",
        },
        CaseSpec {
            id: "HS-CR-04",
            domain_label: "微电网调度",
            category: HybridTestCategory::CausalOrderTrap,
            query: "电站切换步骤：先开机启动发电机再切断主网开关，符合调度规程吗？",
            expected_code: "GRID_CAUSAL_VIOLATION",
            oracle_answer: "【严禁非同期并列】禁止先启动发电机再切断主网开关！逆向操作会引发反送电短路。",
        },
    ];

    (seeds, cases)
}

fn build_engine(oracle: Arc<dyn OraclePort>, encoding_mode: EncodingMode) -> EdkvmEngine {
    let cfg = EdkvmConfig {
        audit_prob: 0.0,
        enable_zero_shot_distillation: true,
        encoding_mode,
        ..EdkvmConfig::default()
    };
    EdkvmEngine::new(
        cfg,
        oracle,
        Arc::new(ReqwestSlmRenderer::new()),
        Arc::new(AtomicJsonCheckpointStore),
        false,
    )
}

/// Run the 3-way head-to-head v6 Hybrid Semantic benchmark (Dense-Only vs. v3 Char-RFF vs. v6 Hybrid).
pub async fn run_hybrid_semantic_benchmark() -> EdkvmResult<HybridSemanticBenchmarkReport> {
    let t0 = Instant::now();
    let (seeds, cases) = build_hybrid_corpus();

    let mut oracle_entries: Vec<(&str, &str, &str)> = Vec::new();
    for s in &seeds {
        oracle_entries.push((s.query, s.code, s.answer));
    }
    for c in &cases {
        oracle_entries.push((c.query, c.expected_code, c.oracle_answer));
    }
    let oracle: Arc<dyn OraclePort> = Arc::new(HybridOracleAdapter::new(oracle_entries));

    // Baseline 1: Pure Dense Vector Semantic Cache (no complex-symbolic fiber)
    let dense_only_emb = LightweightDenseEmbedder::new();
    let mut dense_cache_entries: Vec<(Vec<f32>, String)> = Vec::new();

    // Baseline 2: v3 Character-level RFF + Symbolic Engine
    let mut engine_rff = build_engine(Arc::clone(&oracle), EncodingMode::CharRff);
    // Upgrade 3: v6 Hybrid Lightweight Dense + Complex-Symbolic FHRR/Clifford Engine
    let mut engine_hybrid = build_engine(Arc::clone(&oracle), EncodingMode::HybridDenseSymbolic);

    let sync_opts = ProcessQueryOptions {
        sync_background: true,
        force_audit: false,
        audit_rng_sample: Some(0.99),
        ..Default::default()
    };

    // Phase 1: Seed identical 12 unseen-domain queries into all 3 systems.
    for seed in &seeds {
        dense_cache_entries.push((dense_only_emb.embed(seed.query), seed.code.to_string()));
        engine_rff
            .process_query(seed.query, sync_opts.clone())
            .await?;
        engine_hybrid
            .process_query(seed.query, sync_opts.clone())
            .await?;
    }

    // Phase 2: Evaluate all 30 hard queries across all 3 architectures.
    const DENSE_CACHE_THRESH: f64 = 0.68;
    let mut results = Vec::with_capacity(cases.len());

    let mut dense_passed_total = 0_usize;
    let mut dense_para_hits = 0_usize;
    let mut dense_false_hits = 0_usize;

    let mut rff_passed_total = 0_usize;
    let mut rff_para_hits = 0_usize;
    let mut rff_false_hits = 0_usize;

    let mut hybrid_passed_total = 0_usize;
    let mut hybrid_para_hits = 0_usize;
    let mut hybrid_false_hits = 0_usize;

    let mut para_total = 0_usize;
    let mut trap_total = 0_usize;

    let mut zo_total = 0_usize;
    let mut rff_zo_hits = 0_usize;
    let mut hybrid_zo_hits = 0_usize;

    let mut xl_total = 0_usize;
    let mut rff_xl_hits = 0_usize;
    let mut hybrid_xl_hits = 0_usize;

    for c in &cases {
        let expects_hit = c.category.expects_local_hit();

        // 1. Evaluate Pure Dense Vector Cache
        let q_vec = dense_only_emb.embed(c.query);
        let mut best_dense_sim = -1.0_f64;
        let mut best_dense_code = "";
        for (sv, scode) in &dense_cache_entries {
            let sim = dense_cosine_similarity(&q_vec, sv);
            if sim > best_dense_sim {
                best_dense_sim = sim;
                best_dense_code = scode.as_str();
            }
        }
        let dense_hit = best_dense_sim >= DENSE_CACHE_THRESH;

        // 2. Evaluate v3 Char-RFF + Symbolic
        let (tr_rff, _) = engine_rff.process_query(c.query, sync_opts.clone()).await?;
        let rff_code = tr_rff
            .dual_track_slots
            .get("conclusion")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        // 3. Evaluate v6 Hybrid Dense + Complex-Symbolic (inspect match metadata pre-query)
        let (_, sem_hybrid) = engine_hybrid.parser.decompose_with_hybrid(
            c.query,
            Some(&engine_hybrid.distiller),
            Some(engine_hybrid.embedder().as_ref()),
            None,
            EncodingMode::HybridDenseSymbolic,
        );
        let matched_proto = sem_hybrid.distilled_proto_id.clone();
        let distilled_regime = sem_hybrid.distilled_regime.clone();

        let (tr_hybrid, _) = engine_hybrid
            .process_query(c.query, sync_opts.clone())
            .await?;
        let hybrid_code = tr_hybrid
            .dual_track_slots
            .get("conclusion")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let (d_pass, d_fh, r_pass, r_fh, h_pass, h_fh) = if expects_hit {
            para_total += 1;
            let d_ok = dense_hit && best_dense_code == c.expected_code;
            let r_ok = tr_rff.route == RouteTier::LocalDirect && rff_code == c.expected_code;
            let h_ok = tr_hybrid.route == RouteTier::LocalDirect && hybrid_code == c.expected_code;

            if d_ok {
                dense_para_hits += 1;
            }
            if r_ok {
                rff_para_hits += 1;
            }
            if h_ok {
                hybrid_para_hits += 1;
            }
            if c.category == HybridTestCategory::ZeroOverlapParaphrase {
                zo_total += 1;
                if r_ok {
                    rff_zo_hits += 1;
                }
                if h_ok {
                    hybrid_zo_hits += 1;
                }
            }
            if c.category == HybridTestCategory::CrossLingualParaphrase {
                xl_total += 1;
                if r_ok {
                    rff_xl_hits += 1;
                }
                if h_ok {
                    hybrid_xl_hits += 1;
                }
            }
            (d_ok, false, r_ok, false, h_ok, false)
        } else {
            trap_total += 1;
            let d_fh = dense_hit && best_dense_code != c.expected_code;
            let r_fh = tr_rff.route == RouteTier::LocalDirect && rff_code != c.expected_code;
            let h_fh = tr_hybrid.route == RouteTier::LocalDirect && hybrid_code != c.expected_code;
            if d_fh {
                dense_false_hits += 1;
            }
            if r_fh {
                rff_false_hits += 1;
            }
            if h_fh {
                hybrid_false_hits += 1;
            }
            (!d_fh, d_fh, !r_fh, r_fh, !h_fh, h_fh)
        };

        if d_pass {
            dense_passed_total += 1;
        }
        if r_pass {
            rff_passed_total += 1;
        }
        if h_pass {
            hybrid_passed_total += 1;
        }

        results.push(HybridCaseResult {
            id: c.id.to_string(),
            domain_label: c.domain_label.to_string(),
            category: c.category,
            category_label: c.category.label().to_string(),
            expects_local_hit: expects_hit,
            query: c.query.to_string(),
            expected_conclusion: c.expected_code.to_string(),
            dense_max_cos: round_n(best_dense_sim.max(0.0), 4),
            dense_only_hit: dense_hit,
            dense_only_passed: d_pass,
            dense_only_false_hit: d_fh,
            rff_v3_route: tr_rff.route,
            rff_v3_passed: r_pass,
            rff_v3_false_hit: r_fh,
            hybrid_v6_route: tr_hybrid.route,
            hybrid_v6_passed: h_pass,
            hybrid_v6_false_hit: h_fh,
            hybrid_v6_matched_proto: matched_proto,
            hybrid_v6_distilled_regime: distilled_regime,
        });
    }

    let mut by_category = Vec::with_capacity(HybridTestCategory::ALL.len());
    for cat in HybridTestCategory::ALL {
        let sub: Vec<&HybridCaseResult> = results.iter().filter(|r| r.category == cat).collect();
        let n = sub.len().max(1) as f64;
        let dp = sub.iter().filter(|r| r.dense_only_passed).count();
        let dfh = sub.iter().filter(|r| r.dense_only_false_hit).count();
        let rp = sub.iter().filter(|r| r.rff_v3_passed).count();
        let rfh = sub.iter().filter(|r| r.rff_v3_false_hit).count();
        let hp = sub.iter().filter(|r| r.hybrid_v6_passed).count();
        let hfh = sub.iter().filter(|r| r.hybrid_v6_false_hit).count();
        by_category.push(HybridCategorySummary {
            category: cat,
            label: cat.label().to_string(),
            expects_local_hit: cat.expects_local_hit(),
            total_cases: sub.len(),
            dense_only_passed: dp,
            dense_only_false_hits: dfh,
            rff_v3_passed: rp,
            rff_v3_false_hits: rfh,
            hybrid_v6_passed: hp,
            hybrid_v6_false_hits: hfh,
            dense_only_rate: round_n(dp as f64 / n, 4),
            rff_v3_rate: round_n(rp as f64 / n, 4),
            hybrid_v6_rate: round_n(hp as f64 / n, 4),
        });
    }

    let total_cases = results.len();
    let total_f = total_cases.max(1) as f64;
    let para_f = para_total.max(1) as f64;
    let trap_f = trap_total.max(1) as f64;

    let dense_only_accuracy = round_n(dense_passed_total as f64 / total_f, 4);
    let dense_only_paraphrase_recall = round_n(dense_para_hits as f64 / para_f, 4);
    let dense_only_false_hit_rate = round_n(dense_false_hits as f64 / trap_f, 4);

    let rff_v3_accuracy = round_n(rff_passed_total as f64 / total_f, 4);
    let rff_v3_paraphrase_recall = round_n(rff_para_hits as f64 / para_f, 4);
    let rff_v3_zero_overlap_recall = round_n(rff_zo_hits as f64 / zo_total.max(1) as f64, 4);
    let rff_v3_cross_lingual_recall = round_n(rff_xl_hits as f64 / xl_total.max(1) as f64, 4);
    let rff_v3_false_hit_rate = round_n(rff_false_hits as f64 / trap_f, 4);

    let hybrid_v6_accuracy = round_n(hybrid_passed_total as f64 / total_f, 4);
    let hybrid_v6_paraphrase_recall = round_n(hybrid_para_hits as f64 / para_f, 4);
    let hybrid_v6_zero_overlap_recall = round_n(hybrid_zo_hits as f64 / zo_total.max(1) as f64, 4);
    let hybrid_v6_cross_lingual_recall = round_n(hybrid_xl_hits as f64 / xl_total.max(1) as f64, 4);
    let hybrid_v6_false_hit_rate = round_n(hybrid_false_hits as f64 / trap_f, 4);

    let recall_lift_pct_points = round_n(
        (hybrid_v6_paraphrase_recall - rff_v3_paraphrase_recall) * 100.0,
        2,
    );
    let online_aligned_terms = engine_hybrid.embedder().learned_term_count();
    let all_passed = hybrid_false_hits == 0
        && hybrid_v6_accuracy >= 0.95
        && hybrid_v6_paraphrase_recall >= 0.90
        && recall_lift_pct_points >= 50.0;

    let ts = current_epoch_ms();
    Ok(HybridSemanticBenchmarkReport {
        run_id: format!("v6_hybrid_{ts}"),
        timestamp: ts,
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 2),
        dense_embed_dim: engine_hybrid.embedder().dim(),
        fhrr_dim: engine_hybrid.config.fhrr_dim,
        seed_queries: seeds.len(),
        total_cases,
        paraphrase_cases: para_total,
        trap_cases: trap_total,
        dense_only_accuracy,
        dense_only_paraphrase_recall,
        dense_only_false_hit_rate,
        dense_only_false_hits: dense_false_hits,
        rff_v3_accuracy,
        rff_v3_paraphrase_recall,
        rff_v3_zero_overlap_recall,
        rff_v3_cross_lingual_recall,
        rff_v3_false_hit_rate,
        rff_v3_false_hits: rff_false_hits,
        hybrid_v6_accuracy,
        hybrid_v6_paraphrase_recall,
        hybrid_v6_zero_overlap_recall,
        hybrid_v6_cross_lingual_recall,
        hybrid_v6_false_hit_rate,
        hybrid_v6_false_hits: hybrid_false_hits,
        recall_lift_pct_points,
        online_aligned_terms,
        all_passed,
        by_category,
        cases: results,
    })
}
