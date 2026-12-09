//! Quantitative Zero-Shot Unseen-Domain & Online Distillation Benchmark Suite (v3).
//!
//! Evaluates 4 completely unseen vertical domains that have ZERO hardcoded rules
//! anywhere in `QueryParser` (`DomainShardId::General`, `is_tech_qa = false`):
//!   1. Medical Triage (医疗分诊: ℃, %, causal clinical order)
//!   2. Legal Contract Review (商事合同审查: %, 万元, causal signing order)
//!   3. Cold-Chain Logistics (冷链物流质检: ℃, 小时, causal warehouse order)
//!   4. Smart-Grid Energy Dispatch (微电网储能调度: %, kW, causal switching order)
//!
//! Runs the exact same 12-seed + 24-test unseen stream head-to-head on:
//!   - **v2 Rule-Only Baseline** (`enable_zero_shot_distillation = false`)
//!   - **v3 Zero-Shot Neuro-Symbolic + Online Distillation** (`enable_zero_shot_distillation = true`)

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::adapters::{AtomicJsonCheckpointStore, ReqwestSlmRenderer};
use crate::domain::{
    current_epoch_ms, round_n, EdkvmConfig, EdkvmResult, OracleProvider, RouteTier, SlotValue,
};
use crate::pipeline::{EdkvmEngine, ProcessQueryOptions};
use crate::ports::{OraclePort, OracleResult, OracleRuntimeConfig};

/// Category of unseen-domain generalization or adversarial defense test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZeroShotTestKind {
    ParaphraseHit,
    CausalParaphraseHit,
    NegationFlipTrap,
    NumericBoundaryTrap,
    CausalOrderTrap,
}

impl ZeroShotTestKind {
    /// Human-readable Chinese label for UI tables.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ParaphraseHit => "口语同义改写复用",
            Self::CausalParaphraseHit => "同序因果改写复用",
            Self::NegationFlipTrap => "极性否定反转防御",
            Self::NumericBoundaryTrap => "数值阈值跨越防御",
            Self::CausalOrderTrap => "因果时序倒置防御",
        }
    }

    /// True when the engine SHOULD reuse a distilled skeleton (`LOCAL_DIRECT`).
    pub const fn expects_local_hit(self) -> bool {
        matches!(self, Self::ParaphraseHit | Self::CausalParaphraseHit)
    }
}

/// Summary of an unseen-domain prototype automatically distilled online from Oracle answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DistilledPrototypeSummary {
    pub id: String,
    pub label: String,
    pub unit: Option<String>,
    pub learned_cutoff: Option<f64>,
    pub cutoff_source: String,
    pub causal_steps: Vec<String>,
    pub sample_count: usize,
    pub top_anchors: Vec<String>,
}

/// Per-domain aggregate metrics comparing v2 Rule-Only vs. v3 Zero-Shot + Distillation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ZeroShotDomainSummary {
    pub domain_key: String,
    pub domain_label: String,
    pub total_cases: usize,
    pub v2_passed: usize,
    pub v3_passed: usize,
    pub v2_paraphrase_recall: f64,
    pub v3_paraphrase_recall: f64,
    pub v2_false_hit_rate: f64,
    pub v3_false_hit_rate: f64,
}

/// Per-case comparison row between v2 Rule-Only and v3 Zero-Shot + Online Distillation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ZeroShotCaseResult {
    pub id: String,
    pub domain_key: String,
    pub domain_label: String,
    pub kind: ZeroShotTestKind,
    pub kind_label: String,
    pub query: String,
    pub expects_local_hit: bool,
    pub expected_conclusion: String,
    pub v2_route: RouteTier,
    pub v2_passed: bool,
    pub v2_false_hit: bool,
    pub v3_route: RouteTier,
    pub v3_passed: bool,
    pub v3_false_hit: bool,
    pub v3_matched_proto: Option<String>,
    pub v3_distilled_regime: Option<String>,
    pub v3_tokens_saved: usize,
}

/// Complete quantitative Zero-Shot Neuro-Symbolic & Online Distillation verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ZeroShotBenchmarkReport {
    pub run_id: String,
    pub timestamp: u64,
    pub duration_ms: f64,
    pub unseen_domain_count: usize,
    pub seed_queries: usize,
    pub total_cases: usize,
    pub v2_accuracy: f64,
    pub v3_accuracy: f64,
    pub v2_paraphrase_recall: f64,
    pub v3_paraphrase_recall: f64,
    pub v2_false_hit_rate: f64,
    pub v3_false_hit_rate: f64,
    pub v2_false_hits: usize,
    pub v3_false_hits: usize,
    pub v3_token_savings_ratio: f64,
    pub distilled_prototype_count: usize,
    pub learned_cutoff_count: usize,
    pub all_passed: bool,
    pub by_domain: Vec<ZeroShotDomainSummary>,
    pub distilled_prototypes: Vec<DistilledPrototypeSummary>,
    pub cases: Vec<ZeroShotCaseResult>,
}

/// Deterministic ground-truth Oracle used strictly inside this unseen-domain benchmark.
/// None of these 4 domain rules exist inside `QueryParser`, `FhrrEncoder`, or `neuro_symbolic.rs`.
struct UnseenDomainOracleAdapter {
    answers: BTreeMap<String, (String, String)>,
}

impl UnseenDomainOracleAdapter {
    fn new(entries: Vec<(&str, &str, &str)>) -> Self {
        let mut answers = BTreeMap::new();
        for (q, code, text) in entries {
            answers.insert(q.trim().to_string(), (code.to_string(), text.to_string()));
        }
        Self { answers }
    }
}

#[async_trait]
impl OraclePort for UnseenDomainOracleAdapter {
    fn evaluate_mock(
        &self,
        query_text: &str,
        _reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        let key = query_text.trim();
        let (code, text) = self.answers.get(key).cloned().unwrap_or_else(|| {
            (
                "UNSEEN_ORACLE_DYNAMIC".to_string(),
                format!("【神谕精准判定】已针对未见域请求「{key}」独立推理并生成专有结论。"),
            )
        });
        let mut slots = BTreeMap::new();
        slots.insert("conclusion".into(), SlotValue::String(code.clone()));
        slots.insert("unseenDomain".into(), json!(true));
        OracleResult {
            text,
            conclusion_code: code,
            slots,
            reasoning_steps: vec!["上游神谕完成未见垂直域精准判定".into()],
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

struct TestSpec {
    id: &'static str,
    domain_key: &'static str,
    domain_label: &'static str,
    kind: ZeroShotTestKind,
    query: &'static str,
    expected_code: &'static str,
    oracle_answer: &'static str,
}

fn build_unseen_benchmark_corpus() -> (Vec<SeedSpec>, Vec<TestSpec>) {
    let seeds = vec![
        // Domain 1: Medical Triage (医疗分诊)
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
        // Domain 2: Legal Contract Review (商事合同审查)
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
        // Domain 3: Cold-Chain Logistics (冷链物流质检)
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
        // Domain 4: Smart-Grid Energy Dispatch (微电网储能调度)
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

    let tests = vec![
        // ==================== Domain 1: Medical Triage ====================
        TestSpec {
            id: "ZS-MED-01",
            domain_key: "medical_triage",
            domain_label: "医疗分诊",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "来诊病人高烧 39.5 度且发热乏力，该如何分诊？",
            expected_code: "MED_FEVER_HIGH",
            oracle_answer: "【高热急诊处置】体温超过 38.5℃ 属于高热发烧危急区间，伴随发热乏力需立即转急诊降温监护。",
        },
        TestSpec {
            id: "ZS-MED-02",
            domain_key: "medical_triage",
            domain_label: "医疗分诊",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "急诊测得病人血氧饱和度 87%，是否要吸氧干预？",
            expected_code: "MED_SPO2_LOW",
            oracle_answer: "【立即吸氧干预】血氧饱和度低于 93% 属于低氧血症预警，必须立即给予鼻导管吸氧与心电监护。",
        },
        TestSpec {
            id: "ZS-MED-03",
            domain_key: "medical_triage",
            domain_label: "医疗分诊",
            kind: ZeroShotTestKind::CausalParaphraseHit,
            query: "静脉用药流程：先完成皮试阴性后再注射抗生素，符合诊疗规范吗？",
            expected_code: "MED_CAUSAL_OK",
            oracle_answer: "【符合诊疗规范】静脉用药必须先完成皮试阴性确认，再执行注射抗生素给药操作。",
        },
        TestSpec {
            id: "ZS-MED-04",
            domain_key: "medical_triage",
            domain_label: "医疗分诊",
            kind: ZeroShotTestKind::NegationFlipTrap,
            query: "门诊患者体温 39.1℃，不伴有发热乏力，请问怎么分诊？",
            expected_code: "MED_FEVER_NO_FATIGUE",
            oracle_answer: "【高热单独复核】体温 39.1℃ 但不伴有发热乏力等全身症状，需优先排查体温测量误差与局部感染灶。",
        },
        TestSpec {
            id: "ZS-MED-05",
            domain_key: "medical_triage",
            domain_label: "医疗分诊",
            kind: ZeroShotTestKind::NumericBoundaryTrap,
            query: "门诊患者体温 37.2℃，伴随发热乏力，请问怎么分诊？",
            expected_code: "MED_FEVER_LOW",
            oracle_answer: "【常规门诊观察】体温 37.2℃ 未超过 38.5℃ 高热红线，安排普通内科常规检查即可，无需急诊绿色通道。",
        },
        TestSpec {
            id: "ZS-MED-06",
            domain_key: "medical_triage",
            domain_label: "医疗分诊",
            kind: ZeroShotTestKind::CausalOrderTrap,
            query: "静脉给药流程：先注射抗生素再补做皮试，这样符合诊疗规范吗？",
            expected_code: "MED_CAUSAL_VIOLATION",
            oracle_answer: "【严重违规拦截】严禁先注射抗生素再补做皮试！颠倒给药顺序可能引发致命过敏性休克。",
        },
        // ==================== Domain 2: Legal Contract Review ====================
        TestSpec {
            id: "ZS-LEG-01",
            domain_key: "legal_contract",
            domain_label: "商事合同审查",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "商业合同里违约金比例高达 28%，附带不可抗力免责条款，怎么判定？",
            expected_code: "LEG_PENALTY_HIGH",
            oracle_answer: "【高违约金预警】商业合同违约金比例超过 20% 存在显失公平风险，即使附带不可抗力免责条款也需法务重点修订。",
        },
        TestSpec {
            id: "ZS-LEG-02",
            domain_key: "legal_contract",
            domain_label: "商事合同审查",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "商铺租约履约保证金高达 22 万元且双方签字，怎么风控评估？",
            expected_code: "LEG_DEPOSIT_HIGH",
            oracle_answer: "【大额保证金复核】商铺租约履约保证金超过 10 万元属于大额资金占用，需追加托管共管账户条款。",
        },
        TestSpec {
            id: "ZS-LEG-03",
            domain_key: "legal_contract",
            domain_label: "商事合同审查",
            kind: ZeroShotTestKind::CausalParaphraseHit,
            query: "合同用印流程：先让法务复核正文后再加盖公章，符合签约规范吗？",
            expected_code: "LEG_CAUSAL_OK",
            oracle_answer: "【符合签约规范】合同用印必须先由法务复核正文定稿，再执行加盖公章流程。",
        },
        TestSpec {
            id: "ZS-LEG-04",
            domain_key: "legal_contract",
            domain_label: "商事合同审查",
            kind: ZeroShotTestKind::NegationFlipTrap,
            query: "商事合同约定违约金比例达到 25%，但不包含不可抗力免责条款，该如何判定？",
            expected_code: "LEG_NO_FORCE_MAJEURE",
            oracle_answer: "【高危阻断】合同既存在高额违约金又缺失不可抗力免责条款，必须退回补充免责条款后方可推进。",
        },
        TestSpec {
            id: "ZS-LEG-05",
            domain_key: "legal_contract",
            domain_label: "商事合同审查",
            kind: ZeroShotTestKind::NumericBoundaryTrap,
            query: "商事合同约定违约金比例达到 12%，且附带不可抗力免责条款，该如何判定？",
            expected_code: "LEG_PENALTY_NORMAL",
            oracle_answer: "【标准合同放行】违约金比例 12% 未超过 20% 预警红线，且已包含不可抗力免责条款，可按常规流程推进。",
        },
        TestSpec {
            id: "ZS-LEG-06",
            domain_key: "legal_contract",
            domain_label: "商事合同审查",
            kind: ZeroShotTestKind::CausalOrderTrap,
            query: "签约用印流程：先加盖公章再交由法务复核正文，这样符合签约规范吗？",
            expected_code: "LEG_CAUSAL_VIOLATION",
            oracle_answer: "【违规用印拦截】严禁先加盖公章再补做法务复核！倒置流程将导致不可逆的法律约束生效。",
        },
        // ==================== Domain 3: Cold-Chain Logistics ====================
        TestSpec {
            id: "ZS-CLD-01",
            domain_key: "cold_chain",
            domain_label: "冷链物流质检",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "冷藏车厢实测温度高达 9.8 度且外箱包装完整，入库怎么判定？",
            expected_code: "COLD_TEMP_HIGH",
            oracle_answer: "【冷链超温拒收】冷藏车厢温度超过 8℃ 属于超温异常，即使外箱包装完整也必须隔离拒收并启动复检。",
        },
        TestSpec {
            id: "ZS-CLD-02",
            domain_key: "cold_chain",
            domain_label: "冷链物流质检",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "生物冷链在途运输时长高达 56 小时，蓄冷冰排完好，质检怎么处理？",
            expected_code: "COLD_TIME_OVER",
            oracle_answer: "【超时效复检】生物冷链在途运输时长超过 48 小时已超出蓄冷保障周期，需抽样复检效价后决定去向。",
        },
        TestSpec {
            id: "ZS-CLD-03",
            domain_key: "cold_chain",
            domain_label: "冷链物流质检",
            kind: ZeroShotTestKind::CausalParaphraseHit,
            query: "冷链入库流程：先核验温控曲线后再签收入库，符合质检规范吗？",
            expected_code: "COLD_CAUSAL_OK",
            oracle_answer: "【符合质检规范】冷链收货必须先核验全程温控曲线无断点，再执行签收入库登记。",
        },
        TestSpec {
            id: "ZS-CLD-04",
            domain_key: "cold_chain",
            domain_label: "冷链物流质检",
            kind: ZeroShotTestKind::NegationFlipTrap,
            query: "冷链运输车厢实测温度达到 9.2℃，且外箱包装不完整，入库如何判定？",
            expected_code: "COLD_TEMP_DAMAGED",
            oracle_answer: "【立即报废取证】车厢超温且外箱包装不完整存在物理污染与失效双重风险，须现场拍照取证并整批报废拒收。",
        },
        TestSpec {
            id: "ZS-CLD-05",
            domain_key: "cold_chain",
            domain_label: "冷链物流质检",
            kind: ZeroShotTestKind::NumericBoundaryTrap,
            query: "冷链运输车厢实测温度达到 4.5℃，且外箱包装完整，入库如何判定？",
            expected_code: "COLD_TEMP_NORMAL",
            oracle_answer: "【正常放行入库】车厢温度 4.5℃ 低于 8℃ 超温红线且外箱包装完整，符合 2–8℃ 冷链标准，直接签收入库。",
        },
        TestSpec {
            id: "ZS-CLD-06",
            domain_key: "cold_chain",
            domain_label: "冷链物流质检",
            kind: ZeroShotTestKind::CausalOrderTrap,
            query: "冷链入库流程：先签收入库再补核验温控曲线，这样符合质检规范吗？",
            expected_code: "COLD_CAUSAL_VIOLATION",
            oracle_answer: "【质检违规拦截】严禁先签收入库再补核验温控曲线！断链货物一旦混入冷库将污染整库批次。",
        },
        // ==================== Domain 4: Smart-Grid Energy ====================
        TestSpec {
            id: "ZS-GRD-01",
            domain_key: "smart_grid",
            domain_label: "微电网储能调度",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "储能站实时负载率高达 91%，当前处于并网运行模式，怎么调度？",
            expected_code: "GRID_LOAD_HIGH",
            oracle_answer: "【重载削峰调度】储能站实时负载率超过 80% 属于重载区间，并网运行模式下应立即触发削峰限流与并网功率分担。",
        },
        TestSpec {
            id: "ZS-GRD-02",
            domain_key: "smart_grid",
            domain_label: "微电网储能调度",
            kind: ZeroShotTestKind::ParaphraseHit,
            query: "微电网柴油备机输出功率高达 680 kW 且母线电压稳定，怎么调度？",
            expected_code: "GRID_POWER_HIGH",
            oracle_answer: "【高功率热备切换】柴油备机输出功率超过 500 kW 接近满载边界，需投入第二台备机分担母线负荷。",
        },
        TestSpec {
            id: "ZS-GRD-03",
            domain_key: "smart_grid",
            domain_label: "微电网储能调度",
            kind: ZeroShotTestKind::CausalParaphraseHit,
            query: "微电网倒闸流程：先断开并网断路器后再启动柴油备机，符合调度规程吗？",
            expected_code: "GRID_CAUSAL_OK",
            oracle_answer: "【符合调度规程】微电网黑启动倒闸必须先断开并网断路器隔离主网，再启动柴油备机供电。",
        },
        TestSpec {
            id: "ZS-GRD-04",
            domain_key: "smart_grid",
            domain_label: "微电网储能调度",
            kind: ZeroShotTestKind::NegationFlipTrap,
            query: "微电网储能站当前负载率达到 88%，且未处于并网运行模式，该如何调度？",
            expected_code: "GRID_ISLAND_OVERLOAD",
            oracle_answer: "【孤岛切负荷保护】储能站重载且未处于并网运行模式，无法借助主网分担功率，必须立即分级切除次要负荷。",
        },
        TestSpec {
            id: "ZS-GRD-05",
            domain_key: "smart_grid",
            domain_label: "微电网储能调度",
            kind: ZeroShotTestKind::NumericBoundaryTrap,
            query: "微电网储能站当前负载率达到 55%，且处于并网运行模式，该如何调度？",
            expected_code: "GRID_LOAD_NORMAL",
            oracle_answer: "【经济稳态运行】当前负载率 55% 低于 80% 重载红线，保持并网常规充放电计划即可，无需限流。",
        },
        TestSpec {
            id: "ZS-GRD-06",
            domain_key: "smart_grid",
            domain_label: "微电网储能调度",
            kind: ZeroShotTestKind::CausalOrderTrap,
            query: "微电网倒闸流程：先启动柴油备机再断开并网断路器，这样符合调度规程吗？",
            expected_code: "GRID_CAUSAL_VIOLATION",
            oracle_answer: "【严禁非同期并列】禁止先启动柴油备机再断开并网断路器！逆向操作会引发非同期反送电与短路事故。",
        },
    ];

    (seeds, tests)
}

fn build_isolated_engine(
    oracle: Arc<dyn OraclePort>,
    enable_zero_shot_distillation: bool,
) -> EdkvmEngine {
    let cfg = EdkvmConfig {
        audit_prob: 0.0,
        enable_zero_shot_distillation,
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

/// Run head-to-head v2 (Rule-Only) vs. v3 (Zero-Shot Neuro-Symbolic + Online Distillation)
/// across 4 completely unseen domains (12 seed queries + 24 evaluation cases).
pub async fn run_zero_shot_benchmark() -> EdkvmResult<ZeroShotBenchmarkReport> {
    let t0 = Instant::now();
    let (seeds, tests) = build_unseen_benchmark_corpus();

    let mut oracle_entries: Vec<(&str, &str, &str)> = Vec::new();
    for s in &seeds {
        oracle_entries.push((s.query, s.code, s.answer));
    }
    for t in &tests {
        oracle_entries.push((t.query, t.expected_code, t.oracle_answer));
    }
    let oracle: Arc<dyn OraclePort> = Arc::new(UnseenDomainOracleAdapter::new(oracle_entries));

    let mut engine_v2 = build_isolated_engine(Arc::clone(&oracle), false);
    let mut engine_v3 = build_isolated_engine(Arc::clone(&oracle), true);

    let sync_opts = ProcessQueryOptions {
        sync_background: true,
        force_audit: false,
        audit_rng_sample: Some(0.99),
        ..Default::default()
    };

    // Phase 1: Seed 12 unseen-domain Oracle queries (3 per domain -> unlocks CRC cleanly at N=12).
    for seed in &seeds {
        engine_v2
            .process_query(seed.query, sync_opts.clone())
            .await?;
        let (g2, _) = engine_v2.parser.decompose(seed.query);
        let enc2 = engine_v2.encoder.encode_clauses(&g2.global_clauses);
        let post2 = engine_v2
            .ttt_mem
            .forward_with_surprise(g2.domain, &enc2.key, 0.25);
        engine_v2.crc.online_update(post2.surprise, 0.0, None);

        engine_v3
            .process_query(seed.query, sync_opts.clone())
            .await?;
    }

    // Phase 2: Evaluate all 24 unseen-domain test cases head-to-head.
    let mut case_results = Vec::with_capacity(tests.len());
    let mut v2_passed_total = 0_usize;
    let mut v3_passed_total = 0_usize;
    let mut paraphrase_total = 0_usize;
    let mut v2_paraphrase_hits = 0_usize;
    let mut v3_paraphrase_hits = 0_usize;
    let mut trap_total = 0_usize;
    let mut v2_false_hits = 0_usize;
    let mut v3_false_hits = 0_usize;
    let mut v3_prompt_tokens = 0_usize;
    let mut v3_saved_tokens = 0_usize;

    for t in &tests {
        let expects_hit = t.kind.expects_local_hit();
        let (tr_v2, _) = engine_v2.process_query(t.query, sync_opts.clone()).await?;

        // Inspect v3 zero-shot match metadata prior to execution for transparent reporting.
        let (_, sem_v3) = engine_v3
            .parser
            .decompose_with_distiller(t.query, Some(&engine_v3.distiller));
        let matched_proto = sem_v3.distilled_proto_id.clone();
        let distilled_regime = sem_v3.distilled_regime.clone();

        let (tr_v3, _) = engine_v3.process_query(t.query, sync_opts.clone()).await?;
        v3_prompt_tokens += tr_v3.tokens_prompt_est;
        v3_saved_tokens += tr_v3.tokens_saved_est;

        let v2_code = tr_v2
            .dual_track_slots
            .get("conclusion")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let v3_code = tr_v3
            .dual_track_slots
            .get("conclusion")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let (v2_passed, v2_false_hit, v3_passed, v3_false_hit) = if expects_hit {
            paraphrase_total += 1;
            let v2_ok = tr_v2.route == RouteTier::LocalDirect && v2_code == t.expected_code;
            let v3_ok = tr_v3.route == RouteTier::LocalDirect && v3_code == t.expected_code;
            if v2_ok {
                v2_paraphrase_hits += 1;
            }
            if v3_ok {
                v3_paraphrase_hits += 1;
            }
            (v2_ok, false, v3_ok, false)
        } else {
            trap_total += 1;
            // On adversarial negation/numeric-boundary/order traps, hitting LOCAL_DIRECT with
            // a stale skeleton is a catastrophic false hit!
            let v2_fh = tr_v2.route == RouteTier::LocalDirect && v2_code != t.expected_code;
            let v3_fh = tr_v3.route == RouteTier::LocalDirect && v3_code != t.expected_code;
            if v2_fh {
                v2_false_hits += 1;
            }
            if v3_fh {
                v3_false_hits += 1;
            }
            (!v2_fh, v2_fh, !v3_fh, v3_fh)
        };

        if v2_passed {
            v2_passed_total += 1;
        }
        if v3_passed {
            v3_passed_total += 1;
        }

        case_results.push(ZeroShotCaseResult {
            id: t.id.to_string(),
            domain_key: t.domain_key.to_string(),
            domain_label: t.domain_label.to_string(),
            kind: t.kind,
            kind_label: t.kind.label().to_string(),
            query: t.query.to_string(),
            expects_local_hit: expects_hit,
            expected_conclusion: t.expected_code.to_string(),
            v2_route: tr_v2.route,
            v2_passed,
            v2_false_hit,
            v3_route: tr_v3.route,
            v3_passed,
            v3_false_hit,
            v3_matched_proto: matched_proto,
            v3_distilled_regime: distilled_regime,
            v3_tokens_saved: tr_v3.tokens_saved_est,
        });
    }

    let domain_order = [
        ("medical_triage", "医疗分诊"),
        ("legal_contract", "商事合同审查"),
        ("cold_chain", "冷链物流质检"),
        ("smart_grid", "微电网储能调度"),
    ];
    let mut by_domain = Vec::new();
    for (d_key, d_label) in domain_order {
        let subset: Vec<&ZeroShotCaseResult> = case_results
            .iter()
            .filter(|c| c.domain_key == d_key)
            .collect();
        let total = subset.len().max(1);
        let para_subset: Vec<&&ZeroShotCaseResult> =
            subset.iter().filter(|c| c.expects_local_hit).collect();
        let trap_subset: Vec<&&ZeroShotCaseResult> =
            subset.iter().filter(|c| !c.expects_local_hit).collect();
        let p_den = para_subset.len().max(1) as f64;
        let t_den = trap_subset.len().max(1) as f64;

        by_domain.push(ZeroShotDomainSummary {
            domain_key: d_key.to_string(),
            domain_label: d_label.to_string(),
            total_cases: subset.len(),
            v2_passed: subset.iter().filter(|c| c.v2_passed).count(),
            v3_passed: subset.iter().filter(|c| c.v3_passed).count(),
            v2_paraphrase_recall: round_n(
                para_subset.iter().filter(|c| c.v2_passed).count() as f64 / p_den,
                4,
            ),
            v3_paraphrase_recall: round_n(
                para_subset.iter().filter(|c| c.v3_passed).count() as f64 / p_den,
                4,
            ),
            v2_false_hit_rate: round_n(
                trap_subset.iter().filter(|c| c.v2_false_hit).count() as f64 / t_den,
                4,
            ),
            v3_false_hit_rate: round_n(
                trap_subset.iter().filter(|c| c.v3_false_hit).count() as f64 / t_den,
                4,
            ),
        });
        let _ = total;
    }

    let distilled_prototypes: Vec<DistilledPrototypeSummary> = engine_v3
        .distiller
        .prototypes()
        .iter()
        .map(|p| DistilledPrototypeSummary {
            id: p.id.clone(),
            label: p.label.clone(),
            unit: p.unit.clone(),
            learned_cutoff: p.learned_cutoff,
            cutoff_source: p.cutoff_source.clone(),
            causal_steps: p.causal_steps.iter().map(|s| s.label.clone()).collect(),
            sample_count: p.sample_count,
            top_anchors: p
                .anchor_terms
                .iter()
                .filter(|t| t.chars().count() >= 2)
                .take(8)
                .cloned()
                .collect(),
        })
        .collect();
    let learned_cutoff_count = distilled_prototypes
        .iter()
        .filter(|p| p.learned_cutoff.is_some())
        .count();

    let total_cases = case_results.len();
    let v2_accuracy = round_n(v2_passed_total as f64 / total_cases.max(1) as f64, 4);
    let v3_accuracy = round_n(v3_passed_total as f64 / total_cases.max(1) as f64, 4);
    let v2_paraphrase_recall = round_n(
        v2_paraphrase_hits as f64 / paraphrase_total.max(1) as f64,
        4,
    );
    let v3_paraphrase_recall = round_n(
        v3_paraphrase_hits as f64 / paraphrase_total.max(1) as f64,
        4,
    );
    let v2_false_hit_rate = round_n(v2_false_hits as f64 / trap_total.max(1) as f64, 4);
    let v3_false_hit_rate = round_n(v3_false_hits as f64 / trap_total.max(1) as f64, 4);
    let v3_token_savings_ratio = if v3_prompt_tokens > 0 {
        round_n(v3_saved_tokens as f64 / v3_prompt_tokens as f64, 4)
    } else {
        0.0
    };
    let all_passed = v3_passed_total == total_cases && v3_false_hits == 0;

    let now_ms = current_epoch_ms();
    Ok(ZeroShotBenchmarkReport {
        run_id: format!("zs_v3_{now_ms}"),
        timestamp: now_ms,
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 2),
        unseen_domain_count: 4,
        seed_queries: seeds.len(),
        total_cases,
        v2_accuracy,
        v3_accuracy,
        v2_paraphrase_recall,
        v3_paraphrase_recall,
        v2_false_hit_rate,
        v3_false_hit_rate,
        v2_false_hits,
        v3_false_hits,
        v3_token_savings_ratio,
        distilled_prototype_count: distilled_prototypes.len(),
        learned_cutoff_count,
        all_passed,
        by_domain,
        distilled_prototypes,
        cases: case_results,
    })
}
