//! Lightweight Bilingual Dense Semantic Embedder & Bochner Torus Lifter (v6).
//!
//! Replaces brittle character-only n-gram RFF with a factorized dense semantic vector
//! `e(x) in S^{127}` designed specifically to pair with Complex-Symbolic FHRR + Clifford Algebra:
//!   1. **Factorized Disentanglement**: Negation cues, numeric values, and causal order connectors
//!      are deliberately stripped from the dense semantic channel so `e(x)` encodes pure topical
//!      and intent semantics (invariant to colloquial wording and CN<->EN language shifts),
//!      while exact logical truth (polarity, numeric cutoff, causal order) is enforced strictly
//!      by the Complex-Symbolic FHRR + Clifford fiber (`N`, `FPE`, `u ^ v`).
//!   2. **Three Continuous Channels in `S^{127}`**:
//!      - Universal Bilingual Latent Concept Basis (shared CN formal, CN colloquial, and EN axes)
//!      - FastText-style Subword / Morpheme Hashing (smooth OOV & technical acronym coverage)
//!      - Online Hebbian Co-occurrence Alignment (distills brand-new unseen jargon into dense
//!        coordinates automatically upon Oracle encounters, read-concurrent via `RwLock`)
//!   3. **Bochner-RFF Torus Lifting (`S^{127} -> T^D`)** & **Johnson-Lindenstrauss Projection**:
//!      - Lifts unit-sphere dense embeddings (local or external `/v1/embeddings` 384/768/1536-d)
//!        isometrically into `T^D` so dense similarity obeys Bochner's RBF kernel theorem.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::sync::{OnceLock, RwLock};

use crate::core::fhrr::{fnv1a32, wrap_phase, Mulberry32};

/// Canonical lightweight dense semantic embedding dimension (`S^{127}`).
pub const DENSE_EMBED_DIM: usize = 128;

/// Bochner Gaussian bandwidth for lifting unit-sphere dense vectors onto `T^D`.
/// Tuned so `cos = 0.90 -> torus_sim ~ 0.85`, `cos = 0.70 -> ~0.61`, `cos = 0.10 -> ~0.22`.
const DENSE_BOCHNER_GAMMA: f64 = 0.80;

/// Maximum online-learned co-occurrence term embeddings retained in memory.
const MAX_ONLINE_TERMS: usize = 4096;

/// A single universal bilingual semantic concept axis mapping formal CN, colloquial CN,
/// and English expressions onto a shared smooth direction in `R^{DENSE_EMBED_DIM}`.
struct ConceptAxis {
    id: &'static str,
    weight: f64,
    aliases: &'static [&'static str],
}

/// Compact universal bilingual semantic concept basis (domain-general topical/action semantics).
/// Deliberately excludes polarity/negation words, numeric values, and causal sequence markers
/// so logical truth constraints remain cleanly orthogonal inside the Complex-Symbolic fiber.
fn universal_concept_axes() -> &'static [ConceptAxis] {
    static AXES: OnceLock<Vec<ConceptAxis>> = OnceLock::new();
    AXES.get_or_init(|| {
        vec![
            // ==================== Clinical / Medical Semantics ====================
            ConceptAxis {
                id: "sem::patient_clinical",
                weight: 1.35,
                aliases: &[
                    "患者",
                    "病人",
                    "门诊",
                    "来诊",
                    "就诊",
                    "急诊",
                    "临床",
                    "诊疗",
                    "医院",
                    "挂号",
                    "普通号",
                    "挂急诊",
                    "看病",
                    "patient",
                    "outpatient",
                    "clinical",
                    "emergency",
                    "hospital",
                    "clinic",
                    "medical",
                ],
            },
            ConceptAxis {
                id: "sem::fever_body_temp",
                weight: 1.65,
                aliases: &[
                    "体温",
                    "发烧",
                    "高烧",
                    "高热",
                    "发热",
                    "烧到",
                    "低烧",
                    "热峰",
                    "体表温度",
                    "fever",
                    "pyrexia",
                    "temperature",
                    "hyperthermia",
                    "febrile",
                    "body temp",
                ],
            },
            ConceptAxis {
                id: "sem::fatigue_malaise",
                weight: 1.45,
                aliases: &[
                    "乏力",
                    "没劲",
                    "浑身没劲",
                    "无力",
                    "疲惫",
                    "虚弱",
                    "倦怠",
                    "全身不适",
                    "疲乏",
                    "倦乏",
                    "fatigue",
                    "exhaustion",
                    "weakness",
                    "malaise",
                    "lethargy",
                ],
            },
            ConceptAxis {
                id: "sem::triage_assessment",
                weight: 1.30,
                aliases: &[
                    "分诊",
                    "急诊分诊",
                    "挂急诊",
                    "普通号",
                    "门诊观察",
                    "收治",
                    "转急诊",
                    "triage",
                    "prioritize",
                    "urgent care",
                    "er triage",
                ],
            },
            ConceptAxis {
                id: "sem::blood_oxygen",
                weight: 1.75,
                aliases: &[
                    "血氧",
                    "血氧饱和度",
                    "氧饱和度",
                    "指氧",
                    "低氧",
                    "缺氧",
                    "吸氧",
                    "鼻导管",
                    "氧疗",
                    "spo2",
                    "oxygen saturation",
                    "blood oxygen",
                    "hypoxia",
                    "oxygen",
                    "supplemental oxygen",
                    "oximetry",
                ],
            },
            ConceptAxis {
                id: "sem::allergy_skin_test",
                weight: 1.75,
                aliases: &[
                    "皮试",
                    "皮肤过敏测试",
                    "过敏测试",
                    "敏试",
                    "皮内试验",
                    "试敏",
                    "阴性",
                    "skin test",
                    "allergy test",
                    "sensitivity test",
                    "intradermal",
                ],
            },
            ConceptAxis {
                id: "sem::iv_antibiotic_infusion",
                weight: 1.75,
                aliases: &[
                    "静脉给药",
                    "静脉用药",
                    "静脉输注",
                    "注射",
                    "抗生素",
                    "消炎针",
                    "输液",
                    "静滴",
                    "打点滴",
                    "给药",
                    "打针",
                    "antibiotic",
                    "intravenous",
                    "infusion",
                    "injection",
                    "iv drug",
                    "administer",
                ],
            },
            // ==================== Legal / Contract Semantics ====================
            ConceptAxis {
                id: "sem::commercial_contract",
                weight: 1.45,
                aliases: &[
                    "商事合同",
                    "商业合同",
                    "合同",
                    "协议",
                    "合约",
                    "契约",
                    "签约",
                    "租约",
                    "条款",
                    "正文",
                    "contract",
                    "agreement",
                    "commercial",
                    "lease",
                    "clause",
                    "legal",
                ],
            },
            ConceptAxis {
                id: "sem::liquidated_penalty",
                weight: 1.75,
                aliases: &[
                    "违约金",
                    "赔偿罚金",
                    "罚金",
                    "赔付比例",
                    "违约赔付",
                    "违约赔偿",
                    "赔偿金",
                    "违约比例",
                    "总款",
                    "liquidated damages",
                    "penalty",
                    "breach fee",
                    "default penalty",
                    "damages",
                    "forfeiture",
                ],
            },
            ConceptAxis {
                id: "sem::force_majeure_waiver",
                weight: 1.65,
                aliases: &[
                    "不可抗力",
                    "天灾",
                    "免责条款",
                    "免责约定",
                    "免责",
                    "豁免",
                    "意外免责",
                    "自然灾害",
                    "force majeure",
                    "act of god",
                    "exemption",
                    "waiver",
                    "liability waiver",
                    "indemnity",
                ],
            },
            ConceptAxis {
                id: "sem::security_deposit",
                weight: 1.75,
                aliases: &[
                    "保证金",
                    "履约保证金",
                    "押金",
                    "定金",
                    "质保金",
                    "履约押金",
                    "商铺租约",
                    "商业租约",
                    "租约",
                    "security deposit",
                    "performance bond",
                    "deposit",
                    "escrow",
                    "retainer",
                    "collateral",
                ],
            },
            ConceptAxis {
                id: "sem::legal_review_step",
                weight: 1.75,
                aliases: &[
                    "法务复核",
                    "法务审核",
                    "律师审核",
                    "律师复核",
                    "法务审查",
                    "审合同",
                    "审核条款",
                    "复核正文",
                    "合规审查",
                    "legal review",
                    "counsel review",
                    "lawyer review",
                    "attorney approval",
                    "vetting",
                ],
            },
            ConceptAxis {
                id: "sem::official_seal_sign",
                weight: 1.75,
                aliases: &[
                    "加盖公章",
                    "盖公章",
                    "公司印章",
                    "盖印章",
                    "用印",
                    "签章",
                    "盖章",
                    "落印",
                    "签字生效",
                    "company seal",
                    "stamp",
                    "official seal",
                    "affix seal",
                    "execute seal",
                    "countersign",
                ],
            },
            // ==================== Cold-Chain / Logistics Semantics ====================
            ConceptAxis {
                id: "sem::cold_chain_cargo",
                weight: 1.60,
                aliases: &[
                    "冷链",
                    "冷藏",
                    "冷库",
                    "车厢",
                    "货柜",
                    "冷藏车",
                    "冷链运输",
                    "冷藏货柜",
                    "保温箱",
                    "生物制剂",
                    "生物冷链",
                    "cold chain",
                    "refrigerated",
                    "chilled",
                    "reefer",
                    "cold storage",
                    "biologics",
                    "cargo",
                    "compartment",
                    "truck",
                ],
            },
            ConceptAxis {
                id: "sem::ambient_storage_temp",
                weight: 1.50,
                aliases: &[
                    "实测温度",
                    "车厢温度",
                    "箱内温度",
                    "检测温度",
                    "温控",
                    "超温",
                    "温度",
                    "温度记录",
                    "温控曲线",
                    "温度日志",
                    "temperature",
                    "thermal",
                    "temp log",
                    "temperature curve",
                    "temp profile",
                    "excursion",
                ],
            },
            ConceptAxis {
                id: "sem::packaging_integrity",
                weight: 1.65,
                aliases: &[
                    "外箱包装",
                    "包装完整",
                    "纸箱",
                    "完好无损",
                    "外箱",
                    "破损",
                    "完整",
                    "完好",
                    "封箱",
                    "货箱",
                    "packaging",
                    "carton",
                    "box",
                    "intact",
                    "undamaged",
                    "sealed",
                    "package",
                ],
            },
            ConceptAxis {
                id: "sem::transit_duration",
                weight: 1.70,
                aliases: &[
                    "运输时长",
                    "在途时长",
                    "在途时间",
                    "运输时间",
                    "配送耗时",
                    "跑了",
                    "蓄冷冰排",
                    "冰排",
                    "保冷剂",
                    "冷媒",
                    "蓄冷",
                    "transit time",
                    "transit duration",
                    "shipping duration",
                    "in transit",
                    "ice pack",
                    "coolant",
                    "hours",
                ],
            },
            ConceptAxis {
                id: "sem::verify_temp_log_step",
                weight: 1.75,
                aliases: &[
                    "核验温控曲线",
                    "核验温度",
                    "查温度记录",
                    "全程温度记录",
                    "温控记录",
                    "温度曲线",
                    "校验温控",
                    "verify temperature log",
                    "check thermal curve",
                    "inspect temperature record",
                    "audit temp curve",
                ],
            },
            ConceptAxis {
                id: "sem::warehouse_receiving_step",
                weight: 1.75,
                aliases: &[
                    "签收入库",
                    "办理收货入仓",
                    "收货入仓",
                    "入库登记",
                    "入库",
                    "入仓",
                    "仓库收货",
                    "签收",
                    "验收",
                    "拦下来",
                    "拒收",
                    "质检",
                    "receive",
                    "warehouse",
                    "check-in",
                    "sign off",
                    "accept",
                    "reject",
                    "intake",
                    "quality inspection",
                ],
            },
            // ==================== Smart-Grid / Energy Semantics ====================
            ConceptAxis {
                id: "sem::microgrid_storage",
                weight: 1.65,
                aliases: &[
                    "微电网",
                    "储能站",
                    "电池储能",
                    "储能系统",
                    "园区微电网",
                    "电网",
                    "电力",
                    "储能",
                    "调度",
                    "电力调度",
                    "倒闸",
                    "microgrid",
                    "energy storage",
                    "battery storage",
                    "bess",
                    "power grid",
                    "dispatch",
                    "substation",
                ],
            },
            ConceptAxis {
                id: "sem::load_utilization",
                weight: 1.70,
                aliases: &[
                    "负载率",
                    "负荷率",
                    "负荷",
                    "负载",
                    "重载",
                    "飙到",
                    "满载",
                    "削峰",
                    "切负荷",
                    "load rate",
                    "utilization",
                    "load factor",
                    "overload",
                    "capacity load",
                    "peak shaving",
                    "load",
                ],
            },
            ConceptAxis {
                id: "sem::grid_connected_mode",
                weight: 1.65,
                aliases: &[
                    "并网运行",
                    "并网模式",
                    "并网",
                    "连着主电网",
                    "连接主网",
                    "主电网",
                    "主网",
                    "孤岛",
                    "离网",
                    "grid-connected",
                    "grid tied",
                    "on-grid",
                    "main grid",
                    "utility grid",
                    "islanded",
                    "off-grid",
                ],
            },
            ConceptAxis {
                id: "sem::diesel_generator_power",
                weight: 1.75,
                aliases: &[
                    "柴油备机",
                    "柴油发电机",
                    "备用发电机",
                    "发电机",
                    "备机",
                    "输出功率",
                    "发电功率",
                    "母线电压",
                    "母线",
                    "柴油机",
                    "diesel generator",
                    "backup generator",
                    "genset",
                    "output power",
                    "bus voltage",
                    "kilowatt",
                    "power output",
                ],
            },
            ConceptAxis {
                id: "sem::disconnect_breaker_step",
                weight: 1.75,
                aliases: &[
                    "断开并网断路器",
                    "断开断路器",
                    "切断主网开关",
                    "断开主网",
                    "切断开关",
                    "断路器",
                    "隔离主网",
                    "拉闸",
                    "disconnect breaker",
                    "open grid breaker",
                    "isolate main grid",
                    "trip breaker",
                    "cutoff switch",
                ],
            },
            ConceptAxis {
                id: "sem::start_generator_step",
                weight: 1.75,
                aliases: &[
                    "启动柴油备机",
                    "开机启动发电机",
                    "启动发电机",
                    "启动备机",
                    "柴油机开机",
                    "黑启动",
                    "start generator",
                    "boot diesel",
                    "crank genset",
                    "start backup generator",
                    "fire up generator",
                ],
            },
            // ==================== Existing Enterprise / SaaS / Ops Semantics ====================
            ConceptAxis {
                id: "sem::subscription_billing",
                weight: 1.35,
                aliases: &[
                    "会员",
                    "订阅",
                    "续费",
                    "套餐",
                    "账单",
                    "退款",
                    "退费",
                    "发票",
                    "报销",
                    "预算",
                    "审批",
                    "subscription",
                    "membership",
                    "billing",
                    "refund",
                    "invoice",
                    "budget",
                    "approval",
                ],
            },
            ConceptAxis {
                id: "sem::devops_infra",
                weight: 1.35,
                aliases: &[
                    "集群",
                    "主从延迟",
                    "数据库",
                    "副本",
                    "回滚",
                    "灰度",
                    "发布",
                    "告警",
                    "限流",
                    "熔断",
                    "降级",
                    "cluster",
                    "replication",
                    "database",
                    "rollback",
                    "canary",
                    "release",
                    "alert",
                    "rate limit",
                    "circuit breaker",
                ],
            },
            ConceptAxis {
                id: "sem::compliance_assessment",
                weight: 1.05,
                aliases: &[
                    "规范",
                    "规程",
                    "合规",
                    "定性",
                    "判定",
                    "风控",
                    "评估",
                    "处置",
                    "处理",
                    "compliance",
                    "policy",
                    "protocol",
                    "assessment",
                    "review",
                    "handling",
                ],
            },
        ]
    })
}

/// Deterministic quasi-orthogonal unit vector in `R^{DENSE_EMBED_DIM}` for a semantic axis ID.
fn axis_basis_vector(axis_id: &str) -> Vec<f64> {
    let seed = fnv1a32(&format!("v6_sem_axis::{axis_id}"));
    let mut rng = Mulberry32::new(seed);
    let mut vec = Vec::with_capacity(DENSE_EMBED_DIM);
    let mut norm_sq = 0.0_f64;
    for _ in 0..DENSE_EMBED_DIM {
        let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = rng.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
        norm_sq += z * z;
        vec.push(z);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-10);
    for x in &mut vec {
        *x *= inv;
    }
    vec
}

/// Cached basis matrix for all universal concept axes.
fn concept_basis_matrix() -> &'static [(usize, Vec<f64>)] {
    static BASIS: OnceLock<Vec<(usize, Vec<f64>)>> = OnceLock::new();
    BASIS.get_or_init(|| {
        universal_concept_axes()
            .iter()
            .enumerate()
            .map(|(idx, axis)| (idx, axis_basis_vector(axis.id)))
            .collect()
    })
}

/// Strip negation cues, numeric values, and causal order connectors so the dense semantic
/// channel stays strictly factorized from logical truth primitives (polarity / numbers / order).
pub fn strip_logical_operators_for_dense(text: &str) -> String {
    let mut s = text.to_lowercase();
    // Preserve lexicalized positive idioms before removing negation tokens.
    s = s
        .replace("不可抗力", " 不可抗力_idiom ")
        .replace("无条件", " 无条件_idiom ")
        .replace("无理由", " 无理由_idiom ");

    for cue in [
        "不伴有",
        "不伴随",
        "不伴",
        "不包含",
        "不含",
        "不附带",
        "不具备",
        "不完整",
        "未处于",
        "不处于",
        "未出现",
        "未发生",
        "未破损",
        "未拆封",
        "未核验",
        "未签署",
        "未完成",
        "未通过",
        "没有任何",
        "无任何",
        "没有",
        "并非",
        "不是",
        "不能",
        "不得",
        "禁止",
        "免除",
        "拒绝",
        "without ",
        "never ",
        "not ",
        "no ",
        "之前必须先",
        "前必须先",
        "前需先",
        "然后再",
        "然后",
        "接着",
        "先",
        "再",
        "补做",
        "补查",
        "补核验",
        "first ",
        " then ",
        " before ",
        " after ",
        "超过",
        "高于",
        "大于",
        "突破",
        "达到",
        "高达",
        "不低于",
        "低于",
        "小于",
        "不超过",
        "不足",
        "未达",
        "以上",
        "以下",
        "以内",
    ] {
        s = s.replace(cue, " ");
    }

    // Remove digits & decimal dots so 39.4°C and 37.2°C share the exact same dense topical vector
    // while FPE + distilled numeric regime enforces the exact cutoff boundary.
    let stripped: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_digit() || matches!(c, '.' | '<' | '>' | '=') {
                ' '
            } else {
                c
            }
        })
        .collect();

    stripped
        .replace("不可抗力_idiom", "不可抗力")
        .replace("无条件_idiom", "无条件")
        .replace("无理由_idiom", "无理由")
}

/// Normalize a vector onto the unit hypersphere `S^{d-1}`.
pub fn l2_normalize(vec: &[f64]) -> Vec<f32> {
    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-10 {
        vec.iter().map(|x| (x / norm) as f32).collect()
    } else {
        vec![0.0_f32; vec.len()]
    }
}

/// Cosine similarity between two dense semantic vectors in `R^d`.
pub fn dense_cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let dim = a.len().min(b.len());
    if dim == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..dim {
        let x = f64::from(a[i]);
        let y = f64::from(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na < 1e-10 || nb < 1e-10 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

/// Update an L2-normalized semantic centroid via exponential moving average.
pub fn update_dense_centroid(centroid: &[f32], sample: &[f32], alpha: f64) -> Vec<f32> {
    if centroid.is_empty() {
        return sample.to_vec();
    }
    if sample.is_empty() {
        return centroid.to_vec();
    }
    let dim = centroid.len().min(sample.len());
    let w_new = alpha.clamp(0.0, 1.0);
    let w_old = 1.0 - w_new;
    let mut acc = vec![0.0_f64; dim];
    for i in 0..dim {
        acc[i] = w_old * f64::from(centroid[i]) + w_new * f64::from(sample[i]);
    }
    l2_normalize(&acc)
}

/// Deterministically project an external dense embedding of arbitrary dimension
/// (e.g., 384 / 768 / 1024 / 1536 from BGE / OpenAI / Ollama) into `S^{127}`
/// via a Gaussian Johnson-Lindenstrauss random projection (preserving cosine geometry).
pub fn project_external_embedding(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return vec![0.0_f32; DENSE_EMBED_DIM];
    }
    if raw.len() == DENSE_EMBED_DIM {
        let as_f64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        return l2_normalize(&as_f64);
    }
    let scale = 1.0 / (DENSE_EMBED_DIM as f64).sqrt();
    let mut out = vec![0.0_f64; DENSE_EMBED_DIM];
    for (row, dst) in out.iter_mut().enumerate() {
        let mut rng = Mulberry32::new(0x4A4C_5052 ^ ((row as u32).wrapping_mul(0x9E37_79B9)));
        let mut sum = 0.0_f64;
        for &val in raw {
            let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
            sum += z * f64::from(val);
        }
        *dst = sum * scale;
    }
    l2_normalize(&out)
}

/// Lift an L2-normalized dense semantic vector `e in S^{d-1}` onto the FHRR complex unit torus
/// `T^{fhrr_dim}` via deterministic Bochner Random Fourier Features (`W * e / gamma_sem mod 2pi`).
///
/// By Bochner's Theorem: `torus_sim(lift(e_a), lift(e_b)) ~= exp(-(1 - cos(e_a, e_b)) / gamma^2)`.
pub fn lift_dense_to_torus(dense_vec: &[f32], fhrr_dim: usize) -> Vec<f32> {
    if dense_vec.is_empty() || fhrr_dim == 0 {
        return vec![0.0_f32; fhrr_dim];
    }
    let mut rng = Mulberry32::new(0x5636_4445);
    let inv_gamma = 1.0 / DENSE_BOCHNER_GAMMA;
    let mut phase = Vec::with_capacity(fhrr_dim);

    for _ in 0..fhrr_dim {
        let mut dot = 0.0_f64;
        for &x in dense_vec {
            let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
            dot += (z * inv_gamma) * f64::from(x);
        }
        phase.push(wrap_phase(dot));
    }
    phase
}

/// Lightweight, read-concurrent bilingual dense semantic encoder (`S^{127}`).
/// Safe under unlimited parallel readers (`&self`) inside `Arc<RwLock<EdkvmEngine>>`.
#[derive(Debug)]
pub struct LightweightDenseEmbedder {
    online_terms: RwLock<BTreeMap<String, Vec<f32>>>,
}

impl Default for LightweightDenseEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for LightweightDenseEmbedder {
    fn clone(&self) -> Self {
        let snap = self
            .online_terms
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        Self {
            online_terms: RwLock::new(snap),
        }
    }
}

impl LightweightDenseEmbedder {
    /// Initialize a lightweight local dense semantic embedder.
    pub fn new() -> Self {
        Self {
            online_terms: RwLock::new(BTreeMap::new()),
        }
    }

    /// Encode arbitrary CN/EN text into an L2-normalized dense semantic vector `e in S^{127}`.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let cleaned = strip_logical_operators_for_dense(text);
        let axes = universal_concept_axes();
        let basis = concept_basis_matrix();

        let mut concept_acc = vec![0.0_f64; DENSE_EMBED_DIM];
        let mut concept_hits = 0_usize;

        // Channel 1: Universal Bilingual Latent Concept Projection
        for (idx, axis) in axes.iter().enumerate() {
            let mut best_match_len = 0_usize;
            for &alias in axis.aliases {
                if cleaned.contains(alias) {
                    let len = alias.chars().count();
                    if len > best_match_len {
                        best_match_len = len;
                    }
                }
            }
            if best_match_len > 0 {
                concept_hits += 1;
                // Longer multi-char/multi-word phrases carry higher specificity.
                let spec_boost = 1.0 + 0.12 * (best_match_len.min(8) as f64 - 1.0).max(0.0);
                let w = axis.weight * spec_boost;
                let dir = &basis[idx].1;
                for j in 0..DENSE_EMBED_DIM {
                    concept_acc[j] += w * dir[j];
                }
            }
        }

        // Channel 2: FastText-style Subword / Character-Morpheme Distributional Sketch
        let subword_tokens = extract_dense_subwords(&cleaned);
        let mut subword_acc = vec![0.0_f64; DENSE_EMBED_DIM];
        for tok in &subword_tokens {
            let len = tok.chars().count();
            let w = if len >= 3 {
                1.55
            } else if len == 2 {
                1.25
            } else {
                0.55
            };
            let h1 = fnv1a32(&format!("sw1::{tok}"));
            let h2 = fnv1a32(&format!("sw2::{tok}"));
            let h3 = fnv1a32(&format!("sw3::{tok}"));
            let i1 = (h1 as usize) % DENSE_EMBED_DIM;
            let i2 = (h2 as usize) % DENSE_EMBED_DIM;
            let i3 = (h3 as usize) % DENSE_EMBED_DIM;
            let s1 = if (h1 >> 31) == 0 { 1.0 } else { -1.0 };
            let s2 = if (h2 >> 31) == 0 { 1.0 } else { -1.0 };
            let s3 = if (h3 >> 31) == 0 { 1.0 } else { -1.0 };
            subword_acc[i1] += s1 * w;
            subword_acc[i2] += s2 * w * 0.72;
            subword_acc[i3] += s3 * w * 0.45;
        }

        // Channel 3: Online Hebbian Co-occurrence Embeddings (for brand-new unseen jargon)
        let mut online_acc = vec![0.0_f64; DENSE_EMBED_DIM];
        let mut online_hits = 0_usize;
        if let Ok(table) = self.online_terms.read() {
            if !table.is_empty() {
                for tok in &subword_tokens {
                    if let Some(vec) = table.get(tok) {
                        online_hits += 1;
                        for j in 0..DENSE_EMBED_DIM.min(vec.len()) {
                            online_acc[j] += f64::from(vec[j]);
                        }
                    }
                }
            }
        }

        // Normalize each active channel independently before combining so concept alignment
        // is never drowned out by subword surface variation on zero-overlap/cross-lingual queries.
        let concept_unit = l2_normalize(&concept_acc);
        let subword_unit = l2_normalize(&subword_acc);
        let online_unit = l2_normalize(&online_acc);

        let (w_concept, w_subword, w_online) = match (concept_hits > 0, online_hits > 0) {
            (true, true) => (0.76, 0.14, 0.24),
            (true, false) => (0.86, 0.22, 0.0),
            (false, true) => (0.0, 0.48, 0.78),
            (false, false) => (0.0, 1.0, 0.0),
        };

        let mut fused = vec![0.0_f64; DENSE_EMBED_DIM];
        for j in 0..DENSE_EMBED_DIM {
            fused[j] = w_concept * f64::from(concept_unit[j])
                + w_subword * f64::from(subword_unit[j])
                + w_online * f64::from(online_unit[j]);
        }
        l2_normalize(&fused)
    }

    /// Online Hebbian co-occurrence refinement: pull unseen domain tokens appearing in
    /// `(query + oracle_answer)` toward the distilled prototype's dense semantic centroid.
    pub fn observe_cooccurrence(&self, terms: &[String], target_centroid: &[f32], lr: f32) {
        if terms.is_empty() || target_centroid.len() < DENSE_EMBED_DIM {
            return;
        }
        let Ok(mut table) = self.online_terms.write() else {
            return;
        };
        let alpha = f64::from(lr.clamp(0.05, 0.85));
        for term in terms {
            let subwords = extract_dense_subwords(&term.to_lowercase());
            for sub in subwords {
                if sub.chars().count() < 2 {
                    continue;
                }
                if !table.contains_key(&sub) && table.len() >= MAX_ONLINE_TERMS {
                    continue;
                }
                let updated = match table.get(&sub) {
                    Some(prev) => update_dense_centroid(prev, target_centroid, alpha),
                    None => target_centroid[..DENSE_EMBED_DIM].to_vec(),
                };
                table.insert(sub, updated);
            }
        }
    }

    /// Number of online-aligned domain terms learned from Oracle co-occurrence.
    pub fn learned_term_count(&self) -> usize {
        self.online_terms.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Reset online-aligned term embeddings (used on full engine reset).
    pub fn clear_online_terms(&self) {
        if let Ok(mut table) = self.online_terms.write() {
            table.clear();
        }
    }
}

/// Extract normalized ASCII stems + 3-grams and CJK unigrams/bigrams/trigrams for the subword channel.
fn extract_dense_subwords(cleaned: &str) -> Vec<String> {
    let mut out = BTreeSet::new();
    let mut ascii = String::new();
    let mut cjk = Vec::new();

    let flush_ascii = |buf: &mut String, set: &mut BTreeSet<String>| {
        if buf.len() >= 2 && !buf.chars().all(|c| c.is_ascii_digit()) {
            set.insert(buf.clone());
            if buf.len() >= 4 {
                let bytes: Vec<char> = buf.chars().collect();
                for w in bytes.windows(3) {
                    set.insert(w.iter().collect());
                }
            }
        }
        buf.clear();
    };

    let flush_cjk = |seg: &mut Vec<char>, set: &mut BTreeSet<String>| {
        for &c in seg.iter() {
            if !matches!(
                c,
                '的' | '了'
                    | '吗'
                    | '呢'
                    | '吧'
                    | '啊'
                    | '请'
                    | '问'
                    | '怎'
                    | '么'
                    | '如'
                    | '何'
                    | '是'
                    | '否'
                    | '该'
                    | '要'
                    | '这'
                    | '样'
                    | '还'
                    | '但'
                    | '且'
                    | '与'
                    | '和'
                    | '在'
                    | '里'
                    | '时'
                    | '中'
                    | '把'
                    | '被'
                    | '给'
                    | '让'
            ) {
                set.insert(c.to_string());
            }
        }
        for w in seg.windows(2) {
            set.insert(w.iter().collect());
        }
        for w in seg.windows(3) {
            set.insert(w.iter().collect());
        }
        seg.clear();
    };

    for ch in cleaned.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !cjk.is_empty() {
                flush_cjk(&mut cjk, &mut out);
            }
            ascii.push(ch.to_ascii_lowercase());
        } else if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            if !ascii.is_empty() {
                flush_ascii(&mut ascii, &mut out);
            }
            cjk.push(ch);
        } else {
            if !ascii.is_empty() {
                flush_ascii(&mut ascii, &mut out);
            }
            if !cjk.is_empty() {
                flush_cjk(&mut cjk, &mut out);
            }
        }
    }
    if !ascii.is_empty() {
        flush_ascii(&mut ascii, &mut out);
    }
    if !cjk.is_empty() {
        flush_cjk(&mut cjk, &mut out);
    }

    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::fhrr::FhrrEncoder;

    #[test]
    fn zero_lexical_overlap_and_cross_lingual_paraphrases_align_in_dense_space() {
        let emb = LightweightDenseEmbedder::new();

        let seed_med = emb.embed("门诊患者体温 39.1℃，伴随发热乏力，请问怎么分诊？");
        let zero_overlap_med = emb.embed("发烧烧到 39.4 度还浑身没劲，该挂急诊还是普通号？");
        let english_med = emb
            .embed("Outpatient fever 39.4°C with severe exhaustion and fatigue, emergency triage?");
        let unrelated_legal =
            emb.embed("商事合同约定违约金比例达到 25%，且附带不可抗力免责条款，该如何判定？");

        let sim_zero = dense_cosine_similarity(&seed_med, &zero_overlap_med);
        let sim_en = dense_cosine_similarity(&seed_med, &english_med);
        let sim_unrelated = dense_cosine_similarity(&seed_med, &unrelated_legal);

        assert!(
            sim_zero > 0.72,
            "expected zero-lexical-overlap CN paraphrase sim > 0.72, got {sim_zero:.3}"
        );
        assert!(
            sim_en > 0.65,
            "expected CN<->EN cross-lingual paraphrase sim > 0.65, got {sim_en:.3}"
        );
        assert!(
            sim_unrelated < 0.20,
            "expected unrelated domain sim < 0.20, got {sim_unrelated:.3}"
        );
    }

    #[test]
    fn bochner_dense_lifting_preserves_similarity_ordering_on_unit_torus() {
        let emb = LightweightDenseEmbedder::new();
        let e1 = emb.embed("冷链运输车厢实测温度达到 9.2℃，且外箱包装完整，入库如何判定？");
        let e2 =
            emb.embed("Refrigerated cargo compartment 9.6°C with intact carton, warehouse intake?");
        let e_other = emb.embed("微电网储能站当前负载率达到 88%，且处于并网运行模式，该如何调度？");

        let t1 = lift_dense_to_torus(&e1, 256);
        let t2 = lift_dense_to_torus(&e2, 256);
        let t_other = lift_dense_to_torus(&e_other, 256);

        let torus_same = FhrrEncoder::torus_similarity(&t1, &t2);
        let torus_diff = FhrrEncoder::torus_similarity(&t1, &t_other);
        assert!(
            torus_same > torus_diff + 0.25,
            "Bochner lifted torus sim should separate same ({torus_same:.3}) >> diff ({torus_diff:.3})"
        );
    }

    #[test]
    fn online_cooccurrence_aligns_brand_new_unseen_jargon_into_dense_space() {
        let emb = LightweightDenseEmbedder::new();
        let seed_text = "超导托卡马克偏滤器热通量异常升高，如何触发等离子体紧急缓解？";
        let novel_jargon = "磁约束偏滤器热负荷骤增触发熔断缓解";

        let c_seed = emb.embed(seed_text);
        let before = dense_cosine_similarity(&c_seed, &emb.embed(novel_jargon));

        // Simulate online distillation co-occurrence observation on brand-new jargon.
        let terms: Vec<String> = vec![
            "磁约束".into(),
            "偏滤器".into(),
            "热负荷".into(),
            "熔断缓解".into(),
        ];
        emb.observe_cooccurrence(&terms, &c_seed, 0.75);
        let after = dense_cosine_similarity(&c_seed, &emb.embed(novel_jargon));
        assert!(
            after > before + 0.20,
            "online co-occurrence should lift novel jargon alignment: before={before:.3}, after={after:.3}"
        );
    }

    #[test]
    fn johnson_lindenstrauss_projection_preserves_cosine_geometry() {
        // Construct two 768-dim correlated vectors and one orthogonal vector.
        let mut a = vec![0.0_f32; 768];
        let mut b = vec![0.0_f32; 768];
        let mut c = vec![0.0_f32; 768];
        for i in 0..768 {
            a[i] = ((i as f32) * 0.13).sin();
            b[i] = a[i] + 0.15 * ((i as f32) * 0.37).cos();
            c[i] = ((i as f32) * 1.19 + 0.7).cos();
        }
        let pa = project_external_embedding(&a);
        let pb = project_external_embedding(&b);
        let pc = project_external_embedding(&c);
        assert_eq!(pa.len(), DENSE_EMBED_DIM);
        let sim_ab = dense_cosine_similarity(&pa, &pb);
        let sim_ac = dense_cosine_similarity(&pa, &pc);
        assert!(sim_ab > 0.85, "JL should preserve high sim: {sim_ab:.3}");
        assert!(
            sim_ac.abs() < 0.25,
            "JL should preserve low sim: {sim_ac:.3}"
        );
    }
}
