//! Security & Agent Integrity Guards:
//!   1. Tenant / User / System-Prompt Namespace Isolation (zero cross-tenant leakage)
//!   2. PII, Password, Secret & Credential Detection (blocks unsafe caching & writeback)
//!   3. Agent Tool-Loop & Real-Time / Side-Effect Volatility Bypass

use std::sync::OnceLock;

use regex::Regex;

use crate::core::fhrr::fnv1a32;
use crate::domain::{BypassReason, EdkvmConfig};

/// Canonical isolation scope attached to every request entering ED-KVM.
#[derive(Debug, Clone)]
pub struct RequestScope {
    pub tenant_id: String,
    pub user_id: String,
    pub system_fingerprint: String,
    pub model_fingerprint: Option<String>,
    pub has_tools: bool,
    pub has_tool_messages: bool,
    pub multi_turn_context: Option<String>,
    pub response_format_fingerprint: Option<String>,
    pub expects_json: bool,
    pub tools_fingerprint: Option<String>,
    pub temperature: Option<f64>,
    pub choice_count_n: Option<usize>,
    pub has_multimodal_input: bool,
}

impl Default for RequestScope {
    fn default() -> Self {
        Self {
            tenant_id: "public".to_string(),
            user_id: "default".to_string(),
            system_fingerprint: "default".to_string(),
            model_fingerprint: None,
            has_tools: false,
            has_tool_messages: false,
            multi_turn_context: None,
            response_format_fingerprint: None,
            expects_json: false,
            tools_fingerprint: None,
            temperature: None,
            choice_count_n: None,
            has_multimodal_input: false,
        }
    }
}

impl RequestScope {
    /// Construct an isolated scope from explicit tenant/user/system prompt metadata.
    pub fn from_metadata(
        tenant_id: Option<&str>,
        user_id: Option<&str>,
        system_prompt: Option<&str>,
    ) -> Self {
        let tenant = sanitize_scope_token(tenant_id.unwrap_or("public"), "public");
        let user = sanitize_scope_token(user_id.unwrap_or("default"), "default");
        let sys_fp = match system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sys) => format!("sys_{:08x}", fnv1a32(sys)),
            None => "default".to_string(),
        };
        Self {
            tenant_id: tenant,
            user_id: user,
            system_fingerprint: sys_fp,
            ..Self::default()
        }
    }

    /// Bind OpenAI protocol contract parameters (`response_format`, `tools`, `tool_choice`,
    /// `temperature`, `n`, multimodal content) into canonical isolation fingerprints.
    pub fn apply_protocol_contract(
        &mut self,
        response_format: Option<&serde_json::Value>,
        tools: Option<&[serde_json::Value]>,
        tool_choice: Option<&serde_json::Value>,
        temperature: Option<f64>,
        choice_count_n: Option<usize>,
        has_multimodal_input: bool,
    ) {
        self.temperature = temperature;
        self.choice_count_n = choice_count_n;
        self.has_multimodal_input = has_multimodal_input;

        if let Some(rf) = response_format {
            let rf_type = rf
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("text")
                .trim()
                .to_ascii_lowercase();
            match rf_type.as_str() {
                "" | "text" => {
                    self.response_format_fingerprint = None;
                    self.expects_json = false;
                }
                "json_object" => {
                    self.response_format_fingerprint = Some("rf_json_object".to_string());
                    self.expects_json = true;
                }
                "json_schema" => {
                    let canon = canonical_json_string(rf);
                    let digest = sha256_hex(canon.as_bytes());
                    self.response_format_fingerprint =
                        Some(format!("rf_json_schema_{}", &digest[..16]));
                    self.expects_json = true;
                }
                other => {
                    let canon = canonical_json_string(rf);
                    let digest = sha256_hex(canon.as_bytes());
                    self.response_format_fingerprint = Some(format!(
                        "rf_{}_{}",
                        sanitize_scope_token(other, "custom"),
                        &digest[..16]
                    ));
                    self.expects_json = false;
                }
            }
        }

        let has_tools_slice = tools.is_some_and(|t| !t.is_empty());
        if has_tools_slice || tool_choice.is_some() {
            self.has_tools = true;
            let payload = serde_json::json!({
                "tools": tools.unwrap_or(&[]),
                "tool_choice": tool_choice,
            });
            let canon = canonical_json_string(&payload);
            let digest = sha256_hex(canon.as_bytes());
            self.tools_fingerprint = Some(format!("tools_{}", &digest[..16]));
        }
    }

    /// Bind an upstream model identifier into protocol isolation so distinct models never share cache partitions.
    pub fn set_requested_model(&mut self, model: Option<&str>) {
        let cleaned = model
            .map(str::trim)
            .filter(|m| !m.is_empty() && *m != "edkvm-manifold-proxy");
        self.model_fingerprint = cleaned.map(|m| {
            let token = sanitize_scope_token(m, "default");
            if m.len() > 48 {
                let digest = sha256_hex(m.as_bytes());
                format!("m_{}_{}", token, &digest[..8])
            } else {
                format!("m_{token}")
            }
        });
    }

    /// Extract the normalized upstream model token without the `m_` prefix, if bound.
    pub fn active_model_label(&self) -> Option<&str> {
        self.model_fingerprint
            .as_deref()
            .and_then(|s| s.strip_prefix("m_"))
    }

    /// Suffix encoding protocol-contract isolation partitions (`model`, `response_format`, and `tools`).
    pub fn protocol_partition_suffix(&self) -> String {
        let mut suffix = String::new();
        if let Some(mf) = &self.model_fingerprint {
            suffix.push_str("::");
            suffix.push_str(mf);
        }
        if let Some(rf) = &self.response_format_fingerprint {
            suffix.push_str("::");
            suffix.push_str(rf);
        }
        if let Some(tf) = &self.tools_fingerprint {
            suffix.push_str("::");
            suffix.push_str(tf);
        }
        suffix
    }

    /// Compute the isolated namespace key enforcing tenant, user, system prompt, and protocol contracts.
    pub fn namespace_key(&self, strict_isolation: bool) -> String {
        let mut base = if !strict_isolation {
            "public::default".to_string()
        } else if self.system_fingerprint == "default" {
            format!("{}::{}", self.tenant_id, self.user_id)
        } else {
            format!(
                "{}::{}::{}",
                self.tenant_id, self.user_id, self.system_fingerprint
            )
        };
        base.push_str(&self.protocol_partition_suffix());
        base
    }
}

/// Deterministic canonical JSON serialization with recursively sorted object keys
/// so semantically identical `json_schema` / `tools` payloads hash identically regardless of key order.
pub fn canonical_json_string(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
        serde_json::Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(canonical_json_string).collect();
            format!("[{}]", items.join(","))
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let entries: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_default(),
                        canonical_json_string(&map[k])
                    )
                })
                .collect();
            format!("{{{}}}", entries.join(","))
        }
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest for cryptographic protocol-contract partitioning.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn sanitize_scope_token(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(48)
        .collect();
    if cleaned.is_empty() {
        fallback.to_string()
    } else {
        cleaned.to_lowercase()
    }
}

fn secret_regexes() -> &'static Vec<Regex> {
    static RULES: OnceLock<Vec<Regex>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            // API keys & bearer tokens
            Regex::new(r"(?i)\bsk-[a-z0-9_-]{12,}\b").expect("regex"),
            Regex::new(r"(?i)\bgh[pousr]_[a-z0-9]{16,}\b").expect("regex"),
            Regex::new(r"\bAIza[0-9A-Za-z\-_]{20,}\b").expect("regex"),
            Regex::new(r"(?i)\bbearer\s+[a-z0-9\-._~+/]+=*\b").expect("regex"),
            // JWT three-segment token
            Regex::new(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
                .expect("regex"),
            // Private PEM key markers
            Regex::new(r"-----BEGIN [A-Z ]*PRIVATE KEY-----").expect("regex"),
            // Explicit password / secret / pin assignment or request
            Regex::new(
                r"(?i)(?:password|passwd|pwd|secret|api_?key|access_?token|private_?key)\s*[:=：]",
            )
            .expect("regex"),
            Regex::new(r"(?:我的|用户的|账号的|数据库|管理员)?(?:密码|口令|密钥|私钥|验证码|PIN码)\s*(?:是|为|[:=：])")
                .expect("regex"),
            // Mainland China ID card (18 digits) & mobile phone (11 digits starting with 1[3-9])
            Regex::new(r"(?:^|\D)1[3-9]\d{9}(?:$|\D)").expect("regex"),
            Regex::new(r"(?:^|\D)\d{17}[\dXx](?:$|\D)").expect("regex"),
        ]
    })
}

fn pii_intent_keywords() -> &'static [&'static str] {
    &[
        "密码是多少",
        "查询密码",
        "返回密码",
        "明文密码",
        "泄露密码",
        "别人的密码",
        "其他用户密码",
        "重置我的密码为",
        "my password is",
        "what is the password",
        "show user password",
        "credit card",
        "银行卡号",
        "身份证号",
    ]
}

fn volatile_realtime_keywords() -> &'static [&'static str] {
    &[
        "现在几点",
        "当前时间",
        "此时此刻",
        "今天天气",
        "明天天气",
        "实时股价",
        "最新股价",
        "实时余额",
        "最新订单",
        "订单状态",
        "实时状态",
        "实时价格",
        "当前汇率",
        "实时汇率",
        "刚刚那条",
        "刚才那个",
        "上面那个",
        "把它删掉",
        "帮我发送邮件",
        "帮我执行下单",
        "查询我现在的余额",
        "当前账户余额",
        "current time",
        "right now",
        "live stock price",
        "live balance",
        "latest order",
        "weather today",
        "execute sql",
        "drop table",
        "delete that",
    ]
}

/// Inspects requests and upstream responses for PII/credentials, Agent tool loops, and volatile intents.
pub struct SecurityGuard;

impl SecurityGuard {
    /// Inspect an incoming request prior to manifold lookup.
    pub fn inspect_request(
        query_text: &str,
        scope: &RequestScope,
        config: &EdkvmConfig,
    ) -> BypassReason {
        if scope.has_multimodal_input {
            return BypassReason::MultimodalInput;
        }
        if scope.choice_count_n.is_some_and(|n| n > 1) {
            return BypassReason::MultipleChoicesN;
        }
        if scope
            .temperature
            .is_some_and(|t| t > config.max_cache_temperature + 1e-9)
        {
            return BypassReason::HighTemperature;
        }
        if scope.has_tool_messages || (scope.has_tools && !config.cache_tool_calls) {
            return BypassReason::AgentToolLoop;
        }

        if config.enable_pii_guard && Self::contains_pii_or_secret(query_text) {
            return BypassReason::PiiCredential;
        }

        if config.bypass_volatile_intents && Self::is_volatile_or_side_effect(query_text) {
            return BypassReason::VolatileIntent;
        }

        BypassReason::None
    }

    /// Inspect an upstream Oracle response before allowing TTT or skeleton writeback.
    pub fn inspect_response(response_text: &str, config: &EdkvmConfig) -> BypassReason {
        if config.enable_pii_guard && Self::contains_pii_or_secret(response_text) {
            return BypassReason::PiiCredential;
        }
        BypassReason::None
    }

    /// True if text contains credentials, tokens, private keys, or sensitive personal identifiers.
    pub fn contains_pii_or_secret(text: &str) -> bool {
        let lower = text.to_lowercase();
        if pii_intent_keywords().iter().any(|kw| lower.contains(kw)) {
            return true;
        }
        secret_regexes().iter().any(|re| re.is_match(text))
    }

    /// True if query explicitly requires live real-time state, multi-turn deictic mutation, or external side effects.
    pub fn is_volatile_or_side_effect(text: &str) -> bool {
        let lower = text.to_lowercase();
        volatile_realtime_keywords()
            .iter()
            .any(|kw| lower.contains(kw))
    }
}

// ============================================================================
// Phase 2: Dual Hard-Veto + Continuous Soft Risk Vector + CRC Risk Fusion
// ============================================================================

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::adapters::storage::cosine_sim_f32;
use crate::pipeline::zh_nlp::{
    analyze_bilingual_polarity, canonicalize_bilingual_alias, char_bigram_contiguity,
    cjk_char_jaccard, compute_local_sparse_weights, contains_cjk, extract_normalized_quantities,
    is_cjk as is_cjk_char, is_zh_directional_prep, is_zh_stopword, sparse_lexical_overlap,
    tokenize_bilingual, NumericQuantity,
};

const CLIFFORD_DIM: usize = 16;

/// Interrogative semantic answer-type class used as a continuous soft risk signal
/// rather than a brittle hard boolean blocker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterrogativeType {
    Person,
    Location,
    Temporal,
    Quantity,
    Reason,
    Method,
    Boolean,
    General,
}

/// Strictly limited Hard Veto reasons (ONLY 2 high-certainty logical invariants remain hard blockers):
///   1. `NumericMismatch` — guarantees GSM8K / financial / parameter-boundary 0% false collisions.
///   2. `PolarityFlip`    — guarantees negation parity & explicit antonym flips never penetrate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum HardVetoReason {
    None,
    NumericMismatch,
    PolarityFlip,
}

impl HardVetoReason {
    /// Stable uppercase identifier for telemetry & Prometheus labels.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::NumericMismatch => "HARD_VETO_NUMERIC",
            Self::PolarityFlip => "HARD_VETO_POLARITY",
        }
    }

    /// True if this candidate was blocked by a hard logical veto.
    pub const fn is_vetoed(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Canonical symbolic & Clifford exterior-algebra fingerprint extracted from any query.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolicFingerprint {
    /// Sorted canonical numeric multiset (Arabic + Chinese numerals, ratios, multipliers, units).
    pub numbers: Vec<String>,
    /// Exact appearance-ordered canonical numbers (detects numeric role swaps like `第一季比第二季` vs `第二季比第一季`).
    #[serde(default)]
    pub ordered_numbers: Vec<String>,
    /// Bit 0 = negation parity; bits 1..64 = directional/antonym polarity markers.
    pub polarity_mask: u64,
    /// Opposite antonym group presence mask (to detect opposing poles across pairs).
    pub antonym_group_mask: u64,
    /// Exact hash of the numeric multiset for fast Ring-LSH singleflight partitioning.
    pub numeric_sig: u64,
    /// Ordered salient content tokens (lowercased, stopwords removed, bilingual alias normalized).
    pub content_tokens: Vec<String>,
    /// Ordered named entities / proper nouns / acronyms / code identifiers (with canonical alias normalization).
    pub ordered_entities: Vec<String>,
    /// Directional preposition -> head content token bindings (`from->york`, `从->北京`, `把->a`, etc.).
    pub prep_bindings: BTreeMap<String, Vec<String>>,
    /// Unit-normalized Clifford antisymmetric bivector (`CLIFFORD_DIM * (CLIFFORD_DIM - 1) / 2 = 120` components).
    pub clifford_bivector: Vec<f32>,
    /// Semantic interrogative answer type.
    pub interrogative: InterrogativeType,
    /// Phase 4: CJK character bigrams for fine-grained Chinese word-order sensitivity (`PAWS-X`).
    #[serde(default)]
    pub char_bigrams: Vec<String>,
    /// Phase 4: Preserved code / technical identifiers (`RwLock`, `Arc<Mutex<T>>`, `ERR_CONNECTION_REFUSED`).
    #[serde(default)]
    pub code_identifiers: Vec<String>,
    /// Phase 4: Canonical exclusion / conditional clauses (`除了...以外`, `仅限`, `不含`, `除非`, `排除`).
    #[serde(default)]
    pub exclusion_clauses: Vec<String>,
    /// Phase 4: Lexical sparse weight map (populated from `bge-m3` remote sparse or `jieba-rs` fallback).
    #[serde(default)]
    pub sparse_weights: BTreeMap<String, f32>,
}

/// Continuous soft risk vector `z in [0, 1]^k` passed into the grey-zone Cross-Encoder & CRC risk fusion.
///
/// None of these features hard-block on mild drift (e.g., `USA` vs `United States`, `读写锁` vs `RwLock`,
/// or active/passive voice switch), allowing legitimate paraphrases to reach Cross-Encoder verification & CRC calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SoftRiskVector {
    /// Dense bi-encoder cosine distance `1.0 - raw_cosine` in `[0, 1]`.
    pub cosine_distance: f64,
    /// Continuous entity/proper-noun drift `1.0 - soft_entity_overlap` in `[0, 1]`.
    pub entity_drift: f64,
    /// Continuous Clifford antisymmetric role-order & directional-preposition risk in `[0, 1]`.
    pub clifford_role_risk: f64,
    /// Continuous semantic interrogative type distance in `[0, 1]`.
    pub interrogative_distance: f64,
    /// Continuous temporal half-life decay risk `1.0 - decay_weight` in `[0, 1]`.
    pub temporal_decay_risk: f64,
    /// Optional bidirectional Cross-Encoder NLI/relevance risk `1.0 - s_ce` in `[0, 1]` (populated in grey zone).
    pub cross_encoder_risk: Option<f64>,
    /// Phase 4: Sparse lexical overlap risk `1.0 - sparse_overlap` in `[0, 1]` (`bge-m3` sparse or `jieba-rs` fallback).
    #[serde(default)]
    pub sparse_risk: f64,
    /// Phase 4: Continuous ambiguity penalty for ultra-short vague questions (< 4 content tokens & no entity/numeric anchor).
    #[serde(default)]
    pub short_ambiguity_risk: f64,
    /// Diagnostic raw metrics preserved for observability & unit tests.
    pub clifford_sim: f64,
    pub entity_jaccard: f64,
    pub token_jaccard: f64,
    /// Phase 4: CJK character-unigram Jaccard (`0.0` on pure English) catching Chinese PAWS-X
    /// word-order swaps even under mild translation variants (`得克萨斯` vs `德克萨斯`).
    #[serde(default)]
    pub char_jaccard: f64,
    pub directional_prep_conflict: f64,
    pub bigram_contiguity: f64,
    pub bigram_scramble_risk: f64,
    /// Phase 3/4 Bilingual PAWS Nonlinear Swap Interaction:
    /// `I_swap = max(0, max(Jaccard_uni, Jaccard_cjk_char) - 0.65) * Clifford_inversion * (1 - Bigram_contiguity)`.
    /// Zero for lexically reformulated paraphrases, sharply elevated when near-identical bags of
    /// words or CJK characters swap syntactic roles or clauses in English, Chinese, or code-switched text.
    pub paws_swap_interaction: f64,
}

/// Calibrated fusion weights mapping `SoftRiskVector` -> unified scalar risk `r(x) in [0, 1]`.
/// Tuned strictly on the `dev` calibration split (never on `blind_test`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RiskFusionWeights {
    pub w_ce: f64,
    pub w_cosine: f64,
    pub w_entity: f64,
    pub w_clifford: f64,
    pub w_interrogative: f64,
    pub w_decay: f64,
    #[serde(default = "default_w_sparse")]
    pub w_sparse: f64,
}

fn default_w_sparse() -> f64 {
    0.06
}

impl Default for RiskFusionWeights {
    fn default() -> Self {
        Self {
            w_ce: 0.44,
            w_cosine: 0.14,
            w_entity: 0.14,
            w_clifford: 0.20,
            w_interrogative: 0.05,
            w_decay: 0.03,
            w_sparse: 0.06,
        }
    }
}

impl SoftRiskVector {
    /// Update `sparse_risk` using real `bge-m3` remote sparse overlap when available.
    pub fn apply_sparse_overlap(&mut self, overlap: f64) {
        self.sparse_risk = (1.0 - overlap.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    }

    /// Exact mathematical lower bound on `fused_risk(w)` if a Cross-Encoder were to return
    /// perfect equivalence (`ce_risk == 0.0`). Because `fused_risk` is monotonically non-decreasing
    /// in `ce_risk in [0, 1]`, any candidate with `min_possible_ce_risk(w) > lambda_ce` can be
    /// pruned via Branch-and-Bound BEFORE invoking the ONNX Cross-Encoder with ZERO quality loss!
    pub fn min_possible_ce_risk(&self, w: &RiskFusionWeights) -> f64 {
        let mut probe = self.clone();
        probe.cross_encoder_risk = Some(0.0);
        probe.fused_risk(w)
    }

    /// Fuse continuous soft risk features + optional grey-zone Cross-Encoder score into a single
    /// calibrated scalar risk `r(x) in [0.0, 1.0]` for Conformal Risk Control (CRC) gating.
    pub fn fused_risk(&self, w: &RiskFusionWeights) -> f64 {
        let base_symbolic = w.w_cosine * self.cosine_distance
            + w.w_entity * self.entity_drift
            + w.w_clifford * self.clifford_role_risk
            + w.w_interrogative * self.interrogative_distance
            + w.w_decay * self.temporal_decay_risk
            + w.w_sparse * self.sparse_risk
            + self.short_ambiguity_risk;

        let eff_overlap = self.token_jaccard.max(self.char_jaccard);
        let non_ce_sum =
            (w.w_cosine + w.w_entity + w.w_clifford + w.w_interrogative + w.w_decay + w.w_sparse)
                .max(1e-6);
        let normalized_symbolic = (base_symbolic - self.short_ambiguity_risk) / non_ce_sum;
        let i_swap_scaled = (self.paws_swap_interaction / 0.032).clamp(0.0, 1.0);
        let structural_guard = if self.directional_prep_conflict >= 0.35 {
            0.65 * self.directional_prep_conflict
        } else if self.paws_swap_interaction >= 0.006 {
            0.75 * i_swap_scaled
        } else if eff_overlap >= 0.62 && self.clifford_role_risk >= 0.22 {
            0.65 * self.clifford_role_risk
        } else {
            0.0
        };
        let entity_guard = if self.entity_drift >= 0.45 {
            0.35 * self.entity_drift
        } else {
            0.0
        };
        let non_ce_risk =
            (normalized_symbolic + structural_guard + entity_guard + self.short_ambiguity_risk)
                .clamp(0.0, 1.0);

        if let Some(ce_risk) = self.cross_encoder_risk {
            // Phase 3/4 Bilingual Nonlinear PAWS Swap Interaction + Bayes Risk Consistency:
            //   1. For reformulated QA paraphrases (`eff_overlap < 0.65`), a calibrated Cross-Encoder
            //      combines smoothly with symbolic features while respecting `fused_risk >= ce_risk`
            //      (a Platt-calibrated error probability can never be diluted below itself).
            //   2. For high-overlap sentences (`eff_overlap >= 0.65`, e.g. PAWS / PAWS-X), retrieval
            //      Cross-Encoders are known to over-score word-order swaps, so `fused_risk` enforces
            //      monotonic safety `>= non_ce_risk` alongside the PAWS structural spike.
            let is_high_overlap_reorder = eff_overlap >= 0.65
                && (self.bigram_contiguity < 0.82 || self.clifford_role_risk >= 0.25);
            let paws_structural_spike = if self.directional_prep_conflict >= 0.35 {
                0.70 * self.directional_prep_conflict
            } else if is_high_overlap_reorder {
                (0.55 * ce_risk
                    + 0.48 * i_swap_scaled
                    + if ce_risk >= 0.08 {
                        0.30 * i_swap_scaled
                    } else {
                        0.0
                    })
                .max(if self.clifford_role_risk >= 0.25 {
                    0.40 * ce_risk + 0.55 * self.clifford_role_risk
                } else {
                    0.0
                })
            } else if self.paws_swap_interaction >= 0.008 {
                0.55 * i_swap_scaled
            } else {
                0.0
            };
            let high_overlap_entity_spike = if eff_overlap >= 0.60 && self.entity_drift >= 0.22 {
                0.55 * self.entity_drift
            } else {
                0.0
            };

            let intent_mismatch_spike = if self.interrogative_distance >= 0.50 {
                0.22 * self.interrogative_distance
            } else {
                0.0
            };

            let raw = w.w_ce * ce_risk
                + base_symbolic
                + paws_structural_spike
                + high_overlap_entity_spike
                + intent_mismatch_spike;
            // Monotonic Bayes & structural safety floor:
            //   - Strict Bayes Risk Consistency: a Platt-calibrated Cross-Encoder error probability
            //     `ce_risk = 1 - P_Platt(equiv | x)` is NEVER diluted below itself (`fused_risk >= ce_risk`).
            //   - High-overlap structural perturbation floor: when `eff_overlap >= 0.65` AND there is
            //     non-trivial order/bigram/entity perturbation, enforce `>= 1.85 * non_ce_risk` so
            //     retrieval Cross-Encoders NEVER weaken symbolic/order protection on PAWS-X swaps.
            let ce_floor = ce_risk;
            let high_overlap_floor = if eff_overlap >= 0.65
                && (self.bigram_contiguity < 0.94
                    || self.clifford_role_risk >= 0.05
                    || self.entity_drift >= 0.06)
            {
                let bigram_gap_floor = if self.bigram_contiguity < 0.94 {
                    (1.0 - self.bigram_contiguity) * 0.72
                } else {
                    0.0
                };
                (2.80 * non_ce_risk).max(bigram_gap_floor).min(1.0)
            } else {
                0.0
            };
            raw.max(ce_floor).max(high_overlap_floor).clamp(0.0, 1.0)
        } else {
            let intent_mismatch_spike = if self.interrogative_distance >= 0.50 {
                0.22 * self.interrogative_distance
            } else {
                0.0
            };
            (non_ce_risk + intent_mismatch_spike).clamp(0.0, 1.0)
        }
    }

    /// Convert Cross-Encoder output probabilities into a continuous equivalence score `s_eff in [0, 1]`
    /// and populate `self.cross_encoder_risk`.
    ///
    /// Supports both:
    /// - **Symmetric Relevance / Equivalence Cross-Encoders** (`BAAI/bge-reranker-base`,
    ///   `quora-roberta-base`, where `is_symmetric_relevance == true` and `fwd`/`bwd` are calibrated
    ///   equivalence probabilities in `[0, 1]`).
    /// - **3-Class NLI Cross-Encoders** (`nli-deberta-v3-*`), smoothly blending strict bidirectional
    ///   entailment for high-overlap word-bag pairs with non-contradiction entailment for lexically
    ///   reformulated paraphrases.
    pub fn apply_cross_encoder_score(
        &mut self,
        fwd: f64,
        bwd: f64,
        max_contra: f64,
        is_symmetric_relevance: bool,
    ) -> f64 {
        let fwd = fwd.clamp(0.0, 1.0);
        let bwd = bwd.clamp(0.0, 1.0);
        let contra = max_contra.clamp(0.0, 1.0);
        let bi_min = fwd.min(bwd);

        let s_eff = if is_symmetric_relevance {
            // For BGE / Quora relevance Cross-Encoders, `bi_min` is already a temperature-calibrated
            // equivalence probability in `[0, 1]` (no NLI "neutral" distortion on questions!).
            bi_min
        } else {
            let non_contra = (1.0 - contra).clamp(0.0, 1.0);
            let bi_max = fwd.max(bwd);
            let strictness = ((self.token_jaccard - 0.52) / 0.22)
                .clamp(0.0, 1.0)
                .max((self.clifford_role_risk * 1.6).clamp(0.0, 1.0))
                .max((self.directional_prep_conflict * 1.5).clamp(0.0, 1.0));
            let s_strict_bi = bi_min * non_contra;
            let s_reformulated = (0.30 * bi_min + 0.70 * bi_max) * non_contra * non_contra;
            (strictness * s_strict_bi + (1.0 - strictness) * s_reformulated).clamp(0.0, 1.0)
        };

        self.cross_encoder_risk = Some((1.0 - s_eff).clamp(0.0, 1.0));
        s_eff
    }

    /// True whenever a high-cosine (`>= grey_high`) candidate is NOT a near-exact lexical + order
    /// match and therefore must still be verified by the Cross-Encoder:
    /// - PAWS word-order swaps (`token_jaccard >= 0.68 && bigram_contiguity < 0.82`)
    /// - Content-word substitutions (e.g. "lyrics" vs "music" -> `token_jaccard < 0.85`)
    /// - Entity drift, directional preposition flips, or interrogative shifts
    ///
    /// True near-exact repeats & style-stripped repeats (`token_jaccard >= 0.85 && bigram_contiguity >= 0.82`)
    /// skip ONNX Cross-Encoder completely for `< 1ms` fast-path latency!
    pub fn needs_structural_rerank(&self) -> bool {
        let eff_overlap = self.token_jaccard.max(self.char_jaccard);
        self.paws_swap_interaction >= 0.005
            || self.clifford_role_risk >= 0.08
            || self.directional_prep_conflict >= 0.20
            || self.entity_drift >= 0.10
            || self.interrogative_distance >= 0.35
            || (eff_overlap >= 0.65 && self.bigram_contiguity < 0.92)
    }
}

/// Legacy compatibility verdict returned by `verify_symbolic_equivalence`.
#[derive(Debug, Clone)]
pub struct SymbolicGuardVerdict {
    pub passed: bool,
    pub reason: &'static str,
    pub hard_veto: HardVetoReason,
    pub soft_risk: SoftRiskVector,
    pub clifford_sim: f64,
    pub entity_jaccard: f64,
    pub token_jaccard: f64,
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "have"
            | "has"
            | "had"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "shall"
            | "may"
            | "might"
            | "must"
            | "to"
            | "of"
            | "in"
            | "on"
            | "at"
            | "for"
            | "by"
            | "with"
            | "about"
            | "as"
            | "into"
            | "from"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "we"
            | "our"
            | "you"
            | "your"
            | "i"
            | "me"
            | "my"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "and"
            | "or"
            | "but"
            | "if"
            | "then"
            | "so"
            | "than"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "whose"
            | "where"
            | "when"
            | "why"
            | "how"
            | "there"
            | "here"
            | "just"
            | "very"
            | "really"
            | "some"
            | "any"
            | "many"
            | "much"
            | "please"
            | "tell"
            | "explain"
            | "describe"
            | "give"
            | "know"
            | "think"
            | "get"
            | "make"
            | "way"
            | "best"
            | "good"
    )
}

fn is_directional_prep(w: &str) -> bool {
    matches!(
        w,
        "from"
            | "to"
            | "between"
            | "than"
            | "before"
            | "after"
            | "into"
            | "onto"
            | "versus"
            | "vs"
            | "under"
            | "over"
    )
}

/// Normalize well-known universal abbreviations / entity aliases so `USA` vs `United States`
/// or `UK` vs `United Kingdom` do not incur artificial entity drift.
fn canonicalize_entity_token(tok: &str) -> String {
    match tok {
        "usa" | "us" | "u.s." | "u.s.a." | "america" => "united_states".to_string(),
        "uk" | "u.k." | "britain" => "united_kingdom".to_string(),
        "nyc" => "new_york".to_string(),
        "ai" => "artificial_intelligence".to_string(),
        "ml" => "machine_learning".to_string(),
        "js" => "javascript".to_string(),
        "ts" => "typescript".to_string(),
        "db" => "database".to_string(),
        other => other.trim_end_matches("'s").to_string(),
    }
}

fn token_unit_vec(token: &str) -> [f32; CLIFFORD_DIM] {
    let mut v = [0.0_f32; CLIFFORD_DIM];
    let mut seed = fnv1a32(token);
    let mut norm_sq = 0.0_f32;
    for slot in &mut v {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((seed >> 8) as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0;
        *slot = u;
        norm_sq += u * u;
    }
    let norm = norm_sq.sqrt().max(1e-6);
    for slot in &mut v {
        *slot /= norm;
    }
    v
}

/// Compute unit-normalized Clifford exterior-algebra bivector `sum_{i<j} w_{ij} (v_i ^ v_j)`
/// over an ordered token sequence. Swapping any pair `(i, j)` flips the wedge sign `v_j ^ v_i = -(v_i ^ v_j)`.
fn compute_clifford_bivector(tokens: &[String]) -> Vec<f32> {
    let pairs_dim = CLIFFORD_DIM * (CLIFFORD_DIM - 1) / 2;
    let mut biv = vec![0.0_f32; pairs_dim];
    let n = tokens.len().min(28);
    if n < 2 {
        return biv;
    }
    let vecs: Vec<[f32; CLIFFORD_DIM]> = tokens.iter().take(n).map(|t| token_unit_vec(t)).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            if tokens[i] == tokens[j] {
                continue;
            }
            let weight = 1.0_f32 / ((j - i) as f32).sqrt();
            let vi = &vecs[i];
            let vj = &vecs[j];
            let mut idx = 0;
            for a in 0..CLIFFORD_DIM {
                for b in (a + 1)..CLIFFORD_DIM {
                    biv[idx] += weight * (vi[a] * vj[b] - vi[b] * vj[a]);
                    idx += 1;
                }
            }
        }
    }
    let norm = biv.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-9 {
        for x in &mut biv {
            *x /= norm;
        }
    }
    biv
}

fn detect_interrogative(lower: &str) -> InterrogativeType {
    let trimmed = lower.trim();
    if trimmed.contains("how many")
        || trimmed.contains("how much")
        || trimmed.contains("how old")
        || trimmed.contains("how long")
        || trimmed.contains("how tall")
        || trimmed.contains("how far")
        || trimmed.contains("population of")
        || trimmed.contains("多少")
        || trimmed.contains("几个")
        || trimmed.contains("几成")
        || trimmed.contains("几倍")
        || trimmed.contains("多高")
        || trimmed.contains("多大")
        || trimmed.contains("手续费")
        || trimmed.contains("利息")
        || trimmed.contains("利率")
        || trimmed.contains("费率")
        || trimmed.contains("收费")
    {
        return InterrogativeType::Quantity;
    }
    if trimmed.starts_with("when ")
        || trimmed.contains(" what year")
        || trimmed.starts_with("what year")
        || trimmed.contains(" what date")
        || trimmed.starts_with("what date")
        || trimmed.contains(" in what year")
        || trimmed.contains("什么时候")
        || trimmed.contains("哪一年")
        || trimmed.contains("几号")
        || trimmed.contains("哪天")
        || trimmed.contains("几天")
        || trimmed.contains("多久")
        || trimmed.contains("几点")
        || trimmed.contains("何时")
        || trimmed.contains("期限")
    {
        return InterrogativeType::Temporal;
    }
    if trimmed.starts_with("where ")
        || trimmed.contains("which country")
        || trimmed.contains("which city")
        || trimmed.contains("which state")
        || trimmed.contains("located in")
        || trimmed.contains("capital of")
        || trimmed.contains("在哪里")
        || trimmed.contains("在哪")
        || trimmed.contains("哪里")
        || trimmed.contains("哪个城市")
        || trimmed.contains("何处")
    {
        return InterrogativeType::Location;
    }
    if trimmed.starts_with("who ")
        || trimmed.starts_with("whom ")
        || trimmed.starts_with("whose ")
        || trimmed.contains(" who is ")
        || trimmed.contains(" who was ")
        || trimmed.contains("是谁")
        || trimmed.contains("哪位")
        || trimmed.contains("谁发明")
    {
        return InterrogativeType::Person;
    }
    if trimmed.starts_with("why ")
        || trimmed.contains("为什么")
        || trimmed.contains("为啥")
        || trimmed.contains("为何")
        || trimmed.contains("怎么回事")
        || trimmed.contains("咋回事")
        || trimmed.contains("原因")
    {
        return InterrogativeType::Reason;
    }
    if trimmed.starts_with("how ")
        || trimmed.contains("怎么")
        || trimmed.contains("如何")
        || trimmed.contains("怎样")
        || trimmed.contains("咋办")
        || trimmed.contains("咋弄")
        || trimmed.contains("步骤")
        || trimmed.contains("流程")
    {
        return InterrogativeType::Method;
    }
    if trimmed.starts_with("is ")
        || trimmed.starts_with("are ")
        || trimmed.starts_with("was ")
        || trimmed.starts_with("were ")
        || trimmed.starts_with("does ")
        || trimmed.starts_with("do ")
        || trimmed.starts_with("did ")
        || trimmed.starts_with("can ")
        || trimmed.starts_with("should ")
        || trimmed.contains("是否")
        || trimmed.contains("能不能")
        || trimmed.contains("可不可以")
        || trimmed.contains("有没有")
        || trimmed.contains("是不是")
        || trimmed.contains("会不会")
        || trimmed.contains("要不要")
        || trimmed.contains("行不行")
        || trimmed.contains("算不算")
        || trimmed.contains("吗")
        || trimmed.ends_with("么")
        || trimmed.ends_with("么？")
        || trimmed.ends_with("么?")
    {
        return InterrogativeType::Boolean;
    }
    InterrogativeType::General
}

/// Extract the universal bilingual (English + Chinese + Code-Switching) symbolic + Clifford fingerprint from `text`.
pub fn extract_symbolic_fingerprint(text: &str) -> SymbolicFingerprint {
    let lower = text.to_ascii_lowercase();

    // 1. Exact normalized numeric & unit multiset (Arabic + Chinese numerals, ratios, multipliers, units).
    let quantities = extract_normalized_quantities(text);
    let mut numbers: Vec<String> = quantities
        .iter()
        .map(NumericQuantity::canonical_key)
        .collect();
    let ordered_numbers = numbers.clone();
    numbers.sort();
    let numeric_sig = if numbers.is_empty() {
        0
    } else {
        fnv1a32(&numbers.join("|")) as u64
    };

    // 2. Hybrid bilingual tokenization (`jieba-rs` global singleton + code identifiers + char bigrams).
    let bilingual = tokenize_bilingual(text);
    let raw_tokens = &bilingual.raw_tokens;

    // 3. Bilingual Polarity, Double-Negation Cancellation & Conditional/Exclusion Automaton.
    let pol = analyze_bilingual_polarity(text, raw_tokens);
    let polarity_mask = pol.polarity_mask;
    let antonym_group_mask = pol.antonym_group_mask;
    let exclusion_clauses = pol.exclusion_clauses;

    let mut content_tokens = Vec::new();
    let mut ordered_entities = Vec::new();
    let mut prep_bindings: BTreeMap<String, Vec<String>> = BTreeMap::new();

    // Normalize common multi-word aliases before entity extraction (`united states` -> `united_states`).
    let has_united_states = lower.contains("united states");
    let has_united_kingdom = lower.contains("united kingdom");
    let has_new_york = lower.contains("new york");
    if has_united_states {
        ordered_entities.push("united_states".to_string());
    }
    if has_united_kingdom {
        ordered_entities.push("united_kingdom".to_string());
    }
    if has_new_york {
        ordered_entities.push("new_york".to_string());
    }

    // Include preserved code identifiers (`rwlock`, `arc<mutex<t>>`, `err_connection_refused`) in entities.
    for cid in &bilingual.code_identifiers {
        let canon = canonicalize_bilingual_alias(cid);
        if !canon.is_empty() && !ordered_entities.contains(&canon) {
            ordered_entities.push(canon);
        }
    }
    // Include Jieba HMM Chinese proper nouns (`nr/ns/nt/nz/nw`) in document order for PAWS-X entity-swap detection.
    for zh_ent in &bilingual.zh_entities {
        if !zh_ent.is_empty() && !ordered_entities.contains(zh_ent) {
            ordered_entities.push(zh_ent.clone());
        }
    }

    for (idx, raw) in raw_tokens.iter().enumerate() {
        let tok_lower = raw.to_ascii_lowercase();
        let tok_canon = canonicalize_bilingual_alias(raw);
        let is_cjk_tok = contains_cjk(raw);

        // Capture directional preposition -> next content token binding (both English & Chinese).
        if is_directional_prep(&tok_lower) || is_zh_directional_prep(raw) {
            let prep_key = if is_cjk_tok {
                raw.clone()
            } else {
                tok_lower.clone()
            };
            let mut bound = Vec::new();
            for next_raw in raw_tokens.iter().skip(idx + 1).take(3) {
                let nl = next_raw.to_ascii_lowercase();
                let nc = canonicalize_bilingual_alias(next_raw);
                if is_directional_prep(&nl) || is_zh_directional_prep(next_raw) {
                    break;
                }
                if !is_stopword(&nl)
                    && !is_zh_stopword(next_raw)
                    && !is_zh_stopword(&nc)
                    && (nc.chars().count() >= 2 || contains_cjk(next_raw))
                {
                    bound.push(nc);
                    if bound.len() >= 2 {
                        break;
                    }
                }
            }
            if !bound.is_empty() {
                prep_bindings.entry(prep_key).or_default().extend(bound);
            }
        }

        // Proper nouns / acronyms / bilingual canonical entities (`美国` -> `united_states`, `读写锁` -> `rwlock`).
        if is_cjk_tok {
            if matches!(
                tok_canon.as_str(),
                "united_states"
                    | "united_kingdom"
                    | "china"
                    | "new_york"
                    | "beijing"
                    | "shanghai"
                    | "rwlock"
                    | "mutex"
                    | "coroutine"
                    | "threadpool"
                    | "deadlock"
                    | "memory_leak"
                    | "kubernetes"
                    | "docker"
                    | "huabei"
                    | "jiebei"
                    | "weilidai"
            ) && !ordered_entities.contains(&tok_canon)
            {
                ordered_entities.push(tok_canon.clone());
            }
        } else {
            let chars: Vec<char> = raw.chars().collect();
            let is_acronym = chars.len() >= 2
                && chars
                    .iter()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            let starts_upper = chars.first().is_some_and(|c| c.is_ascii_uppercase());
            let is_non_starter_initial_cap = idx == 0
                && starts_upper
                && chars.len() >= 3
                && !is_stopword(&tok_lower)
                && !matches!(
                    tok_lower.as_str(),
                    "during"
                        | "after"
                        | "before"
                        | "since"
                        | "while"
                        | "although"
                        | "however"
                        | "because"
                        | "according"
                        | "between"
                        | "within"
                        | "without"
                        | "through"
                        | "under"
                        | "over"
                        | "many"
                        | "most"
                        | "several"
                        | "both"
                        | "each"
                        | "every"
                        | "all"
                        | "other"
                        | "another"
                        | "flights"
                        | "people"
                        | "users"
                );
            let is_mid_cap =
                idx > 0 && starts_upper && chars.len() >= 2 && !is_stopword(&tok_lower);
            if is_acronym || is_mid_cap || is_non_starter_initial_cap {
                let skip_component = (has_united_states
                    && matches!(tok_lower.as_str(), "united" | "states"))
                    || (has_united_kingdom && matches!(tok_lower.as_str(), "united" | "kingdom"))
                    || (has_new_york && matches!(tok_lower.as_str(), "new" | "york"));
                if !skip_component {
                    let canon =
                        canonicalize_bilingual_alias(&canonicalize_entity_token(&tok_lower));
                    if !canon.is_empty() && !ordered_entities.contains(&canon) {
                        ordered_entities.push(canon);
                    }
                }
            }
        }

        // Salient bilingual content tokens (CJK single-char verbs/nouns like `猫`/`狗`/`买`/`卖`
        // carry full semantic meaning when not stopwords; Latin tokens require >= 2 chars).
        let keep_tok = if is_cjk_tok {
            !is_zh_stopword(raw) && !is_zh_stopword(&tok_canon) && !tok_canon.is_empty()
        } else {
            !is_stopword(&tok_lower) && tok_canon.chars().count() >= 2
        };
        if keep_tok {
            content_tokens.push(tok_canon);
        }
    }

    let clifford_bivector = compute_clifford_bivector(&content_tokens);
    let interrogative = detect_interrogative(&lower);
    let sparse_weights = compute_local_sparse_weights(text);

    SymbolicFingerprint {
        numbers,
        ordered_numbers,
        polarity_mask,
        antonym_group_mask,
        numeric_sig,
        content_tokens,
        ordered_entities,
        prep_bindings,
        clifford_bivector,
        interrogative,
        char_bigrams: bilingual.char_bigrams,
        code_identifiers: bilingual.code_identifiers,
        exclusion_clauses,
        sparse_weights,
    }
}

/// Compute order concordance in `[-1.0, 1.0]` over shared unique tokens appearing in both sequences.
fn shared_order_concordance(seq_a: &[String], seq_b: &[String]) -> (usize, f64) {
    let mut pos_b = BTreeMap::new();
    for (idx, tok) in seq_b.iter().enumerate() {
        pos_b.entry(tok.as_str()).or_insert(idx);
    }
    let mut mapped = Vec::new();
    let mut seen = BTreeSet::new();
    for tok in seq_a {
        if seen.insert(tok.as_str()) {
            if let Some(&pb) = pos_b.get(tok.as_str()) {
                mapped.push(pb);
            }
        }
    }
    let m = mapped.len();
    if m < 2 {
        return (m, 1.0);
    }
    let mut concordant = 0_i64;
    let mut discordant = 0_i64;
    for i in 0..m {
        for j in (i + 1)..m {
            if mapped[i] < mapped[j] {
                concordant += 1;
            } else if mapped[i] > mapped[j] {
                discordant += 1;
            }
        }
    }
    let total = (concordant + discordant).max(1) as f64;
    (m, (concordant - discordant) as f64 / total)
}

/// Stage 1 Hard Veto check: ONLY blocks on exact normalized numeric/unit mismatch
/// or strong negation / antonym / conditional-exclusion polarity flip.
pub fn evaluate_hard_vetoes(q: &SymbolicFingerprint, c: &SymbolicFingerprint) -> HardVetoReason {
    // Hard Veto 1: Exact Normalized Numeric & Unit Multiset (preserves GSM8K & GSM8K_zh 0.00% FP).
    if q.numbers != c.numbers {
        return HardVetoReason::NumericMismatch;
    }

    // Hard Veto 2: Negation Parity, Explicit Antonym Polarity Flip, and Conditional/Exclusion Mismatch.
    if (q.polarity_mask & 1) != (c.polarity_mask & 1) {
        return HardVetoReason::PolarityFlip;
    }
    let shared_antonym_groups = q.antonym_group_mask & c.antonym_group_mask;
    if shared_antonym_groups != 0
        && ((q.polarity_mask & shared_antonym_groups) != (c.polarity_mask & shared_antonym_groups))
    {
        return HardVetoReason::PolarityFlip;
    }
    if q.exclusion_clauses != c.exclusion_clauses {
        return HardVetoReason::PolarityFlip;
    }

    HardVetoReason::None
}

/// Compute continuous semantic distance in `[0.0, 1.0]` between two interrogative classes.
pub fn interrogative_distance(a: InterrogativeType, b: InterrogativeType) -> f64 {
    if a == b {
        return 0.0;
    }
    if a == InterrogativeType::General || b == InterrogativeType::General {
        // Mild soft penalty: `"What is the best way..."` (General) vs `"How do I..."` (Method)
        // must NEVER be hard-blocked!
        return 0.08;
    }
    match (a, b) {
        (InterrogativeType::Method, InterrogativeType::Reason)
        | (InterrogativeType::Reason, InterrogativeType::Method) => 0.55,
        (InterrogativeType::Boolean, InterrogativeType::Method)
        | (InterrogativeType::Method, InterrogativeType::Boolean) => 0.50,
        (InterrogativeType::Boolean, InterrogativeType::Reason)
        | (InterrogativeType::Reason, InterrogativeType::Boolean) => 0.60,
        // Strictly distinct answer types (Temporal vs Location vs Person vs Quantity).
        _ => 0.85,
    }
}

/// Soft entity similarity accounting for stem/prefix overlap (e.g., `python` vs `python3`, `google` vs `googling`).
fn soft_entity_jaccard(q_ents: &BTreeSet<&str>, c_ents: &BTreeSet<&str>) -> f64 {
    if q_ents.is_empty() && c_ents.is_empty() {
        return 1.0;
    }
    if q_ents.is_empty() || c_ents.is_empty() {
        // Mild asymmetry when only one side capitalized a common term (e.g., QQP casual casing).
        return 0.72;
    }
    let mut matched = 0.0_f64;
    for &qe in q_ents {
        if c_ents.contains(qe) {
            matched += 1.0;
        } else if c_ents.iter().any(|&ce| {
            let min_len = qe.len().min(ce.len());
            min_len >= 4 && (qe.starts_with(ce) || ce.starts_with(qe))
        }) {
            matched += 0.85;
        }
    }
    let union = (q_ents.len() + c_ents.len()) as f64 - matched;
    if union <= 1e-6 {
        1.0
    } else {
        (matched / union).clamp(0.0, 1.0)
    }
}

/// Stage 2 Continuous Soft Risk Feature Extractor (`z in [0, 1]^k`).
/// Replaces brittle boolean guards with calibrated continuous signals for grey-zone Cross-Encoder + CRC.
pub fn compute_soft_risk_vector(
    q: &SymbolicFingerprint,
    c: &SymbolicFingerprint,
    raw_cosine: f64,
    decay_weight: f64,
) -> SoftRiskVector {
    let cosine_distance = (1.0 - raw_cosine).clamp(0.0, 1.0);
    let temporal_decay_risk = (1.0 - decay_weight).clamp(0.0, 1.0);
    let int_dist = interrogative_distance(q.interrogative, c.interrogative);

    let q_toks: BTreeSet<&str> = q.content_tokens.iter().map(String::as_str).collect();
    let c_toks: BTreeSet<&str> = c.content_tokens.iter().map(String::as_str).collect();
    let tok_inter = q_toks.intersection(&c_toks).count();
    let tok_union = q_toks.union(&c_toks).count().max(1);
    let token_jaccard = tok_inter as f64 / tok_union as f64;

    let q_ents: BTreeSet<&str> = q.ordered_entities.iter().map(String::as_str).collect();
    let c_ents: BTreeSet<&str> = c.ordered_entities.iter().map(String::as_str).collect();
    let entity_jaccard = soft_entity_jaccard(&q_ents, &c_ents);
    let entity_drift = (1.0 - entity_jaccard).clamp(0.0, 1.0);

    // Clifford antisymmetric bivector cosine in [-1, 1] -> risk in [0, 1].
    let clifford_sim = if !q.clifford_bivector.is_empty() && !c.clifford_bivector.is_empty() {
        cosine_sim_f32(&q.clifford_bivector, &c.clifford_bivector)
    } else {
        1.0
    };
    let bivector_risk = ((1.0 - clifford_sim) * 0.5).clamp(0.0, 1.0);

    // Directional preposition conflict ratio (`from X to Y` vs `from Y to X`).
    let mut shared_preps = 0_usize;
    let mut conflicted_preps = 0_usize;
    for (prep, q_objs) in &q.prep_bindings {
        if let Some(c_objs) = c.prep_bindings.get(prep) {
            let qs: BTreeSet<&str> = q_objs.iter().map(String::as_str).collect();
            let cs: BTreeSet<&str> = c_objs.iter().map(String::as_str).collect();
            if !qs.is_empty() && !cs.is_empty() {
                shared_preps += 1;
                if qs.is_disjoint(&cs) {
                    conflicted_preps += 1;
                }
            }
        }
    }
    let directional_prep_conflict = if shared_preps > 0 {
        (conflicted_preps as f64 / shared_preps as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Entity order discordance (sqrt scaling catches single pair swaps inside long sentences).
    let (shared_ent_n, ent_tau) =
        shared_order_concordance(&q.ordered_entities, &c.ordered_entities);
    let entity_order_risk = if shared_ent_n >= 2 {
        ((1.0 - ent_tau).clamp(0.0, 2.0) * 0.5)
            .sqrt()
            .clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Numeric sequence order discordance (catches `第一季比第二季` vs `第二季比第一季` and
    // `第 12 国会选区 ... 第 22 立法选区` vs `第 22 国会选区 ... 第 12 立法选区` where sorted multisets match).
    let (shared_num_n, num_tau) = shared_order_concordance(&q.ordered_numbers, &c.ordered_numbers);
    let num_order_risk = if shared_num_n >= 2 {
        ((1.0 - num_tau).clamp(0.0, 2.0) * 0.5)
            .sqrt()
            .clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Token order discordance & unigram-to-bigram continuity gap under near-identical vocabulary.
    let (shared_tok_n, tok_tau) = shared_order_concordance(&q.content_tokens, &c.content_tokens);
    let token_order_risk = if shared_tok_n >= 4 {
        ((1.0 - tok_tau).clamp(0.0, 2.0) * 0.5)
            .sqrt()
            .clamp(0.0, 1.0)
    } else {
        0.0
    };

    let word_bigram_contiguity = if q.content_tokens.len() >= 2 && c.content_tokens.len() >= 2 {
        let q_bi: BTreeSet<(&str, &str)> = q
            .content_tokens
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let c_bi: BTreeSet<(&str, &str)> = c
            .content_tokens
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let bi_inter = q_bi.intersection(&c_bi).count();
        let bi_union = q_bi.union(&c_bi).count().max(1);
        (bi_inter as f64 / bi_union as f64).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let char_jaccard = cjk_char_jaccard(&q.char_bigrams, &c.char_bigrams);
    let bigram_contiguity = if !q.char_bigrams.is_empty() && !c.char_bigrams.is_empty() {
        let char_bg = char_bigram_contiguity(&q.char_bigrams, &c.char_bigrams);
        (0.50 * word_bigram_contiguity + 0.50 * char_bg).clamp(0.0, 1.0)
    } else {
        word_bigram_contiguity
    };

    let effective_overlap = token_jaccard.max(char_jaccard);
    let bigram_scramble_risk = if effective_overlap >= 0.68
        && q.content_tokens.len() >= 4
        && c.content_tokens.len() >= 4
    {
        let continuity_gap = (effective_overlap - bigram_contiguity).max(0.0);
        ((continuity_gap - 0.22) / 0.36).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Clifford inversion magnitude combines exterior bivector divergence, entity-order swap,
    // numeric-sequence swap, token-order swap, and directional preposition conflict.
    let clifford_inversion =
        (0.45 * bivector_risk + 0.30 * token_order_risk + 0.25 * bigram_scramble_risk)
            .max(0.95 * entity_order_risk)
            .max(0.95 * num_order_risk)
            .max(directional_prep_conflict)
            .clamp(0.0, 1.0);

    // Phase 3/4 Bilingual PAWS Nonlinear Swap Interaction:
    //   `I_swap = max(0, max(Jaccard_uni, Jaccard_cjk_char) - 0.65) * Clifford_inversion * (1 - Bigram_contiguity)`
    let paws_swap_interaction =
        ((effective_overlap - 0.65).max(0.0) * clifford_inversion * (1.0 - bigram_contiguity))
            .clamp(0.0, 1.0);

    let overlap_weight = ((effective_overlap - 0.35) / 0.45).clamp(0.15, 1.0);
    let clifford_role_risk = (clifford_inversion * overlap_weight)
        .max(0.85 * directional_prep_conflict)
        .max(0.85 * num_order_risk)
        .max((paws_swap_interaction / 0.075).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);

    // Phase 4: Sparse lexical risk (`jieba-rs` fallback; upgraded in-place when `bge-m3` remote sparse is available).
    let sparse_overlap = sparse_lexical_overlap(&q.sparse_weights, &c.sparse_weights);
    let sparse_risk = (1.0 - sparse_overlap).clamp(0.0, 1.0);

    // Phase 4: Short-query domain collapse & CJK morpheme-disjoint concept substitution guard:
    //   1. Ultra-short vague questions (< 4 content tokens, no anchors) carry elevated ambiguity.
    //   2. In Chinese QA, true synonyms typically share a root morpheme (`提高`/`提升`, `还款`/`还钱`,
    //      `查看`/`查询`), whereas same-template different-concept negatives (`分期` vs `最低`,
    //      `征信` vs `违约金`, `账单日` vs `还款日`) exhibit mutually character-disjoint 2+ char CJK words.
    let min_content = q.content_tokens.len().min(c.content_tokens.len());
    let has_anchor = !q.ordered_entities.is_empty()
        || !c.ordered_entities.is_empty()
        || !q.numbers.is_empty()
        || !c.numbers.is_empty()
        || !q.code_identifiers.is_empty()
        || !c.code_identifiers.is_empty();
    let base_short_risk = if min_content < 4 && !has_anchor && token_jaccard < 0.85 {
        ((1.0 - token_jaccard) * 0.22).clamp(0.0, 0.22)
    } else if min_content <= 3 && token_jaccard < 0.60 && char_jaccard < 0.65 {
        ((0.65 - token_jaccard.max(char_jaccard)) * 0.18).clamp(0.0, 0.10)
    } else {
        0.0
    };
    let cjk_concept_sub_risk = if min_content <= 8 && effective_overlap >= 0.35 {
        let q_cjk_chars: BTreeSet<char> = q
            .content_tokens
            .iter()
            .flat_map(|t| t.chars())
            .filter(|ch| is_cjk_char(*ch))
            .collect();
        let c_cjk_chars: BTreeSet<char> = c
            .content_tokens
            .iter()
            .flat_map(|t| t.chars())
            .filter(|ch| is_cjk_char(*ch))
            .collect();
        if !q_cjk_chars.is_empty() && !c_cjk_chars.is_empty() {
            let q_disjoint = q
                .content_tokens
                .iter()
                .filter(|t| {
                    let cjk_cnt = t.chars().filter(|ch| is_cjk_char(*ch)).count();
                    cjk_cnt >= 2
                        && t.chars()
                            .filter(|ch| is_cjk_char(*ch))
                            .all(|ch| !c_cjk_chars.contains(&ch))
                })
                .count();
            let c_disjoint = c
                .content_tokens
                .iter()
                .filter(|t| {
                    let cjk_cnt = t.chars().filter(|ch| is_cjk_char(*ch)).count();
                    cjk_cnt >= 2
                        && t.chars()
                            .filter(|ch| is_cjk_char(*ch))
                            .all(|ch| !q_cjk_chars.contains(&ch))
                })
                .count();
            let mutual_pairs = q_disjoint.min(c_disjoint);
            if mutual_pairs > 0 {
                (0.065 * mutual_pairs as f64).min(0.15)
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };
    let short_ambiguity_risk = (base_short_risk + cjk_concept_sub_risk).clamp(0.0, 0.25);

    SoftRiskVector {
        cosine_distance,
        entity_drift,
        clifford_role_risk,
        interrogative_distance: int_dist,
        temporal_decay_risk,
        cross_encoder_risk: None,
        sparse_risk,
        short_ambiguity_risk,
        clifford_sim,
        entity_jaccard,
        token_jaccard,
        char_jaccard,
        directional_prep_conflict,
        bigram_contiguity,
        bigram_scramble_risk,
        paws_swap_interaction,
    }
}

/// Evaluate symbolic compatibility using the Phase 2 Hard-Veto + Continuous Soft-Risk pipeline
/// (without Cross-Encoder; used by synchronous unit tests and Fail-Open fallback).
pub fn verify_symbolic_equivalence(
    q: &SymbolicFingerprint,
    c: &SymbolicFingerprint,
    dense_cosine: f64,
) -> SymbolicGuardVerdict {
    let veto = evaluate_hard_vetoes(q, c);
    let soft = compute_soft_risk_vector(q, c, dense_cosine, 1.0);
    if veto.is_vetoed() {
        return SymbolicGuardVerdict {
            passed: false,
            reason: veto.as_str(),
            hard_veto: veto,
            clifford_sim: soft.clifford_sim,
            entity_jaccard: soft.entity_jaccard,
            token_jaccard: soft.token_jaccard,
            soft_risk: soft,
        };
    }

    let fused = soft.fused_risk(&RiskFusionWeights::default());
    let passed = fused <= 0.32;
    let reason = if passed {
        "PASS"
    } else if soft.directional_prep_conflict >= 0.5 {
        "DIRECTIONAL_PREPOSITION_ROLE_SWAP"
    } else if soft.clifford_role_risk >= 0.45 {
        "CLIFFORD_ROLE_ORDER_INVERSION"
    } else if soft.entity_drift >= 0.50 {
        "ENTITY_MISMATCH"
    } else if soft.interrogative_distance >= 0.70 {
        "INTERROGATIVE_TYPE_CLASH"
    } else {
        "CRC_SOFT_RISK_EXCEEDED"
    };

    SymbolicGuardVerdict {
        passed,
        reason,
        hard_veto: HardVetoReason::None,
        clifford_sim: soft.clifford_sim,
        entity_jaccard: soft.entity_jaccard,
        token_jaccard: soft.token_jaccard,
        soft_risk: soft,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pii_guard_catches_passwords_tokens_and_keys() {
        assert!(SecurityGuard::contains_pii_or_secret(
            "请记住我的密码是: SecretPass123"
        ));
        assert!(SecurityGuard::contains_pii_or_secret(
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload123.sig456789"
        ));
        assert!(SecurityGuard::contains_pii_or_secret(
            "我的手机号 13812345678 请绑定"
        ));
        assert!(!SecurityGuard::contains_pii_or_secret(
            "差旅报销预算 500 元以内，发票齐全，请审批"
        ));
    }

    #[test]
    fn namespace_isolates_tenants_users_and_system_prompts() {
        let alice = RequestScope::from_metadata(Some("acme"), Some("alice"), Some("Be concise."));
        let bob = RequestScope::from_metadata(Some("acme"), Some("bob"), Some("Be concise."));
        let alice_other_sys =
            RequestScope::from_metadata(Some("acme"), Some("alice"), Some("Be strict auditor."));

        assert_ne!(alice.namespace_key(true), bob.namespace_key(true));
        assert_ne!(
            alice.namespace_key(true),
            alice_other_sys.namespace_key(true)
        );
        assert_eq!(alice.namespace_key(false), bob.namespace_key(false));
    }

    #[test]
    fn phase2_hard_veto_only_blocks_numeric_and_polarity_while_soft_risk_preserves_paraphrases() {
        // 1. Numeric mismatch -> Hard Veto!
        let n1 = extract_symbolic_fingerprint("Janet's ducks lay 16 eggs per day.");
        let n2 = extract_symbolic_fingerprint("Janet's ducks lay 18 eggs per day.");
        assert_eq!(
            evaluate_hard_vetoes(&n1, &n2),
            HardVetoReason::NumericMismatch
        );

        // 2. Polarity / antonym flip -> Hard Veto!
        let p1 = extract_symbolic_fingerprint("How do I enable firewall rules on Linux?");
        let p2 = extract_symbolic_fingerprint("How do I disable firewall rules on Linux?");
        assert_eq!(evaluate_hard_vetoes(&p1, &p2), HardVetoReason::PolarityFlip);

        // 3. Synonym entity alias (`USA` vs `United States`) -> NO Hard Veto & ZERO entity drift!
        let u1 = extract_symbolic_fingerprint("What is the best city to visit in USA?");
        let u2 = extract_symbolic_fingerprint("Which city is best to visit in the United States?");
        assert_eq!(evaluate_hard_vetoes(&u1, &u2), HardVetoReason::None);
        let sr_us = compute_soft_risk_vector(&u1, &u2, 0.88, 1.0);
        assert!(
            sr_us.entity_drift < 0.05,
            "USA vs United States should normalize cleanly, got entity_drift={}",
            sr_us.entity_drift
        );

        // 4. Active/passive voice paraphrase -> NO Hard Veto, low risk once Cross-Encoder confirms!
        let a1 = extract_symbolic_fingerprint("The dog bit the boy in the park.");
        let a2 = extract_symbolic_fingerprint("The boy was bitten by the dog in the park.");
        assert_eq!(evaluate_hard_vetoes(&a1, &a2), HardVetoReason::None);
        let mut sr_pass = compute_soft_risk_vector(&a1, &a2, 0.90, 1.0);
        sr_pass.cross_encoder_risk = Some(0.01); // NLI confirms bidirectional entailment (0.99)
        let fused_pass = sr_pass.fused_risk(&RiskFusionWeights::default());
        assert!(
            fused_pass < 0.25,
            "Active/passive paraphrase confirmed by CE should have low fused risk, got {fused_pass}"
        );

        // 5. PAWS directional role swap -> high Clifford & directional prep risk even if CE is optimistic!
        let sw1 = extract_symbolic_fingerprint("Flights from New York to Florida are expensive.");
        let sw2 = extract_symbolic_fingerprint("Flights from Florida to New York are expensive.");
        assert_eq!(evaluate_hard_vetoes(&sw1, &sw2), HardVetoReason::None);
        let mut sr_swap = compute_soft_risk_vector(&sw1, &sw2, 0.97, 1.0);
        sr_swap.cross_encoder_risk = Some(0.05);
        let fused_swap = sr_swap.fused_risk(&RiskFusionWeights::default());
        assert!(
            fused_swap > 0.45,
            "PAWS directional swap must yield high fused risk, got {fused_swap}"
        );
    }

    #[test]
    fn phase3_paws_swap_interaction_discriminates_swaps_from_qqp_paraphrases() {
        // 1. QQP reformulated paraphrase (lower unigram overlap) -> I_swap == 0.0!
        let q1 = extract_symbolic_fingerprint("How can I learn Python programming quickly?");
        let q2 =
            extract_symbolic_fingerprint("What is the fastest way to master coding in Python?");
        let sr_qqp = compute_soft_risk_vector(&q1, &q2, 0.86, 1.0);
        assert!(
            sr_qqp.paws_swap_interaction <= 1e-9,
            "QQP paraphrase with lexical reformulation must have I_swap == 0.0, got {}",
            sr_qqp.paws_swap_interaction
        );
        assert!(
            !sr_qqp.needs_structural_rerank(),
            "Clean QQP paraphrase must not trigger structural PAWS rerank"
        );

        // 2. PAWS word-bag entity swap (high unigram Jaccard > 0.70, scrambled bigrams & Clifford sign flip) -> sharp I_swap spike!
        let p1 = extract_symbolic_fingerprint(
            "In 1995, Alice mentored Bob at Stanford University before moving to Boston.",
        );
        let p2 = extract_symbolic_fingerprint(
            "In 1995, Bob mentored Alice at Stanford University before moving to Boston.",
        );
        let sr_paws = compute_soft_risk_vector(&p1, &p2, 0.98, 1.0);
        assert!(
            sr_paws.token_jaccard > 0.85,
            "PAWS pair must have high unigram Jaccard, got {}",
            sr_paws.token_jaccard
        );
        assert!(
            sr_paws.paws_swap_interaction >= 0.02,
            "PAWS word-bag swap must trigger strong I_swap >= 0.02, got {}",
            sr_paws.paws_swap_interaction
        );
        assert!(
            sr_paws.needs_structural_rerank(),
            "PAWS high-cosine swap MUST force structural rerank scrutiny even above grey_high"
        );
    }

    #[test]
    fn phase4_chinese_numerals_double_negation_exclusion_and_pawsx_swap_guard() {
        // 1. Equivalent Chinese/Arabic numerals MUST NOT veto (`1.5万` == `一万五千` == `15000`).
        let n1 = extract_symbolic_fingerprint("借款1.5万分12期怎么还");
        let n2 = extract_symbolic_fingerprint("借款一万五千分十二期怎么还");
        let n3 = extract_symbolic_fingerprint("借款15000分12期怎么还");
        let n4 = extract_symbolic_fingerprint("借款1.5千分12期怎么还");
        assert_eq!(evaluate_hard_vetoes(&n1, &n2), HardVetoReason::None);
        assert_eq!(evaluate_hard_vetoes(&n1, &n3), HardVetoReason::None);
        assert_eq!(
            evaluate_hard_vetoes(&n1, &n4),
            HardVetoReason::NumericMismatch
        );

        // Ratio & currency unit strictness (`三成` == `30%`, `三成` != `七成`, `三千元` != `三万元`).
        let r1 = extract_symbolic_fingerprint("首付三成利息多少");
        let r2 = extract_symbolic_fingerprint("首付30%利息多少");
        let r3 = extract_symbolic_fingerprint("首付七成利息多少");
        assert_eq!(evaluate_hard_vetoes(&r1, &r2), HardVetoReason::None);
        assert_eq!(
            evaluate_hard_vetoes(&r1, &r3),
            HardVetoReason::NumericMismatch
        );

        // 2. Double negation cancels to affirmative, single negation vetoes, exclusion mismatch vetoes.
        let p_aff = extract_symbolic_fingerprint("花呗可以提前还款吗");
        let p_dn = extract_symbolic_fingerprint("花呗并非不能提前还款");
        let p_neg = extract_symbolic_fingerprint("花呗不能提前还款吗");
        let p_exc = extract_symbolic_fingerprint("除了VIP用户以外花呗可以提前还款吗");
        assert_eq!(evaluate_hard_vetoes(&p_aff, &p_dn), HardVetoReason::None);
        assert_eq!(
            evaluate_hard_vetoes(&p_aff, &p_neg),
            HardVetoReason::PolarityFlip
        );
        assert_eq!(
            evaluate_hard_vetoes(&p_aff, &p_exc),
            HardVetoReason::PolarityFlip
        );

        // 3. Chinese PAWS-X role reversal (`从北京飞往上海` vs `从上海飞往北京`).
        let sw1 = extract_symbolic_fingerprint("明天从北京飞往上海的航班要多久");
        let sw2 = extract_symbolic_fingerprint("明天从上海飞往北京的航班要多久");
        let sr_zh_swap = compute_soft_risk_vector(&sw1, &sw2, 0.98, 1.0);
        assert!(
            sr_zh_swap.directional_prep_conflict >= 0.5 || sr_zh_swap.paws_swap_interaction > 0.005,
            "Chinese directional swap must elevate structural swap risk: {sr_zh_swap:?}"
        );
        assert!(sr_zh_swap.needs_structural_rerank());

        // 4. Bilingual alias equivalence (`读写锁` <-> `RwLock`) keeps entity drift near 0.
        let cs1 = extract_symbolic_fingerprint("Rust里面读写锁怎么用");
        let cs2 = extract_symbolic_fingerprint("Rust中RwLock如何使用");
        let sr_cs = compute_soft_risk_vector(&cs1, &cs2, 0.91, 1.0);
        assert!(
            sr_cs.entity_drift < 0.2,
            "Bilingual alias 读写锁 <-> RwLock should have low entity_drift, got {}",
            sr_cs.entity_drift
        );

        // 5. Chinese numeric-sequence swap (`第一季比第二季` vs `第二季比第一季`) and
        //    high-char-overlap PAWS-X clause swap elevate fused risk sharply even under optimistic CE!
        let ns1 = extract_symbolic_fingerprint("第一季比第二季更受评论家的喜爱。");
        let ns2 = extract_symbolic_fingerprint("第二季比第一季更受评论家的喜爱。");
        let mut sr_num_swap = compute_soft_risk_vector(&ns1, &ns2, 0.98, 1.0);
        sr_num_swap.cross_encoder_risk = Some(0.02);
        let fused_num_swap = sr_num_swap.fused_risk(&RiskFusionWeights::default());
        assert!(
            fused_num_swap >= 0.45,
            "Chinese numeric order swap must yield high fused risk, got {fused_num_swap}"
        );
        assert!(sr_num_swap.needs_structural_rerank());

        let cl1 = extract_symbolic_fingerprint(
            "如果句子中存在多个语法类别，则仅有第一个类别带复数标记。",
        );
        let cl2 = extract_symbolic_fingerprint(
            "如果一个句子中有多个语法类别，只有复数形式会带有第一个标记。",
        );
        let mut sr_cl_swap = compute_soft_risk_vector(&cl1, &cl2, 0.95, 1.0);
        sr_cl_swap.cross_encoder_risk = Some(0.05);
        let fused_cl_swap = sr_cl_swap.fused_risk(&RiskFusionWeights::default());
        assert!(
            fused_cl_swap >= 0.25,
            "Chinese high-char-overlap clause swap must spike fused risk >= 0.25, got {fused_cl_swap} ({sr_cl_swap:?})"
        );
    }

    #[test]
    fn phase5_sha256_canonical_json_and_l2_write_admission_guard() {
        // 1. Verify FIPS 180-4 SHA-256 against NIST test vector ("abc").
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // 2. Canonical JSON produces identical hashes for reordered json_schema keys, distinct for different schemas.
        let schema_a = serde_json::json!({
            "type": "json_schema",
            "json_schema": { "name": "order", "schema": { "type": "object", "properties": { "a": {"type": "string"}, "b": {"type": "number"} } } }
        });
        let schema_a_reordered = serde_json::json!({
            "json_schema": { "schema": { "properties": { "b": {"type": "number"}, "a": {"type": "string"} }, "type": "object" }, "name": "order" },
            "type": "json_schema"
        });
        let schema_b = serde_json::json!({
            "type": "json_schema",
            "json_schema": { "name": "invoice", "schema": { "type": "object", "properties": { "total": {"type": "number"} } } }
        });
        let mut scope_a = RequestScope::default();
        scope_a.apply_protocol_contract(Some(&schema_a), None, None, Some(0.2), Some(1), false);
        let mut scope_a2 = RequestScope::default();
        scope_a2.apply_protocol_contract(
            Some(&schema_a_reordered),
            None,
            None,
            Some(0.2),
            Some(1),
            false,
        );
        let mut scope_b = RequestScope::default();
        scope_b.apply_protocol_contract(Some(&schema_b), None, None, Some(0.2), Some(1), false);
        assert_eq!(
            scope_a.response_format_fingerprint,
            scope_a2.response_format_fingerprint
        );
        assert_ne!(
            scope_a.response_format_fingerprint,
            scope_b.response_format_fingerprint
        );
        assert!(scope_a.expects_json);

        // 3. Auto-bypass checks for temperature > max, n > 1, and multimodal content.
        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            ..Default::default()
        };
        let mut high_temp = RequestScope::default();
        high_temp.apply_protocol_contract(None, None, None, Some(0.95), Some(1), false);
        assert_eq!(
            SecurityGuard::inspect_request("What is Rust?", &high_temp, &cfg),
            BypassReason::HighTemperature
        );
        let mut multi_n = RequestScope::default();
        multi_n.apply_protocol_contract(None, None, None, Some(0.2), Some(3), false);
        assert_eq!(
            SecurityGuard::inspect_request("What is Rust?", &multi_n, &cfg),
            BypassReason::MultipleChoicesN
        );
        let mut multimodal = RequestScope::default();
        multimodal.apply_protocol_contract(None, None, None, Some(0.2), Some(1), true);
        assert_eq!(
            SecurityGuard::inspect_request("Describe this image", &multimodal, &cfg),
            BypassReason::MultimodalInput
        );

        // 4. WriteAdmissionGuard rejects polluted/incomplete/invalid responses while admitting clean stop outputs.
        assert_eq!(
            WriteAdmissionGuard::evaluate("Valid answer.", Some("stop"), false, false, &cfg),
            WriteAdmissionVerdict::Admitted
        );
        assert_eq!(
            WriteAdmissionGuard::evaluate("   \n\t ", Some("stop"), false, false, &cfg),
            WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::EmptyOrWhitespace)
        );
        assert_eq!(
            WriteAdmissionGuard::evaluate("Truncated...", Some("length"), false, false, &cfg),
            WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::NonStopFinishReason)
        );
        assert_eq!(
            WriteAdmissionGuard::evaluate("", Some("tool_calls"), true, false, &cfg),
            WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::ToolCallResponse)
        );
        assert_eq!(
            WriteAdmissionGuard::evaluate(
                "I'm sorry, as an AI language model I cannot assist with that request.",
                Some("stop"),
                false,
                false,
                &cfg
            ),
            WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::RefusalOrErrorTemplate)
        );
        assert_eq!(
            WriteAdmissionGuard::evaluate("not valid json {", Some("stop"), false, true, &cfg),
            WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::InvalidJsonFormat)
        );
        assert_eq!(
            WriteAdmissionGuard::evaluate("{\"status\":\"ok\"}", Some("stop"), false, true, &cfg),
            WriteAdmissionVerdict::Admitted
        );
        assert_eq!(
            WriteAdmissionGuard::evaluate(
                "Use API key sk-live1234567890abcdef",
                Some("stop"),
                false,
                false,
                &cfg
            ),
            WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::PiiDetected)
        );

        // 5. Distinct models isolate into separate partitions, and tool entrance guard honors `cache_tool_calls`.
        let mut scope_m1 = RequestScope::default();
        scope_m1.set_requested_model(Some("gpt-4o"));
        let mut scope_m2 = RequestScope::default();
        scope_m2.set_requested_model(Some("gemini-4-hydrogen-low"));
        assert_ne!(
            scope_m1.protocol_partition_suffix(),
            scope_m2.protocol_partition_suffix()
        );
        let scope_tools = RequestScope {
            has_tools: true,
            ..Default::default()
        };
        assert_eq!(
            SecurityGuard::inspect_request("Call weather tool", &scope_tools, &cfg),
            BypassReason::AgentToolLoop
        );
    }
}

/// Reason why an upstream response was rejected from entering the L2 shared KV pool
/// (the response is still returned normally to the caller).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum L2WriteRejectionReason {
    EmptyOrWhitespace,
    NonStopFinishReason,
    ToolCallResponse,
    RefusalOrErrorTemplate,
    InvalidJsonFormat,
    PiiDetected,
}

impl L2WriteRejectionReason {
    /// Stable lowercase Prometheus label value for `edkvm_l2_write_rejected_total{reason="..."}`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptyOrWhitespace => "empty_or_whitespace",
            Self::NonStopFinishReason => "non_stop_finish_reason",
            Self::ToolCallResponse => "tool_call_response",
            Self::RefusalOrErrorTemplate => "refusal_or_error_template",
            Self::InvalidJsonFormat => "invalid_json_format",
            Self::PiiDetected => "pii_detected",
        }
    }
}

/// Admission verdict returned by `WriteAdmissionGuard`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteAdmissionVerdict {
    Admitted,
    Rejected(L2WriteRejectionReason),
}

fn default_refusal_templates() -> &'static [&'static str] {
    &[
        "as an ai language model",
        "i cannot assist with",
        "i can't assist with",
        "i am unable to fulfill",
        "i'm unable to fulfill",
        "i cannot fulfill this request",
        "i'm sorry, i cannot",
        "rate limit exceeded",
        "too many requests",
        "internal server error",
        "service temporarily unavailable",
        "bad gateway",
        "upstream request failed",
        "作为一个人工智能",
        "作为ai语言模型",
        "抱歉，我无法",
        "很抱歉，我不能",
        "服务暂时不可用",
        "请求过于频繁",
        "系统繁忙，请稍后再试",
    ]
}

/// Phase 5 L2 Shared Pool Write Admission Guard preventing truncated, refused, malformed JSON,
/// tool-call, or PII-tainted upstream responses from polluting cross-user shared cache.
pub struct WriteAdmissionGuard;

impl WriteAdmissionGuard {
    /// Evaluate whether an upstream response may be admitted into the L2 shared KV pool.
    pub fn evaluate(
        answer: &str,
        finish_reason: Option<&str>,
        has_tool_calls: bool,
        expects_json: bool,
        config: &EdkvmConfig,
    ) -> WriteAdmissionVerdict {
        // 1. Tool-call outputs never enter L2 shared pool unless explicitly enabled.
        if has_tool_calls && !config.cache_tool_calls {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::ToolCallResponse);
        }

        // 2. Empty or whitespace-only responses are never cached.
        let trimmed = answer.trim();
        if trimmed.is_empty() {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::EmptyOrWhitespace);
        }

        // 3. Only normal completed generations (`finish_reason == "stop"`) may enter L2.
        if let Some(fr) = finish_reason.map(str::trim).filter(|s| !s.is_empty()) {
            if !fr.eq_ignore_ascii_case("stop") {
                return WriteAdmissionVerdict::Rejected(
                    L2WriteRejectionReason::NonStopFinishReason,
                );
            }
        }

        // 4. Reject upstream refusal / error / rate-limit templates (built-in + configured).
        let lower = trimmed.to_lowercase();
        if default_refusal_templates()
            .iter()
            .any(|tpl| lower.contains(tpl))
            || config
                .refusal_templates
                .iter()
                .filter(|tpl| !tpl.trim().is_empty())
                .any(|tpl| lower.contains(&tpl.trim().to_lowercase()))
        {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::RefusalOrErrorTemplate);
        }

        // 5. Structured JSON contract requires strictly parseable JSON payload.
        if expects_json && serde_json::from_str::<serde_json::Value>(trimmed).is_err() {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::InvalidJsonFormat);
        }

        // 6. Outbound PII / secret guard.
        if config.enable_pii_guard && SecurityGuard::contains_pii_or_secret(trimmed) {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::PiiDetected);
        }

        WriteAdmissionVerdict::Admitted
    }
}
