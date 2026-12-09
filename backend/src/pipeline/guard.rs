//! Phase 6 Zero-Lexicon Security, Protocol Contract, & Pure-Math Semantic Verification Guards (`guard.rs`).
//!
//! Strictly obeys the Zero Natural-Language Lexicon Iron Law:
//!   1. Tenant / User / System-Prompt / Protocol-Contract Namespace Isolation (`RequestScope`)
//!   2. Pure Math & Protocol Security Detection (Luhn checksum, Shannon entropy $H(s) > 4.5$,
//!      strict protocol syntax regexes — ZERO natural-language keyword/phrase lists)
//!   3. Stage 1 Pure-Math Hard Veto (Arabic numerals + pure math comparison operators)
//!   4. Stage 1 Subword Geometric Risk (`bge-m3` Native Sparse Salient Diff $\mathcal{D}_{\text{salient}}$,
//!      peak salience ratio $\rho_{\max}$, and Weighted Kendall-Tau Inversion $\mathcal{I}_{\text{order}}$)
//!      that strips Fast-Path on ANY micro-perturbation and escalates to Stage 2 Bidirectional NLI
//!   5. `WriteAdmissionGuard`: protocol/format checks + binary `LatentProbes` refusal probability
//!      (ZERO hardcoded refusal templates).

use serde::{Deserialize, Serialize};

use crate::core::fhrr::fnv1a32;
use crate::domain::{BypassReason, EdkvmConfig};
use crate::pipeline::subword_math::{
    compute_sparse_salient_diff, compute_subword_adjacency_break,
    compute_weighted_kendall_tau_inversion, extract_math_signature, fallback_sparse_tokens,
    has_protocol_secret_or_pii, SparseToken,
};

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

/// Recursively canonicalize JSON objects with sorted keys for deterministic upstream prefix KV caching.
pub fn canonicalize_json_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(canonicalize_json_value).collect())
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = serde_json::Map::new();
            for k in keys {
                sorted.insert(k.clone(), canonicalize_json_value(&map[k]));
            }
            serde_json::Value::Object(sorted)
        }
        other => other.clone(),
    }
}

/// Rebind cached `tool_calls` with fresh unique `id`s per replay so multi-turn Agent loops never collide.
pub fn rebind_fresh_tool_call_ids(
    tool_calls: &[serde_json::Value],
    nonce: u64,
) -> Vec<serde_json::Value> {
    tool_calls
        .iter()
        .enumerate()
        .map(|(idx, tc)| {
            let mut cloned = tc.clone();
            if let Some(obj) = cloned.as_object_mut() {
                obj.insert(
                    "id".to_string(),
                    serde_json::Value::String(format!("call_edkvm_{nonce}_{idx}")),
                );
                if !obj.contains_key("type") {
                    obj.insert(
                        "type".to_string(),
                        serde_json::Value::String("function".to_string()),
                    );
                }
            }
            cloned
        })
        .collect()
}

/// Compute an exact canonical trajectory key over system prompt, tool definitions, and message history,
/// stripping ephemeral `id` / `tool_call_id` tokens so identical tool observation loops share cache hits.
pub fn compute_canonical_trajectory_key(
    messages: &[serde_json::Value],
    tools_fp: Option<&str>,
    sys_fp: &str,
) -> String {
    let normalized_msgs: Vec<serde_json::Value> = messages
        .iter()
        .map(|msg| {
            let role = msg
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let name = msg
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let content = msg
                .get("content")
                .map(|c| crate::pipeline::agent_opt::canonicalize_tool_content_value(role, c))
                .unwrap_or(serde_json::Value::Null);
            let tool_calls = msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    let norm_tcs: Vec<serde_json::Value> = arr
                        .iter()
                        .map(|tc| {
                            let typ = tc
                                .get("type")
                                .and_then(|v| v.as_str())
                                .unwrap_or("function");
                            let func = tc.get("function");
                            let fname = func
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let args_val = func
                                .and_then(|f| f.get("arguments"))
                                .map(|a| {
                                    if let Some(s) = a.as_str() {
                                        serde_json::from_str::<serde_json::Value>(s)
                                            .map(|parsed| canonicalize_json_value(&parsed))
                                            .unwrap_or_else(|_| {
                                                serde_json::Value::String(s.trim().to_string())
                                            })
                                    } else {
                                        canonicalize_json_value(a)
                                    }
                                })
                                .unwrap_or(serde_json::Value::Null);
                            serde_json::json!({
                                "type": typ,
                                "name": fname,
                                "arguments": args_val
                            })
                        })
                        .collect();
                    serde_json::Value::Array(norm_tcs)
                })
                .unwrap_or(serde_json::Value::Null);
            serde_json::json!({
                "role": role,
                "name": name,
                "content": content,
                "tool_calls": tool_calls
            })
        })
        .collect();
    let payload = serde_json::json!({
        "sys": sys_fp,
        "tools": tools_fp.unwrap_or("none"),
        "messages": normalized_msgs
    });
    let canon = canonical_json_string(&payload);
    let digest = sha256_hex(canon.as_bytes());
    format!("traj_{}", &digest[..32])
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

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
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
        cleaned.to_ascii_lowercase()
    }
}

/// Zero-lexicon pre-embedding Security & Protocol Guard.
///
/// Enforces deterministic protocol invariants (`multimodal`, `n > 1`, `temperature > max`,
/// `tools`/`tool_messages`) plus pure mathematical/protocol secret detectors (Luhn checksum,
/// Shannon entropy $H(s) > 4.5$, Email/IP/JWT/PEM/key prefixes).
/// Semantic PII & volatile real-time intents are classified post-embedding by `LatentProbes`.
pub struct SecurityGuard;

impl SecurityGuard {
    pub fn inspect_request(
        query: &str,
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
            .is_some_and(|t| t > config.max_cache_temperature)
        {
            return BypassReason::HighTemperature;
        }
        if (scope.has_tools || scope.has_tool_messages) && !config.cache_tool_calls {
            return BypassReason::AgentToolLoop;
        }
        if config.enable_pii_guard && has_protocol_secret_or_pii(query) {
            return BypassReason::PiiCredential;
        }
        BypassReason::None
    }

    /// Inspect an upstream response purely via math/protocol secret detection (Luhn/Entropy/Syntax).
    pub fn response_contains_sensitive_data(response: &str) -> bool {
        has_protocol_secret_or_pii(response)
    }

    /// Inspect an upstream response and return a `BypassReason` if math/protocol secrets or PII appear.
    pub fn inspect_response(response: &str, config: &EdkvmConfig) -> BypassReason {
        if config.enable_pii_guard && has_protocol_secret_or_pii(response) {
            return BypassReason::PiiCredential;
        }
        BypassReason::None
    }
}

/// Rejection reason for `WriteAdmissionGuard` (exported to Prometheus metrics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum L2WriteRejectionReason {
    NonStopFinishReason,
    EmptyOrWhitespace,
    TooShort,
    RefusalOrErrorTemplate,
    InvalidJsonFormat,
    ToolCallResponse,
    ToolPolicyBlocked,
    ContainsPii,
}

impl L2WriteRejectionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NonStopFinishReason => "non_stop_finish_reason",
            Self::EmptyOrWhitespace => "empty_or_whitespace",
            Self::TooShort => "too_short",
            Self::RefusalOrErrorTemplate => "refusal_or_error_template",
            Self::InvalidJsonFormat => "invalid_json_format",
            Self::ToolCallResponse => "tool_call_response",
            Self::ToolPolicyBlocked => "tool_policy_blocked",
            Self::ContainsPii => "contains_pii",
        }
    }
}

/// Admission verdict returned by `WriteAdmissionGuard`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteAdmissionVerdict {
    Admitted,
    Rejected(L2WriteRejectionReason),
}

/// Zero-lexicon Write Admission Guard protecting L2 cache from corrupted/incomplete/refusal outputs.
pub struct WriteAdmissionGuard;

impl WriteAdmissionGuard {
    /// Enforce operator-configured protocol tool-name allowlist/denylist (`cache_tool_allowlist` /
    /// `cache_tool_denylist`) over emitted OpenAI `tool_calls`. Returns `false` if any emitted
    /// function name is explicitly denied or falls outside a non-empty allowlist.
    pub fn is_tool_calls_permitted(tool_calls: &[serde_json::Value], config: &EdkvmConfig) -> bool {
        if tool_calls.is_empty() {
            return true;
        }
        let has_allow = !config.cache_tool_allowlist.is_empty();
        let has_deny = !config.cache_tool_denylist.is_empty();
        if !has_allow && !has_deny {
            return true;
        }
        for tc in tool_calls {
            let fn_name = tc
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");
            if fn_name.is_empty() {
                if has_allow {
                    return false;
                }
                continue;
            }
            if has_deny
                && config
                    .cache_tool_denylist
                    .iter()
                    .any(|d| d.trim().eq_ignore_ascii_case(fn_name))
            {
                return false;
            }
            if has_allow
                && !config
                    .cache_tool_allowlist
                    .iter()
                    .any(|a| a.trim().eq_ignore_ascii_case(fn_name))
            {
                return false;
            }
        }
        true
    }

    /// Evaluate protocol/structural admission without latent refusal probe (defaults `is_refusal = false`).
    pub fn evaluate(
        response_text: &str,
        finish_reason: Option<&str>,
        has_tool_calls: bool,
        expects_json: bool,
        config: &EdkvmConfig,
    ) -> WriteAdmissionVerdict {
        Self::evaluate_with_probe(
            response_text,
            finish_reason,
            has_tool_calls,
            expects_json,
            false,
            config,
        )
    }

    /// Evaluate full Phase 6 admission combining protocol checks + binary `LatentProbes` refusal decision.
    pub fn evaluate_with_probe(
        response_text: &str,
        finish_reason: Option<&str>,
        has_tool_calls: bool,
        expects_json: bool,
        latent_probe_refusal: bool,
        config: &EdkvmConfig,
    ) -> WriteAdmissionVerdict {
        if has_tool_calls && !config.cache_tool_calls {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::ToolCallResponse);
        }
        if let Some(fr) = finish_reason.map(str::trim).filter(|s| !s.is_empty()) {
            let fr_lower = fr.to_ascii_lowercase();
            let allowed = fr_lower == "stop"
                || fr_lower == "end_turn"
                || (config.cache_tool_calls && fr_lower == "tool_calls");
            if !allowed {
                return WriteAdmissionVerdict::Rejected(
                    L2WriteRejectionReason::NonStopFinishReason,
                );
            }
        }
        let trimmed = response_text.trim();
        let allow_empty_for_tools = has_tool_calls && config.cache_tool_calls;
        if !allow_empty_for_tools {
            if trimmed.is_empty() {
                return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::EmptyOrWhitespace);
            }
            if trimmed.chars().count() < 2 {
                return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::TooShort);
            }
        }
        if latent_probe_refusal && !trimmed.is_empty() {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::RefusalOrErrorTemplate);
        }
        if expects_json && serde_json::from_str::<serde_json::Value>(trimmed).is_err() {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::InvalidJsonFormat);
        }
        if config.enable_pii_guard && has_protocol_secret_or_pii(trimmed) {
            return WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::ContainsPii);
        }
        WriteAdmissionVerdict::Admitted
    }
}

/// Pure mathematical & neural hard veto reason (zero natural-language lexicons).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum HardVetoReason {
    None,
    /// Unordered Arabic numeral set or explicit math comparison operator mismatch (`137` vs `1`, `>` vs `<`).
    NumericMismatch,
    /// Stage 2 Bidirectional Multilingual NLI contradiction veto (`P_contra_max >= threshold`).
    NliContradiction,
}

impl HardVetoReason {
    pub const fn is_vetoed(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Zero-lexicon symbolic & subword geometric fingerprint stored alongside each cache entry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolicFingerprint {
    /// Sorted deduplicated canonical Arabic numerals (`\p{Nd}`, decimals, scientific, percent).
    #[serde(default)]
    pub numbers: Vec<String>,
    /// Sequence-ordered canonical Arabic numerals (captures operand swaps like `10 - 3` vs `3 - 10`).
    #[serde(default)]
    pub ordered_numbers: Vec<String>,
    /// Sequence-ordered pure mathematical comparison operators (`<`, `>`, `<=`, `>=`, `!=`, `=`).
    #[serde(default)]
    pub math_operators: Vec<String>,
    /// Deterministic hash signature of `numbers` + `math_operators` (used for Singleflight bucketing).
    #[serde(default)]
    pub numeric_sig: u64,
    /// Pure-math structural flag (0 in zero-lexicon mode; kept for Singleflight bucket schema stability).
    #[serde(default)]
    pub polarity_mask: u8,
    /// Native `bge-m3` ordered subword salience tokens (or pure-math fallback tokens).
    #[serde(default)]
    pub sparse_tokens: Vec<SparseToken>,
    /// Character length of normalized query (used for Diff-Window triggering).
    #[serde(default)]
    pub char_len: usize,
}

/// Extract a zero-lexicon fingerprint using pure-math fallback sparse tokens.
pub fn extract_symbolic_fingerprint(text: &str) -> SymbolicFingerprint {
    let sparse_tokens = fallback_sparse_tokens(text);
    extract_symbolic_fingerprint_with_sparse(text, sparse_tokens)
}

/// Extract a zero-lexicon fingerprint enriched with native `bge-m3` ordered sparse tokens.
pub fn extract_symbolic_fingerprint_with_sparse(
    text: &str,
    sparse_tokens: Vec<SparseToken>,
) -> SymbolicFingerprint {
    let math = extract_math_signature(text);
    let sig_str = format!(
        "n:[{}]|op:[{}]",
        math.numbers.join(","),
        math.math_operators.join(",")
    );
    let numeric_sig = fnv1a32(&sig_str) as u64;
    SymbolicFingerprint {
        numbers: math.numbers,
        ordered_numbers: math.ordered_numbers,
        math_operators: math.math_operators,
        numeric_sig,
        polarity_mask: 0,
        sparse_tokens,
        char_len: text.chars().count(),
    }
}

/// Stage 1 Pure-Math Hard Veto: rejects ONLY provable numeric or explicit math-operator mismatches.
///
/// All semantic polarity, antonym, negation, and role-swap conflicts are caught purely by
/// `bge-m3` Sparse Salient Diff + Weighted Kendall-Tau + Stage 2 Bidirectional Multilingual NLI.
pub fn evaluate_hard_vetoes(a: &SymbolicFingerprint, b: &SymbolicFingerprint) -> HardVetoReason {
    if a.numbers != b.numbers {
        return HardVetoReason::NumericMismatch;
    }
    if (!a.math_operators.is_empty() || !b.math_operators.is_empty())
        && a.math_operators != b.math_operators
    {
        return HardVetoReason::NumericMismatch;
    }
    HardVetoReason::None
}

/// Configurable fusion weights for Stage 2 + Conformal Risk Control.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RiskFusionWeights {
    pub w_ce: f64,
    pub w_cosine: f64,
    pub w_salient: f64,
    pub w_kendall: f64,
    pub w_numeric_order: f64,
    pub w_decay: f64,
}

impl Default for RiskFusionWeights {
    fn default() -> Self {
        Self {
            w_ce: 0.48,
            w_cosine: 0.14,
            w_salient: 0.14,
            w_kendall: 0.16,
            w_numeric_order: 0.05,
            w_decay: 0.03,
        }
    }
}

impl RiskFusionWeights {
    pub fn from_config(cfg: &EdkvmConfig) -> Self {
        Self {
            w_ce: cfg.fusion_w_ce,
            w_cosine: cfg.fusion_w_cosine,
            w_salient: (cfg.fusion_w_entity + cfg.fusion_w_sparse) * 0.5,
            w_kendall: cfg.fusion_w_clifford,
            w_numeric_order: cfg.fusion_w_interrogative.max(0.05),
            w_decay: cfg.fusion_w_decay,
        }
    }
}

/// Continuous zero-lexicon soft risk vector combining dense geometry, `bge-m3` sparse salient diff,
/// subword Weighted Kendall-Tau inversion, numeric operand order, temporal decay, and Stage 2 NLI/CE.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SoftRiskVector {
    /// Dense cosine distance `1 - cos(e1, e2)` in `[0, 1]`.
    pub cosine_distance: f64,
    /// `bge-m3` symmetric salient subword diff $\mathcal{D}_{\text{salient}} \in [0, 1]$.
    pub sparse_salient_diff: f64,
    /// Peak unmatched subword salience ratio $\rho_{\max} = \max_{t \in T_1 \triangle T_2} w(t) / \bar{w}$.
    pub sparse_rho_max: f64,
    /// Symmetric two-sided unmatched peak $\min(\rho_{A\setminus B}, \rho_{B\setminus A})$.
    pub sparse_rho_bi_min: f64,
    /// Weighted Jaccard overlap $1 - \mathcal{D}_{\text{salient}} \in [0, 1]$.
    pub sparse_overlap: f64,
    /// Subword Weighted Kendall-Tau inversion $\mathcal{I}_{\text{order}} \in [0, 1]$.
    pub kendall_order_inversion: f64,
    /// Containment-safe subword adjacency order break $\mathcal{I}_{\text{adj}} \in [0, 1]$.
    pub adj_order_break: f64,
    /// Same unordered numbers but different sequence order (e.g. `10 - 3` vs `3 - 10`).
    pub numeric_order_risk: f64,
    /// Temporal half-life staleness risk `1 - decay_weight` in `[0, 1]`.
    pub temporal_decay_risk: f64,
    /// Stage 2 Cross-Encoder risk `1 - bidirectional_score` when evaluated.
    pub cross_encoder_risk: Option<f64>,
    /// Stage 2 Bidirectional Multilingual NLI max contradiction probability when evaluated.
    pub nli_max_contradiction: Option<f64>,
    /// Stage 2 Bidirectional Multilingual NLI min entailment probability when evaluated.
    pub nli_min_entailment: Option<f64>,
    /// True when any high-salience subword differs (strips Fast-Path -> forces NLI).
    pub has_salient_perturbation: bool,
    /// Fraction of query A's salient sparse weight absent from query B in `[0, 1]`.
    #[serde(default)]
    pub uncovered_mass_a: f64,
    /// Fraction of query B's salient sparse weight absent from query A in `[0, 1]`.
    #[serde(default)]
    pub uncovered_mass_b: f64,
    /// True when Stage 2 score comes from a symmetric relevance reranker without NLI.
    #[serde(default)]
    pub is_symmetric_relevance_ce: bool,
}

impl SoftRiskVector {
    /// True if subword geometry or numeric order shows any perturbation that MUST strip Fast-Path
    /// eligibility and force Stage 2 Bidirectional Multilingual NLI verification.
    pub fn needs_structural_rerank(&self) -> bool {
        self.has_salient_perturbation
            || self.kendall_order_inversion >= 0.03
            || self.adj_order_break >= 0.15
            || self.numeric_order_risk > 0.0
    }

    /// True if Stage 2 NLI MUST be forced even when `bge-reranker` relevance is high
    /// (e.g. micro-perturbations, word-order swaps, or numeric-order swaps).
    pub fn requires_forced_nli(&self, raw_cosine: f64) -> bool {
        self.kendall_order_inversion >= 0.03
            || self.adj_order_break >= 0.15
            || self.numeric_order_risk > 0.0
            || (self.has_salient_perturbation
                && (self.sparse_rho_max >= 0.72 || raw_cosine >= 0.88))
    }

    /// Lower bound on fused risk assuming an ideal Stage 2 CE/NLI verdict (`ce_risk = 0.0`, `contra = 0.0`).
    pub fn min_possible_ce_risk(&self, weights: &RiskFusionWeights) -> f64 {
        let total_w = (weights.w_ce
            + weights.w_cosine
            + weights.w_salient * 0.5
            + weights.w_kendall
            + weights.w_numeric_order
            + weights.w_decay)
            .max(1e-6);
        let mut r = (weights.w_cosine * self.cosine_distance
            + (weights.w_salient * 0.5) * self.sparse_salient_diff
            + weights.w_kendall * self.kendall_order_inversion
            + weights.w_numeric_order * self.numeric_order_risk
            + weights.w_decay * self.temporal_decay_risk)
            / total_w;
        let raw_cos = (1.0 - self.cosine_distance).clamp(0.0, 1.0);
        if self.kendall_order_inversion >= 0.03 || (self.adj_order_break >= 0.15 && raw_cos >= 0.86)
        {
            let adj_w = if self.kendall_order_inversion >= 0.02 {
                0.45
            } else {
                0.25
            };
            let min_swap_risk = 1.35 * self.kendall_order_inversion + adj_w * self.adj_order_break;
            r = r.max(min_swap_risk);
        }
        r.clamp(0.0, 1.0)
    }

    /// Record Stage 2 Cross-Encoder + Bidirectional Multilingual NLI scores into this risk vector.
    pub fn apply_cross_encoder_score(
        &mut self,
        forward_entailment: f64,
        backward_entailment: f64,
        max_contradiction: f64,
        is_symmetric_relevance: bool,
    ) -> f64 {
        let bi = forward_entailment.min(backward_entailment).clamp(0.0, 1.0);
        self.cross_encoder_risk = Some((1.0 - bi).clamp(0.0, 1.0));
        self.is_symmetric_relevance_ce = is_symmetric_relevance;
        if self.nli_max_contradiction.is_none() {
            self.nli_max_contradiction = Some(max_contradiction.clamp(0.0, 1.0));
        }
        bi
    }

    /// Record explicit Stage 2 Bidirectional Multilingual NLI contradiction & entailment probabilities.
    pub fn apply_nli_verdict(&mut self, nli_contra_max: Option<f64>, nli_entail_min: Option<f64>) {
        if let Some(c) = nli_contra_max {
            self.nli_max_contradiction = Some(c.clamp(0.0, 1.0));
        }
        if let Some(e) = nli_entail_min {
            self.nli_min_entailment = Some(e.clamp(0.0, 1.0));
        }
    }

    /// Compute the calibrated fused risk score in `[0, 1]` fed to Online CRC (`R <= lambda_t`).
    pub fn fused_risk(&self, weights: &RiskFusionWeights) -> f64 {
        let fast_base = {
            let denom = (weights.w_cosine
                + weights.w_salient
                + weights.w_kendall
                + weights.w_numeric_order
                + weights.w_decay)
                .max(1e-6);
            let rho_risk = ((self.sparse_rho_max - 0.65).max(0.0) / 1.5).clamp(0.0, 1.0);
            let salient_term = (self.sparse_salient_diff * 0.65 + rho_risk * 0.35).clamp(0.0, 1.0);
            let raw = (weights.w_cosine * self.cosine_distance
                + weights.w_salient * salient_term
                + weights.w_kendall * self.kendall_order_inversion
                + weights.w_numeric_order * self.numeric_order_risk
                + weights.w_decay * self.temporal_decay_risk)
                / denom;
            // On fast-path without CE/NLI, protect against high-inversion or operand-order swaps.
            raw.max(self.kendall_order_inversion * 0.85)
                .max(self.numeric_order_risk * 0.75)
                .clamp(0.0, 1.0)
        };

        match self.cross_encoder_risk {
            Some(ce_risk) => {
                let total_w = (weights.w_ce
                    + weights.w_cosine
                    + weights.w_salient * 0.5
                    + weights.w_kendall
                    + weights.w_numeric_order
                    + weights.w_decay)
                    .max(1e-6);
                let mut r = (weights.w_ce * ce_risk
                    + weights.w_cosine * self.cosine_distance
                    + (weights.w_salient * 0.5) * self.sparse_salient_diff
                    + weights.w_kendall * self.kendall_order_inversion
                    + weights.w_numeric_order * self.numeric_order_risk
                    + weights.w_decay * self.temporal_decay_risk)
                    / total_w;

                // Blend continuous NLI contradiction & bidirectional entailment invariants.
                let contra_val = self.nli_max_contradiction.unwrap_or(0.0);
                if self.nli_max_contradiction.is_some() {
                    r += 0.35 * contra_val;
                    if contra_val >= 0.45 {
                        r = r.max(0.85);
                    }
                }
                if let Some(entail_min) = self.nli_min_entailment {
                    let non_entail = (1.0 - entail_min).clamp(0.0, 1.0);
                    let raw_cos = (1.0 - self.cosine_distance).clamp(0.0, 1.0);

                    // 1. Order-inversion / adjacency-break invariant (PAWS / PAWS-X role swaps):
                    //    bag-of-words retrieval CE is blind to permutations; require strong
                    //    bidirectional NLI entailment whenever order or local adjacency breaks.
                    if self.kendall_order_inversion >= 0.03
                        || (self.adj_order_break >= 0.15 && raw_cos >= 0.86)
                    {
                        let adj_w = if self.kendall_order_inversion >= 0.02 {
                            0.45
                        } else {
                            0.25
                        };
                        let swap_risk = 0.85 * non_entail
                            + 1.35 * self.kendall_order_inversion
                            + adj_w * self.adj_order_break
                            + 0.40 * contra_val;
                        r = r.max(swap_risk);
                    }

                    // 2. High-overlap two-sided salient substitution invariant (e.g. entity/clause
                    //    swap where both queries carry distinct high-salience tokens):
                    //    one-sided style suffixes have sparse_rho_bi_min == 0 and adj_order_break == 0.
                    if self.sparse_rho_bi_min >= 0.65
                        && self.sparse_overlap >= 0.58
                        && raw_cos >= 0.88
                        && (entail_min < 0.40 || contra_val >= 0.15)
                    {
                        r = r.max(0.80 * non_entail + 0.40 * contra_val);
                    } else if self.has_salient_perturbation
                        && self.sparse_rho_max >= 1.0
                        && entail_min < 0.25
                    {
                        r += 0.38 * non_entail;
                    }
                }
                if self.nli_min_entailment.is_none() {
                    let containment_asym = (self.uncovered_mass_a - self.uncovered_mass_b).max(0.0);
                    let novel_info_risk = if self.uncovered_mass_a >= 0.45
                        && self.cosine_distance >= 0.10
                    {
                        (0.65 * self.uncovered_mass_a + 1.10 * self.cosine_distance).clamp(0.0, 1.0)
                    } else if containment_asym >= 0.35 && self.cosine_distance >= 0.11 {
                        (0.60 * containment_asym + 1.05 * self.cosine_distance).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    r = r.max(novel_info_risk);
                }
                if self.numeric_order_risk > 0.0 {
                    r = r.max(0.65);
                }
                r.clamp(0.0, 1.0)
            }
            None => fast_base,
        }
    }
}

/// Compute the zero-lexicon Stage 1 Soft Risk Vector from two `SymbolicFingerprint`s.
pub fn compute_soft_risk_vector(
    a: &SymbolicFingerprint,
    b: &SymbolicFingerprint,
    raw_cosine: f64,
    decay_weight: f64,
) -> SoftRiskVector {
    let diff = compute_sparse_salient_diff(&a.sparse_tokens, &b.sparse_tokens);
    let kendall = compute_weighted_kendall_tau_inversion(&a.sparse_tokens, &b.sparse_tokens, 48);
    let adj_order_break = compute_subword_adjacency_break(&a.sparse_tokens, &b.sparse_tokens);
    let numeric_order_risk = if !a.ordered_numbers.is_empty()
        && a.numbers == b.numbers
        && a.ordered_numbers != b.ordered_numbers
    {
        1.0
    } else {
        0.0
    };
    SoftRiskVector {
        cosine_distance: (1.0 - raw_cosine).clamp(0.0, 1.0),
        sparse_salient_diff: diff.salient_diff,
        sparse_rho_max: diff.rho_max,
        sparse_rho_bi_min: diff.rho_bi_min,
        sparse_overlap: diff.overlap,
        kendall_order_inversion: kendall,
        adj_order_break,
        numeric_order_risk,
        temporal_decay_risk: (1.0 - decay_weight).clamp(0.0, 1.0),
        cross_encoder_risk: None,
        nli_max_contradiction: None,
        nli_min_entailment: None,
        has_salient_perturbation: diff.has_salient_perturbation,
        uncovered_mass_a: diff.uncovered_mass_a,
        uncovered_mass_b: diff.uncovered_mass_b,
        is_symmetric_relevance_ce: false,
    }
}

/// Compatibility summary verdict for single-call symbolic checks and unit tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolicGuardVerdict {
    pub equivalent: bool,
    pub hard_veto: HardVetoReason,
    pub soft_risk: SoftRiskVector,
    pub fused_risk: f64,
}

/// Evaluate pure-math Stage 1 equivalence between two fingerprints.
pub fn verify_symbolic_equivalence(
    a: &SymbolicFingerprint,
    b: &SymbolicFingerprint,
) -> SymbolicGuardVerdict {
    let hard_veto = evaluate_hard_vetoes(a, b);
    let soft_risk = compute_soft_risk_vector(a, b, 1.0, 1.0);
    let fused_risk = if hard_veto.is_vetoed() {
        1.0
    } else {
        soft_risk.fused_risk(&RiskFusionWeights::default())
    };
    SymbolicGuardVerdict {
        equivalent: !hard_veto.is_vetoed() && fused_risk < 0.35,
        hard_veto,
        soft_risk,
        fused_risk,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_veto_catches_numeric_and_operator_mismatch_without_lexicons() {
        let f1 = extract_symbolic_fingerprint("Kubernetes pod exited with code 137");
        let f2 = extract_symbolic_fingerprint("Kubernetes pod exited with code 1");
        assert_eq!(
            evaluate_hard_vetoes(&f1, &f2),
            HardVetoReason::NumericMismatch
        );

        let o1 = extract_symbolic_fingerprint("amount > 1000");
        let o2 = extract_symbolic_fingerprint("amount < 1000");
        assert_eq!(
            evaluate_hard_vetoes(&o1, &o2),
            HardVetoReason::NumericMismatch
        );

        let eq1 = extract_symbolic_fingerprint("amount >= 1,000.00");
        let eq2 = extract_symbolic_fingerprint("amount >= 1000");
        assert_eq!(evaluate_hard_vetoes(&eq1, &eq2), HardVetoReason::None);
    }

    #[test]
    fn micro_perturbation_and_swap_strip_fast_path_and_require_nli() {
        let f1 = extract_symbolic_fingerprint("10 - 3 = ?");
        let f2 = extract_symbolic_fingerprint("3 - 10 = ?");
        assert_eq!(evaluate_hard_vetoes(&f1, &f2), HardVetoReason::None);
        let sr = compute_soft_risk_vector(&f1, &f2, 0.99, 1.0);
        assert!(sr.numeric_order_risk > 0.5);
        assert!(sr.needs_structural_rerank());
        assert!(sr.requires_forced_nli(0.99));

        let a = extract_symbolic_fingerprint("Flights from New York to Florida");
        let b = extract_symbolic_fingerprint("Flights from Florida to New York");
        let sr_swap = compute_soft_risk_vector(&a, &b, 0.98, 1.0);
        assert!(sr_swap.kendall_order_inversion > 0.25);
        assert!(sr_swap.needs_structural_rerank());
    }

    #[test]
    fn write_admission_guard_uses_protocol_and_latent_probe_zero_templates() {
        let cfg = EdkvmConfig::default();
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
            WriteAdmissionGuard::evaluate_with_probe(
                "Some refusal response",
                Some("stop"),
                false,
                false,
                true,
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
                "Email user@example.com for details.",
                Some("stop"),
                false,
                false,
                &cfg
            ),
            WriteAdmissionVerdict::Rejected(L2WriteRejectionReason::ContainsPii)
        );
    }

    #[test]
    fn asymmetric_superset_containment_blocks_relevance_ce_false_hit() {
        let weights = RiskFusionWeights::default();

        let mut compound = SoftRiskVector {
            cosine_distance: 0.1978,
            sparse_salient_diff: 0.552,
            uncovered_mass_a: 0.57,
            uncovered_mass_b: 0.0,
            ..Default::default()
        };
        compound.apply_cross_encoder_score(0.9989, 0.9963, 0.0037, true);
        let compound_risk = compound.fused_risk(&weights);
        assert!(
            compound_risk > 0.50,
            "compound superset query should be rejected (got risk={compound_risk})"
        );

        let mut paraphrase = SoftRiskVector {
            cosine_distance: 0.047,
            sparse_salient_diff: 0.434,
            uncovered_mass_a: 0.30,
            uncovered_mass_b: 0.27,
            ..Default::default()
        };
        paraphrase.apply_cross_encoder_score(0.9996, 0.9996, 0.0004, true);
        let paraphrase_risk = paraphrase.fused_risk(&weights);
        assert!(
            paraphrase_risk < 0.22,
            "true paraphrase should remain hit (got risk={paraphrase_risk})"
        );

        let mut polite_paraphrase = SoftRiskVector {
            cosine_distance: 0.083,
            sparse_salient_diff: 0.389,
            uncovered_mass_a: 0.41,
            uncovered_mass_b: 0.0,
            ..Default::default()
        };
        polite_paraphrase.apply_cross_encoder_score(0.9995, 0.9995, 0.0005, true);
        let polite_risk = polite_paraphrase.fused_risk(&weights);
        assert!(
            polite_risk < 0.22,
            "polite paraphrase should remain hit (got risk={polite_risk})"
        );
    }

    #[test]
    fn trajectory_key_tool_id_rebind_and_canonical_json_work() {
        let msgs_a = vec![
            serde_json::json!({ "role": "user", "content": "check weather" }),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_ephemeral_111",
                    "type": "function",
                    "function": { "name": "weather", "arguments": "{\"city\":\"Shanghai\",\"unit\":\"C\"}" }
                }]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_ephemeral_111",
                "content": "22C sunny"
            }),
        ];
        let msgs_b = vec![
            serde_json::json!({ "role": "user", "content": "check weather" }),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_ephemeral_999",
                    "type": "function",
                    "function": { "name": "weather", "arguments": "{\"unit\": \"C\", \"city\": \"Shanghai\"}" }
                }]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_ephemeral_999",
                "content": "22C sunny"
            }),
        ];
        let mut msgs_diff = msgs_b.clone();
        msgs_diff[2] = serde_json::json!({
            "role": "tool",
            "tool_call_id": "call_ephemeral_999",
            "content": "14C heavy rain"
        });

        let ka = compute_canonical_trajectory_key(&msgs_a, Some("tools_abc"), "sys_1");
        let kb = compute_canonical_trajectory_key(&msgs_b, Some("tools_abc"), "sys_1");
        let kc = compute_canonical_trajectory_key(&msgs_diff, Some("tools_abc"), "sys_1");
        assert_eq!(
            ka, kb,
            "ephemeral tool call IDs and JSON whitespace must not alter key"
        );
        assert_ne!(
            ka, kc,
            "changed tool observation must produce distinct trajectory key"
        );

        let rebound = rebind_fresh_tool_call_ids(
            &[serde_json::json!({"id": "call_old", "function": {"name": "f", "arguments": "{}"}})],
            4242,
        );
        assert_eq!(rebound[0]["id"], "call_edkvm_4242_0");
        assert_eq!(rebound[0]["type"], "function");
    }
}
