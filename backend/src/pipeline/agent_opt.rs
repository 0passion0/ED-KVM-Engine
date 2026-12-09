//! Agent Deep Cost Reduction & Tool-Level Reuse Kernel (Zero-Lexicon Structural Engine).
//!
//! Provides four pure-structural capabilities for multi-turn Tool-Calling Agents:
//! 1. **Canonical Tool-Argument & Observation Normalization**: Key-order and whitespace invariant
//!    canonicalization for JSON tool call arguments and JSON-encoded `role: "tool"` results.
//! 2. **Passive Tool-Observation Extraction**: Extracts completed `(tool_name, canonical_args -> result)`
//!    pairs from standard OpenAI multi-turn `assistant(tool_calls) -> tool(tool_call_id)` trajectories.
//! 3. **Cross-Context Suffix Tool-Loop Synthesis Keying**: Computes deterministic keys over the
//!    trailing `(last_user_turn + assistant.tool_calls + role:tool observations)` suffix so identical
//!    tool-synthesis loops reuse cached responses even when earlier outer conversation turns differ.
//! 4. **Prefix-Safe Multi-Turn Context Compaction**: Compacts oversized or duplicate historical
//!    `role: "tool"` observations and verbose older assistant turns on cache miss while keeping
//!    `system`/`developer` prefixes (upstream KV cache warmth) and the recent message window
//!    (including atomic `assistant(tool_calls) -> tool` groups) 100% verbatim.

use crate::adapters::oracle::estimate_tokens;
use crate::domain::EdkvmConfig;
use crate::pipeline::guard::{canonical_json_string, canonicalize_json_value, sha256_hex};
use crate::ports::UpstreamChatContext;
use std::collections::{BTreeMap, HashMap};

/// Completed `(tool_name, canonical_args -> result_content)` observation passively extracted from
/// an OpenAI multi-turn Agent trajectory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedToolObservation {
    pub tool_name: String,
    pub canonical_args: String,
    pub result_content: String,
}

/// Output of prefix-safe multi-turn Agent context compaction.
#[derive(Debug, Clone)]
pub struct ContextCompactionResult {
    pub compacted: UpstreamChatContext,
    pub tokens_saved: usize,
    pub compacted_tool_messages: usize,
    pub deduplicated_tool_messages: usize,
    pub compacted_assistant_messages: usize,
}

/// Canonicalize raw JSON tool call arguments (string or JSON value) so reordered object keys and
/// incidental whitespace map to identical deterministic strings.
pub fn canonicalize_tool_arguments(raw_args: &str) -> String {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
        canonical_json_string(&parsed)
    } else {
        trimmed.to_string()
    }
}

/// Canonicalize a JSON argument value (either string-encoded JSON or a structured JSON value).
pub fn canonicalize_tool_arguments_value(val: &serde_json::Value) -> String {
    if let Some(s) = val.as_str() {
        canonicalize_tool_arguments(s)
    } else if val.is_null() {
        "{}".to_string()
    } else {
        canonical_json_string(val)
    }
}

/// Canonicalize message content, parsing JSON-encoded strings for `role: "tool"` payloads so
/// key-order variations in tool outputs hash identically.
pub fn canonicalize_tool_content_value(
    role: &str,
    content: &serde_json::Value,
) -> serde_json::Value {
    if role.eq_ignore_ascii_case("tool") {
        if let Some(s) = content.as_str() {
            let trimmed = s.trim();
            if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    return canonicalize_json_value(&parsed);
                }
            }
            return serde_json::Value::String(trimmed.to_string());
        }
    }
    canonicalize_json_value(content)
}

/// Enforce operator-configured `cache_tool_allowlist` / `cache_tool_denylist` for a single tool name.
pub fn is_single_tool_name_permitted(tool_name: &str, config: &EdkvmConfig) -> bool {
    let norm = tool_name.trim();
    if norm.is_empty() {
        return false;
    }
    if config
        .cache_tool_denylist
        .iter()
        .any(|d| d.trim().eq_ignore_ascii_case(norm))
    {
        return false;
    }
    if !config.cache_tool_allowlist.is_empty()
        && !config
            .cache_tool_allowlist
            .iter()
            .any(|a| a.trim().eq_ignore_ascii_case(norm))
    {
        return false;
    }
    true
}

/// Compute a deterministic SHA-256 cache key and canonical arguments string for a tool invocation.
pub fn compute_tool_result_cache_key(tool_name: &str, raw_arguments: &str) -> (String, String) {
    let norm_name = tool_name.trim().to_ascii_lowercase();
    let canonical_args = canonicalize_tool_arguments(raw_arguments);
    let mut material = String::with_capacity(norm_name.len() + 1 + canonical_args.len());
    material.push_str(&norm_name);
    material.push('\x1f');
    material.push_str(&canonical_args);
    let digest = sha256_hex(material.as_bytes());
    (format!("tcall_{}", &digest[..32]), canonical_args)
}

/// Passively extract completed `(tool_name, canonical_args -> result_content)` pairs from an OpenAI
/// multi-turn conversation history. Deduplicates repeated identical calls within the same thread
/// by retaining the latest observation.
pub fn extract_completed_tool_observations(
    messages: &[serde_json::Value],
) -> Vec<CompletedToolObservation> {
    let mut call_registry: HashMap<String, (String, String)> = HashMap::new();
    let mut last_single_call: Option<(String, String)> = None;
    let mut deduped: BTreeMap<(String, String), String> = BTreeMap::new();

    for msg in messages {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if role.eq_ignore_ascii_case("assistant") {
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                let mut batch_calls: Vec<(String, String)> = Vec::with_capacity(tcs.len());
                for tc in tcs {
                    let fname = tc
                        .pointer("/function/name")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .unwrap_or("");
                    if fname.is_empty() {
                        continue;
                    }
                    let canonical_args = tc
                        .pointer("/function/arguments")
                        .map(canonicalize_tool_arguments_value)
                        .unwrap_or_else(|| "{}".to_string());
                    if let Some(call_id) = tc
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        call_registry.insert(
                            call_id.to_string(),
                            (fname.to_string(), canonical_args.clone()),
                        );
                    }
                    batch_calls.push((fname.to_string(), canonical_args));
                }
                last_single_call = if batch_calls.len() == 1 {
                    batch_calls.into_iter().next()
                } else {
                    None
                };
            }
        } else if role.eq_ignore_ascii_case("tool") {
            let content = extract_text_content(msg.get("content"));
            let trimmed = content.trim();
            if trimmed.is_empty() {
                continue;
            }
            let call_id = msg
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let matched = call_id
                .and_then(|id| call_registry.get(id).cloned())
                .or_else(|| {
                    let msg_name = msg
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    match (msg_name, last_single_call.as_ref()) {
                        (Some(nm), Some((cn, ca))) if nm.eq_ignore_ascii_case(cn) => {
                            Some((cn.clone(), ca.clone()))
                        }
                        (None, Some(pair)) => Some(pair.clone()),
                        _ => None,
                    }
                });
            if let Some((tool_name, canonical_args)) = matched {
                deduped.insert((tool_name, canonical_args), trimmed.to_string());
            }
        }
    }

    deduped
        .into_iter()
        .map(
            |((tool_name, canonical_args), result_content)| CompletedToolObservation {
                tool_name,
                canonical_args,
                result_content,
            },
        )
        .collect()
}

/// Compute a deterministic Tier-1.5 Suffix Tool-Loop Synthesis key covering only the trailing
/// `(last_user_turn + subsequent assistant tool_calls + role:tool observations)` exchange.
///
/// Returns `Some((suffix_key, invoked_tool_names))` when:
/// - There is a trailing `user` message followed by at least one `assistant` with `tool_calls`
///   and at least one `role: "tool"` observation message.
/// - Every ephemeral `id` / `tool_call_id` is stripped, JSON arguments are canonicalized, and
///   JSON-encoded `role: "tool"` results are canonicalized.
pub fn compute_suffix_tool_loop_key(
    messages: &[serde_json::Value],
    tools_fp: Option<&str>,
    sys_fp: &str,
) -> Option<(String, Vec<String>)> {
    let last_user_idx = messages.iter().rposition(|m| {
        m.get("role")
            .and_then(|v| v.as_str())
            .is_some_and(|r| r.trim().eq_ignore_ascii_case("user"))
    })?;
    let suffix = &messages[last_user_idx..];
    if suffix.len() < 3 {
        return None;
    }

    let mut has_assistant_tool_call = false;
    let mut has_tool_observation = false;
    let mut invoked_tools: Vec<String> = Vec::new();
    let mut normalized_suffix: Vec<serde_json::Value> = Vec::with_capacity(suffix.len());

    for msg in suffix {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        let name = msg
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if role.eq_ignore_ascii_case("tool") {
            has_tool_observation = true;
        }
        let content = msg
            .get("content")
            .map(|c| canonicalize_tool_content_value(role, c))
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
                            .map(str::trim)
                            .unwrap_or("");
                        if !fname.is_empty() {
                            has_assistant_tool_call = true;
                            invoked_tools.push(fname.to_string());
                        }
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

        normalized_suffix.push(serde_json::json!({
            "role": role,
            "name": name,
            "content": content,
            "tool_calls": tool_calls
        }));
    }

    if !has_assistant_tool_call || !has_tool_observation {
        return None;
    }

    let payload = serde_json::json!({
        "sys": sys_fp,
        "tools": tools_fp.unwrap_or("none"),
        "suffix": normalized_suffix
    });
    let canon = canonical_json_string(&payload);
    let digest = sha256_hex(canon.as_bytes());
    Some((format!("tsuf_{}", &digest[..32]), invoked_tools))
}

/// Prefix-safe multi-turn Agent context compaction for cache misses.
///
/// Guarantees:
/// 1. Leading `system` / `developer` messages are preserved byte-for-byte (upstream KV cache prefix).
/// 2. The trailing `keep_recent` messages are preserved verbatim, automatically expanding backward
///    so an `assistant(tool_calls) -> tool(...)` group is NEVER split across the boundary.
/// 3. Older duplicate `role: "tool"` payloads are deduplicated to compact references.
/// 4. Oversized older `role: "tool"` payloads and verbose older `role: "assistant"` text responses
///    are deterministically compacted into structural digests preserving JSON keys / array lengths
///    and head/tail slices.
/// 5. Returns `None` unless net token savings reach at least 64 tokens.
pub fn compact_upstream_context_if_needed(
    ctx: &UpstreamChatContext,
    config: &EdkvmConfig,
) -> Option<ContextCompactionResult> {
    if !config.enable_agent_context_compaction {
        return None;
    }
    let keep_recent = config.agent_compaction_keep_recent_messages.max(2);
    if ctx.messages.len() <= keep_recent + 1 {
        return None;
    }

    // 1. Preserve leading system/developer prefix verbatim.
    let mut prefix_end = 0usize;
    while prefix_end < ctx.messages.len() {
        let role = ctx.messages[prefix_end]
            .get("role")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer") {
            prefix_end += 1;
        } else {
            break;
        }
    }

    // 2. Compute safe recent-window boundary without splitting `assistant(tool_calls) -> tool`.
    let mut recent_start = ctx
        .messages
        .len()
        .saturating_sub(keep_recent)
        .max(prefix_end);
    while recent_start > prefix_end {
        let role = ctx.messages[recent_start]
            .get("role")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if role.eq_ignore_ascii_case("tool") {
            recent_start -= 1;
        } else {
            break;
        }
    }
    if recent_start <= prefix_end {
        return None;
    }

    let tool_max_chars = config.agent_compaction_tool_max_chars.max(200);
    let assistant_max_chars = config.agent_compaction_assistant_max_chars.max(400);

    // 3. Identify latest occurrence of each large tool observation hash across the whole thread
    //    so earlier identical tool payloads in `prefix_end..recent_start` can be safely deduplicated.
    let mut latest_tool_occ: HashMap<String, (usize, String)> = HashMap::new();
    for (idx, msg) in ctx.messages.iter().enumerate().skip(prefix_end) {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if !role.eq_ignore_ascii_case("tool") {
            continue;
        }
        let Some(raw) = msg.get("content").and_then(|v| v.as_str()) else {
            continue;
        };
        if raw.chars().count() < 120 {
            continue;
        }
        let canon =
            canonicalize_tool_content_value("tool", &serde_json::Value::String(raw.to_string()));
        let digest = sha256_hex(canonical_json_string(&canon).as_bytes());
        let call_id = msg
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("later_turn")
            .to_string();
        latest_tool_occ.insert(digest, (idx, call_id));
    }

    // 4. Compact only messages inside `prefix_end..recent_start`.
    let mut new_messages = ctx.messages.clone();
    let mut orig_window_tokens = 0usize;
    let mut new_window_tokens = 0usize;
    let mut compacted_tool_messages = 0usize;
    let mut deduplicated_tool_messages = 0usize;
    let mut compacted_assistant_messages = 0usize;

    for (idx, msg) in new_messages
        .iter_mut()
        .enumerate()
        .take(recent_start)
        .skip(prefix_end)
    {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let Some(raw) = msg
            .get("content")
            .and_then(|v| v.as_str())
            .map(str::to_string)
        else {
            continue;
        };
        let orig_chars = raw.chars().count();
        let orig_toks = estimate_payload_tokens(&raw);
        orig_window_tokens += orig_toks;

        if role.eq_ignore_ascii_case("tool") {
            let canon =
                canonicalize_tool_content_value("tool", &serde_json::Value::String(raw.clone()));
            let digest = sha256_hex(canonical_json_string(&canon).as_bytes());
            if orig_chars >= 120 {
                if let Some((latest_idx, ref latest_call_id)) = latest_tool_occ.get(&digest) {
                    if *latest_idx > idx {
                        let marker = format!(
                            "[ED-KVM compacted duplicate tool observation: {} chars, sha256={}, identical to later tool_call_id={}]",
                            orig_chars,
                            &digest[..12],
                            latest_call_id
                        );
                        if marker.chars().count() < orig_chars {
                            let new_toks = estimate_payload_tokens(&marker);
                            new_window_tokens += new_toks;
                            if let Some(obj) = msg.as_object_mut() {
                                obj.insert(
                                    "content".to_string(),
                                    serde_json::Value::String(marker),
                                );
                            }
                            deduplicated_tool_messages += 1;
                            continue;
                        }
                    }
                }
            }
            if orig_chars > tool_max_chars {
                let digest_text = compact_tool_payload_text(&raw, tool_max_chars, &digest[..12]);
                if digest_text.chars().count() < orig_chars {
                    new_window_tokens += estimate_payload_tokens(&digest_text);
                    if let Some(obj) = msg.as_object_mut() {
                        obj.insert(
                            "content".to_string(),
                            serde_json::Value::String(digest_text),
                        );
                    }
                    compacted_tool_messages += 1;
                    continue;
                }
            }
        } else if role.eq_ignore_ascii_case("assistant") {
            let has_tool_calls = msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty());
            if !has_tool_calls && orig_chars > assistant_max_chars {
                let compact_text = compact_plain_text(&raw, assistant_max_chars, "assistant");
                if compact_text.chars().count() < orig_chars {
                    new_window_tokens += estimate_payload_tokens(&compact_text);
                    if let Some(obj) = msg.as_object_mut() {
                        obj.insert(
                            "content".to_string(),
                            serde_json::Value::String(compact_text),
                        );
                    }
                    compacted_assistant_messages += 1;
                    continue;
                }
            }
        }
        new_window_tokens += orig_toks;
    }

    let tokens_saved = orig_window_tokens.saturating_sub(new_window_tokens);
    if tokens_saved < 64
        || (compacted_tool_messages == 0
            && deduplicated_tool_messages == 0
            && compacted_assistant_messages == 0)
    {
        return None;
    }

    let mut compacted = ctx.clone();
    compacted.messages = new_messages;
    Some(ContextCompactionResult {
        compacted,
        tokens_saved,
        compacted_tool_messages,
        deduplicated_tool_messages,
        compacted_assistant_messages,
    })
}

/// BPE-aware token estimate that accurately accounts for minified JSON/code payloads without spaces.
fn estimate_payload_tokens(text: &str) -> usize {
    let char_floor = text.chars().count().div_ceil(4);
    estimate_tokens(text).max(char_floor)
}

fn compact_tool_payload_text(raw: &str, max_chars: usize, hash12: &str) -> String {
    let trimmed = raw.trim();
    let orig_chars = trimmed.chars().count();
    let mut header = String::new();
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
        match parsed {
            serde_json::Value::Object(map) => {
                let key_count = map.len();
                let mut key_notes: Vec<String> = Vec::with_capacity(key_count.min(12));
                for (k, v) in map.iter().take(12) {
                    match v {
                        serde_json::Value::Array(arr) => {
                            key_notes.push(format!("{k}[len={}]", arr.len()));
                        }
                        serde_json::Value::Object(sub) => {
                            key_notes.push(format!("{k}{{keys={}}}", sub.len()));
                        }
                        _ => key_notes.push(k.clone()),
                    }
                }
                let more = if key_count > 12 { ", ..." } else { "" };
                header = format!(
                    "[ED-KVM tool json digest: keys={} ({}{}), orig_chars={}, sha256={}]\n",
                    key_count,
                    key_notes.join(", "),
                    more,
                    orig_chars,
                    hash12
                );
            }
            serde_json::Value::Array(arr) => {
                header = format!(
                    "[ED-KVM tool json array digest: items={}, orig_chars={}, sha256={}]\n",
                    arr.len(),
                    orig_chars,
                    hash12
                );
            }
            _ => {}
        }
    }
    let body_budget = max_chars.saturating_sub(header.chars().count()).max(160);
    let body = compact_plain_text(trimmed, body_budget, "tool");
    format!("{header}{body}")
}

fn compact_plain_text(text: &str, max_chars: usize, role_tag: &str) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let marker_reserve = 72usize;
    let slice_budget = max_chars.saturating_sub(marker_reserve).max(120);
    let head_len = (slice_budget * 65) / 100;
    let tail_len = slice_budget.saturating_sub(head_len);
    let omitted = total.saturating_sub(head_len + tail_len);
    let head = take_prefix_chars(text, head_len);
    let tail = take_suffix_chars(text, tail_len);
    format!("{head}\n...[ED-KVM compacted {role_tag} omitted {omitted} chars]...\n{tail}")
}

fn take_prefix_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

fn take_suffix_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if max_chars >= total {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((byte_idx, _)) => &s[byte_idx..],
        None => "",
    }
}

fn extract_text_content(val: Option<&serde_json::Value>) -> String {
    match val {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(|v| v.as_str())
                    .or_else(|| p.as_str())
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) if !other.is_null() => canonical_json_string(other),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_tool_arguments_are_key_order_and_whitespace_invariant() {
        let (k1, a1) = compute_tool_result_cache_key(
            "Get_Service_Topology",
            r#"{ "region": "us-east-1", "env": "prod", "filters": {"z": 2, "a": 1} }"#,
        );
        let (k2, a2) = compute_tool_result_cache_key(
            "get_service_topology",
            r#"{"filters":{"a":1,"z":2},"env":"prod","region":"us-east-1"}"#,
        );
        assert_eq!(k1, k2);
        assert_eq!(a1, a2);
        assert!(k1.starts_with("tcall_"));
    }

    #[test]
    fn passive_extractor_pairs_parallel_and_sequential_tool_observations() {
        let messages = vec![
            serde_json::json!({"role": "user", "content": "Check topology and latency"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_topology", "arguments": "{\"b\":2,\"a\":1}"}
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "get_latency", "arguments": "{\"service\":\"payments\"}"}
                    }
                ]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_2",
                "content": "{\"p99_ms\":42}"
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "{\"nodes\":[\"api\",\"db\"]}"
            }),
        ];
        let obs = extract_completed_tool_observations(&messages);
        assert_eq!(obs.len(), 2);
        let topo = obs.iter().find(|o| o.tool_name == "get_topology").unwrap();
        assert_eq!(topo.canonical_args, "{\"a\":1,\"b\":2}");
        assert_eq!(topo.result_content, "{\"nodes\":[\"api\",\"db\"]}");
    }

    #[test]
    fn suffix_tool_loop_key_matches_across_different_outer_histories() {
        let msgs_a = vec![
            serde_json::json!({"role": "system", "content": "You are an SRE agent."}),
            serde_json::json!({"role": "user", "content": "Prior question A"}),
            serde_json::json!({"role": "assistant", "content": "Prior answer A"}),
            serde_json::json!({"role": "user", "content": "Inspect payment SLO"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_a_1",
                    "type": "function",
                    "function": {"name": "lookup_slo", "arguments": "{\"service\":\"payments\",\"window\":\"7d\"}"}
                }]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_a_1",
                "content": "{\"availability\":99.98,\"error_budget_remaining\":0.74}"
            }),
        ];

        let msgs_b = vec![
            serde_json::json!({"role": "system", "content": "You are an SRE agent."}),
            serde_json::json!({"role": "user", "content": "Completely unrelated earlier turn X"}),
            serde_json::json!({"role": "assistant", "content": "Unrelated earlier reply X"}),
            serde_json::json!({"role": "user", "content": "Another unrelated turn Y"}),
            serde_json::json!({"role": "assistant", "content": "Unrelated reply Y"}),
            serde_json::json!({"role": "user", "content": "Inspect payment SLO"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_b_999",
                    "type": "function",
                    "function": {"name": "lookup_slo", "arguments": "{ \"window\": \"7d\", \"service\": \"payments\" }"}
                }]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_b_999",
                "content": "{ \"error_budget_remaining\": 0.74, \"availability\": 99.98 }"
            }),
        ];

        let (ka, tools_a) = compute_suffix_tool_loop_key(&msgs_a, Some("fp1"), "sys1").unwrap();
        let (kb, tools_b) = compute_suffix_tool_loop_key(&msgs_b, Some("fp1"), "sys1").unwrap();
        assert_eq!(ka, kb);
        assert_eq!(tools_a, vec!["lookup_slo"]);
        assert_eq!(tools_b, vec!["lookup_slo"]);
    }

    #[test]
    fn context_compactor_preserves_prefix_and_recent_tool_pairs_while_saving_tokens() {
        let large_tool_payload = serde_json::json!({
            "service": "checkout",
            "region": "us-east-1",
            "instances": (0..80).map(|i| format!("pod-checkout-{i:03}-healthy-zone-a")).collect::<Vec<_>>(),
            "metrics": {"p50": 12.4, "p99": 48.9, "qps": 1450}
        })
        .to_string();

        let sys_msg =
            serde_json::json!({"role": "system", "content": "Strict SRE instructions v1"});
        let messages = vec![
            sys_msg.clone(),
            // Turn 1 (old, will be deduplicated because Turn 2 has identical tool output)
            serde_json::json!({"role": "user", "content": "Fetch checkout pods first time"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_pods", "arguments": "{\"svc\":\"checkout\"}"}}]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "c1", "content": large_tool_payload.clone()}),
            serde_json::json!({"role": "assistant", "content": "Checked 80 pods."}),
            // Turn 2 (old, will be compacted as structural JSON digest)
            serde_json::json!({"role": "user", "content": "Fetch checkout pods again"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "list_pods", "arguments": "{\"svc\":\"checkout\"}"}}]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "c2", "content": large_tool_payload.clone()}),
            serde_json::json!({"role": "assistant", "content": "Still 80 pods healthy."}),
            // Recent turns (must stay 100% verbatim including assistant(tool_calls) -> tool pair)
            serde_json::json!({"role": "user", "content": "Now inspect billing latency"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "get_latency", "arguments": "{\"svc\":\"billing\"}"}}]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "c3", "content": "{\"p99\":120}"}),
        ];

        let ctx = UpstreamChatContext {
            model: Some("gpt-4o".to_string()),
            messages: messages.clone(),
            temperature: Some(0.0),
            ..Default::default()
        };
        let cfg = EdkvmConfig {
            enable_agent_context_compaction: true,
            agent_compaction_keep_recent_messages: 4,
            agent_compaction_tool_max_chars: 400,
            ..Default::default()
        };

        let res = compact_upstream_context_if_needed(&ctx, &cfg).expect("expected compaction");
        assert!(res.tokens_saved > 500, "saved={}", res.tokens_saved);
        assert_eq!(res.deduplicated_tool_messages, 1);
        assert_eq!(res.compacted_tool_messages, 1);
        // System prefix untouched
        assert_eq!(res.compacted.messages[0], sys_msg);
        // Recent tool call + tool observation untouched
        assert_eq!(
            res.compacted.messages[messages.len() - 2],
            messages[messages.len() - 2]
        );
        assert_eq!(
            res.compacted.messages[messages.len() - 1],
            messages[messages.len() - 1]
        );
        // Duplicate marker references c2
        let dedup_text = res.compacted.messages[3]["content"].as_str().unwrap();
        assert!(dedup_text.contains("duplicate tool observation"));
        assert!(dedup_text.contains("tool_call_id=c2"));
        // Digested JSON retains structural key summary
        let digest_text = res.compacted.messages[7]["content"].as_str().unwrap();
        assert!(digest_text.contains("ED-KVM tool json digest"));
        assert!(digest_text.contains("instances[len=80]"));
    }
}
