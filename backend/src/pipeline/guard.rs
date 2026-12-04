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
    pub has_tools: bool,
    pub has_tool_messages: bool,
    pub multi_turn_context: Option<String>,
}

impl Default for RequestScope {
    fn default() -> Self {
        Self {
            tenant_id: "public".to_string(),
            user_id: "default".to_string(),
            system_fingerprint: "default".to_string(),
            has_tools: false,
            has_tool_messages: false,
            multi_turn_context: None,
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

    /// Compute the isolated namespace key enforcing tenant, user, and system prompt boundaries.
    pub fn namespace_key(&self, strict_isolation: bool) -> String {
        if !strict_isolation {
            return "public::default".to_string();
        }
        if self.system_fingerprint == "default" {
            format!("{}::{}", self.tenant_id, self.user_id)
        } else {
            format!(
                "{}::{}::{}",
                self.tenant_id, self.user_id, self.system_fingerprint
            )
        }
    }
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
        if scope.has_tools || scope.has_tool_messages {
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
}
