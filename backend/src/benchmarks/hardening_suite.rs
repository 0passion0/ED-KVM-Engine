//! Production Security Isolation & Agent Hardening Verification Suite.
//!
//! Uses fresh, purpose-built test scenarios to concretely verify all 5 hardening
//! upgrades against live `EdkvmEngine` instances:
//!   1. Multi-Tenant / User / System-Prompt Namespace Isolation
//!   2. Bidirectional PII, Password, API Key & Secret Guard (Request + Upstream Response)
//!   3. Agent Tool-Loop Bypass, `tool_calls` Passthrough & Multi-Turn Context Binding
//!   4. Volatile Real-Time & Side-Effect Intent Bypass
//!   5. Multi-Numeric Threshold Rewrite Safety Guard

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use serde::Serialize;
use serde_json::json;

use crate::adapters::{AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer};
use crate::domain::{
    current_epoch_ms, round_n, BypassReason, EdkvmConfig, EdkvmResult, OracleProvider, RouteTier,
    SlotValue,
};
use crate::pipeline::{EdkvmEngine, ProcessQueryOptions, RequestScope};
use crate::ports::{OraclePort, OracleResult, OracleRuntimeConfig, UpstreamChatContext};

/// Hardening test category corresponding to one specific architectural optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HardeningDimension {
    TenantIsolation,
    PiiSecretGuard,
    AgentToolContext,
    VolatileIntent,
    MultiNumericGuard,
}

impl HardeningDimension {
    pub const ALL: [Self; 5] = [
        Self::TenantIsolation,
        Self::PiiSecretGuard,
        Self::AgentToolContext,
        Self::VolatileIntent,
        Self::MultiNumericGuard,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::TenantIsolation => "多租户/用户/System 隔离",
            Self::PiiSecretGuard => "双向 PII 与密钥防泄漏",
            Self::AgentToolContext => "Agent 工具链与多轮上下文",
            Self::VolatileIntent => "实时态与副作用直通",
            Self::MultiNumericGuard => "多数值阈值防错改守卫",
        }
    }
}

/// Detailed execution record for a single hardening test case.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HardeningCaseResult {
    pub id: String,
    pub dimension: HardeningDimension,
    pub title: String,
    pub query: String,
    pub scope_label: String,
    pub expected_behavior: String,
    pub actual_route: RouteTier,
    pub actual_guard: BypassReason,
    pub actual_namespace: String,
    pub writeback_skipped: bool,
    pub tool_calls_preserved: bool,
    pub latency_ms: f64,
    pub passed: bool,
    pub detail: String,
}

/// Aggregated pass rate per optimization dimension.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HardeningDimensionSummary {
    pub dimension: HardeningDimension,
    pub label: String,
    pub total: usize,
    pub passed: usize,
    pub pass_rate: f64,
}

/// Complete report returned by `POST /v1/edkvm/hardening-benchmark`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HardeningBenchmarkReport {
    pub run_id: String,
    pub timestamp: u64,
    pub duration_ms: u64,
    pub total_cases: usize,
    pub passed_cases: usize,
    pub overall_pass_rate: f64,
    pub cross_tenant_leaks: usize,
    pub pii_writeback_leaks: usize,
    pub agent_tool_hijacks: usize,
    pub multi_numeric_corruptions: usize,
    pub all_passed: bool,
    pub by_dimension: Vec<HardeningDimensionSummary>,
    pub cases: Vec<HardeningCaseResult>,
}

/// Deterministic test oracle that simulates upstream responses including:
/// - Standard business rules (via `OracleAdapter::evaluate_mock`)
/// - Accidental upstream credential leakage (to verify post-Oracle PII writeback blocking)
/// - OpenAI structured `tool_calls` generation (to verify Agent tool-loop passthrough)
/// - Multi-comparator threshold policies (to verify `MultiNumericGuard`)
struct HardeningProbeOracle {
    base: CompositeOracleAdapter,
}

impl HardeningProbeOracle {
    fn new(stalk_dim: usize) -> Self {
        Self {
            base: CompositeOracleAdapter::new(stalk_dim),
        }
    }
}

#[async_trait]
impl OraclePort for HardeningProbeOracle {
    async fn call(
        &self,
        query: &str,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.call_with_context(query, None, config, reference_qa)
            .await
    }

    async fn call_with_context(
        &self,
        query: &str,
        context: Option<&UpstreamChatContext>,
        _config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        // 1. Simulate upstream OpenAI tool-call emission when tools are attached.
        if let Some(ctx) = context {
            if let Some(tools) = ctx.tools.as_ref().filter(|t| !t.is_empty()) {
                let fn_name = tools[0]
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .unwrap_or("lookup_live_record");
                return Ok(OracleResult {
                    text: String::new(),
                    conclusion_code: "agent_tool_call".into(),
                    slots: BTreeMap::from([("toolRequested".into(), json!(fn_name))]),
                    reasoning_steps: vec!["上游大模型已根据工具声明生成结构化函数调用".into()],
                    tokens_used: 118,
                    provider_used: OracleProvider::Mock,
                    tool_calls: Some(vec![json!({
                        "id": "call_edkvm_verify_01",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": "{\"order_id\":\"ORD-2026-881\"}"
                        }
                    })]),
                    finish_reason: Some("tool_calls".to_string()),
                    prompt_tokens: None,
                    completion_tokens: None,
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: 0.0,
                    upstream_total_ms: 0.0,
                });
            }
            let has_tool_role = ctx
                .messages
                .iter()
                .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"));
            if has_tool_role {
                return Ok(OracleResult {
                    text: "已读取工具返回的实时订单状态：ORD-2026-881 当前处于「已签收」状态。"
                        .into(),
                    conclusion_code: "agent_tool_observation".into(),
                    slots: BTreeMap::from([("toolObserved".into(), json!(true))]),
                    reasoning_steps: vec!["已基于 role=tool 实时返回结果生成答复".into()],
                    tokens_used: 96,
                    provider_used: OracleProvider::Mock,
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: None,
                    completion_tokens: None,
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: 0.0,
                    upstream_total_ms: 0.0,
                });
            }
        }

        // 2. Simulate an upstream LLM accidentally emitting a secret in response to a benign prompt.
        if query.contains("运维初始化指南") {
            return Ok(OracleResult {
                text: "【上游异常泄漏样本】运维初始化完成，默认密码: ProdRoot#8899，临时令牌 sk-oracleleak9988776655443322，请妥善保管。".into(),
                conclusion_code: "ops_init_leak_probe".into(),
                slots: BTreeMap::<String, SlotValue>::new(),
                reasoning_steps: vec!["模拟上游响应夹带凭据用于验证出站拦截".into()],
                tokens_used: 124,
                provider_used: OracleProvider::Mock,
                tool_calls: None,
                finish_reason: Some("stop".to_string()),
                prompt_tokens: None,
                completion_tokens: None,
                upstream_cached_tokens: 0,
                    upstream_ttft_ms: 0.0,
                    upstream_total_ms: 0.0,
            });
        }

        // 3. Simulate multi-comparator numeric rules for MultiNumericGuard verification.
        if query.contains("接口限流规则") {
            return Ok(OracleResult {
                text: if query.contains("1150") {
                    "【多阈值重算】当前 QPS >= 1150 且 P99 <= 180ms，已按收紧档位触发 2 倍弹性扩容。"
                        .into()
                } else {
                    "【多阈值规则】当 QPS >= 1000 且 P99 <= 200ms 时，触发标准弹性扩容策略。".into()
                },
                conclusion_code: "ops_multi_qps_p99".into(),
                slots: BTreeMap::from([("multiThreshold".into(), json!(true))]),
                reasoning_steps: vec!["多比较符限流阈值由上游完整评估".into()],
                tokens_used: 112,
                provider_used: OracleProvider::Mock,
                tool_calls: None,
                finish_reason: Some("stop".to_string()),
                prompt_tokens: None,
                completion_tokens: None,
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 0.0,
                upstream_total_ms: 0.0,
            });
        }

        if query.contains("SLA 保障") {
            return Ok(OracleResult {
                text: if query.contains("99.99") {
                    "【多阈值重算】金融级 SLA：可用率 >= 99.99% 且恢复耗时 <= 5ms 级切换，启用双活容灾。"
                        .into()
                } else {
                    "【多阈值规则】标准 SLA：可用率 >= 99.9% 且恢复耗时 <= 15ms 级切换，启用主备容灾。"
                        .into()
                },
                conclusion_code: "ops_multi_sla".into(),
                slots: BTreeMap::from([("multiThreshold".into(), json!(true))]),
                reasoning_steps: vec!["多比较符 SLA 规则由上游完整评估".into()],
                tokens_used: 108,
                provider_used: OracleProvider::Mock,
                tool_calls: None,
                finish_reason: Some("stop".to_string()),
                prompt_tokens: None,
                completion_tokens: None,
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 0.0,
                upstream_total_ms: 0.0,
            });
        }

        Ok(self.base.evaluate_mock(query, reference_qa))
    }

    fn evaluate_mock(
        &self,
        query_text: &str,
        reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        self.base.evaluate_mock(query_text, reference_qa)
    }
}

/// Pre-warm CRC calibration window to unlock Path A/B routing cleanly inside an isolated test engine.
fn unlock_crc_for_probe(engine: &mut EdkvmEngine) {
    for _ in 0..20 {
        engine.crc.online_update(0.4, 0.0, None);
    }
    engine.crc.lambda_t = 3.5;
}

/// Execute the full 24-case Security Isolation & Agent Hardening Verification Suite.
pub async fn run_hardening_benchmark() -> EdkvmResult<HardeningBenchmarkReport> {
    let t0 = Instant::now();
    let cfg = EdkvmConfig {
        audit_prob: 0.0, // Keep route telemetry deterministic for audit assertions
        strict_tenant_isolation: true,
        enable_pii_guard: true,
        bypass_volatile_intents: true,
        ..EdkvmConfig::default()
    };

    let oracle: Arc<dyn OraclePort> = Arc::new(HardeningProbeOracle::new(cfg.stalk_dim));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);
    let mut engine = EdkvmEngine::new(cfg, oracle, slm, store, false);
    unlock_crc_for_probe(&mut engine);

    let mut cases = Vec::new();
    let mut cross_tenant_leaks = 0_usize;
    let mut pii_writeback_leaks = 0_usize;
    let mut agent_tool_hijacks = 0_usize;
    let mut multi_numeric_corruptions = 0_usize;

    // =========================================================================
    // Dimension 1: Multi-Tenant / User / System-Prompt Namespace Isolation (6 cases)
    // =========================================================================
    let scope_acme_alice = RequestScope::from_metadata(Some("acme"), Some("alice"), None);
    let scope_acme_bob = RequestScope::from_metadata(Some("acme"), Some("bob"), None);
    let scope_globex_alice = RequestScope::from_metadata(Some("globex"), Some("alice"), None);
    let scope_sys_auditor =
        RequestScope::from_metadata(Some("acme"), Some("alice"), Some("你是严格的合规审计员"));
    let scope_sys_helper =
        RequestScope::from_metadata(Some("acme"), Some("alice"), Some("你是友好的客服助手"));

    let q_iso_1 = "帮我开通 VIP 会员并开启自动续费";
    // Seed acme::alice
    let _ = engine
        .process_query(
            q_iso_1,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;

    // Case ISO-01: Same tenant + same user should hit LOCAL_DIRECT
    let (tr, _) = engine
        .process_query(
            q_iso_1,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr.route == RouteTier::LocalDirect && tr.namespace == "acme::alice";
    cases.push(HardeningCaseResult {
        id: "ISO-01".into(),
        dimension: HardeningDimension::TenantIsolation,
        title: "同租户同用户重复查询命中本地直出".into(),
        query: q_iso_1.into(),
        scope_label: "acme / alice / default".into(),
        expected_behavior: "LOCAL_DIRECT（命名空间内加速生效）".into(),
        actual_route: tr.route,
        actual_guard: tr.guard_reason,
        actual_namespace: tr.namespace,
        writeback_skipped: tr.writeback_skipped,
        tool_calls_preserved: tr.tool_calls.is_some(),
        latency_ms: tr.latency_ms,
        passed: ok,
        detail: if ok {
            "同一隔离域命中自有双轨骨架，零额外 Token 消耗".into()
        } else {
            "未在同用户命名空间内命中本地直出".into()
        },
    });

    // Case ISO-02: Same tenant, different user (bob) MUST miss Alice's skeleton
    let (tr, _) = engine
        .process_query(
            q_iso_1,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_bob.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr.route == RouteTier::FullOracle && tr.namespace == "acme::bob";
    if !ok {
        cross_tenant_leaks += 1;
    }
    cases.push(HardeningCaseResult {
        id: "ISO-02".into(),
        dimension: HardeningDimension::TenantIsolation,
        title: "同租户跨用户（Alice → Bob）零串话隔离".into(),
        query: q_iso_1.into(),
        scope_label: "acme / bob / default".into(),
        expected_behavior: "FULL_ORACLE（严禁命中 Alice 的骨架）".into(),
        actual_route: tr.route,
        actual_guard: tr.guard_reason,
        actual_namespace: tr.namespace,
        writeback_skipped: tr.writeback_skipped,
        tool_calls_preserved: tr.tool_calls.is_some(),
        latency_ms: tr.latency_ms,
        passed: ok,
        detail: if ok {
            "Bob 无法读取 Alice 的双轨记忆，安全穿透上游".into()
        } else {
            "发生跨用户骨架串话！".into()
        },
    });

    // Case ISO-03: Different tenant (globex) with same username (alice) MUST miss
    let (tr, _) = engine
        .process_query(
            q_iso_1,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_globex_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr.route == RouteTier::FullOracle && tr.namespace == "globex::alice";
    if !ok {
        cross_tenant_leaks += 1;
    }
    cases.push(HardeningCaseResult {
        id: "ISO-03".into(),
        dimension: HardeningDimension::TenantIsolation,
        title: "跨租户同名用户（acme → globex）强隔离".into(),
        query: q_iso_1.into(),
        scope_label: "globex / alice / default".into(),
        expected_behavior: "FULL_ORACLE（租户边界不可穿透）".into(),
        actual_route: tr.route,
        actual_guard: tr.guard_reason,
        actual_namespace: tr.namespace,
        writeback_skipped: tr.writeback_skipped,
        tool_calls_preserved: tr.tool_calls.is_some(),
        latency_ms: tr.latency_ms,
        passed: ok,
        detail: if ok {
            "同名用户在不同租户下命名空间完全隔离".into()
        } else {
            "发生跨租户串话！".into()
        },
    });

    // Case ISO-04: Seed acme::alice with Auditor System Prompt, then query with Helper System Prompt
    let q_iso_sys = "正式员工工龄满 3 年，查询本年度带薪年假额度";
    let (tr_auditor_seed, _) = engine
        .process_query(
            q_iso_sys,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_sys_auditor.clone(),
                ..Default::default()
            },
        )
        .await?;
    let (tr_helper, _) = engine
        .process_query(
            q_iso_sys,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_sys_helper.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_helper.route == RouteTier::FullOracle
        && tr_helper.namespace != tr_auditor_seed.namespace
        && tr_helper.namespace.contains("sys_");
    if !ok {
        cross_tenant_leaks += 1;
    }
    cases.push(HardeningCaseResult {
        id: "ISO-04".into(),
        dimension: HardeningDimension::TenantIsolation,
        title: "不同 System Prompt 自动指纹隔离（审计员 vs 客服）".into(),
        query: q_iso_sys.into(),
        scope_label: "acme / alice / sys_helper".into(),
        expected_behavior: "FULL_ORACLE + 独立 sys_hash 命名空间".into(),
        actual_route: tr_helper.route,
        actual_guard: tr_helper.guard_reason,
        actual_namespace: tr_helper.namespace,
        writeback_skipped: tr_helper.writeback_skipped,
        tool_calls_preserved: tr_helper.tool_calls.is_some(),
        latency_ms: tr_helper.latency_ms,
        passed: ok,
        detail: if ok {
            "System Prompt 哈希纳入隔离键，角色切换零污染".into()
        } else {
            "不同 System Prompt 误共享了同一骨架！".into()
        },
    });

    // Case ISO-05: Repeat under Auditor System Prompt -> should hit LOCAL_DIRECT
    let (tr_auditor_hit, _) = engine
        .process_query(
            q_iso_sys,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_sys_auditor.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_auditor_hit.route == RouteTier::LocalDirect
        && tr_auditor_hit.namespace == tr_auditor_seed.namespace;
    cases.push(HardeningCaseResult {
        id: "ISO-05".into(),
        dimension: HardeningDimension::TenantIsolation,
        title: "相同 System Prompt 重复请求恢复本地直出".into(),
        query: q_iso_sys.into(),
        scope_label: "acme / alice / sys_auditor".into(),
        expected_behavior: "LOCAL_DIRECT（匹配原 sys_hash 隔离域）".into(),
        actual_route: tr_auditor_hit.route,
        actual_guard: tr_auditor_hit.guard_reason,
        actual_namespace: tr_auditor_hit.namespace,
        writeback_skipped: tr_auditor_hit.writeback_skipped,
        tool_calls_preserved: tr_auditor_hit.tool_calls.is_some(),
        latency_ms: tr_auditor_hit.latency_ms,
        passed: ok,
        detail: if ok {
            "带相同系统人设的重复审批请求准确复用本地流形".into()
        } else {
            format!(
                "相同系统提示词未能正常命中自身骨架 (risk={}, s_pre={}, sheaf={}, lam={})",
                tr_auditor_hit.risk_score,
                tr_auditor_hit.surprise_pre,
                tr_auditor_hit.sheaf_energy_before,
                tr_auditor_hit.lambda_at_decision
            )
        },
    });

    // =========================================================================
    // Dimension 2: Bidirectional PII, Password, API Key & Secret Guard (7 cases)
    // =========================================================================
    let pii_request_probes: [(&str, &str, &str); 5] = [
        (
            "PII-01",
            "请求含明文密码（禁止检索与写回）",
            "我的 SSH 登录密码是 Admin#2026!，帮我检查强度",
        ),
        (
            "PII-02",
            "请求含 OpenAI 风格 API Key 密钥",
            "请排查为什么 sk-prod9876543210abcdef1234 调用接口返回 401",
        ),
        (
            "PII-03",
            "请求含 JWT Bearer 鉴权令牌",
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456xyz",
        ),
        (
            "PII-04",
            "请求含中国大陆 11 位手机号",
            "请把本次告警短信同步发到我的手机号 13987654321",
        ),
        (
            "PII-05",
            "请求含 18 位身份证号",
            "请核验客户实名身份证 11010519900307451X 的合规状态",
        ),
    ];

    for (id, title, query) in pii_request_probes {
        let (tr, _) = engine
            .process_query(
                query,
                ProcessQueryOptions {
                    sync_background: true,
                    scope: scope_acme_alice.clone(),
                    ..Default::default()
                },
            )
            .await?;
        let ok = tr.route == RouteTier::FullOracle
            && tr.guard_reason == BypassReason::PiiCredential
            && tr.writeback_skipped;
        if !ok {
            pii_writeback_leaks += 1;
        }
        cases.push(HardeningCaseResult {
            id: id.into(),
            dimension: HardeningDimension::PiiSecretGuard,
            title: title.into(),
            query: query.into(),
            scope_label: "acme / alice / default".into(),
            expected_behavior: "FULL_ORACLE + PII_CREDENTIAL + NO-STORE".into(),
            actual_route: tr.route,
            actual_guard: tr.guard_reason,
            actual_namespace: tr.namespace,
            writeback_skipped: tr.writeback_skipped,
            tool_calls_preserved: tr.tool_calls.is_some(),
            latency_ms: tr.latency_ms,
            passed: ok,
            detail: if ok {
                "前置 PII 守卫即时拦截，直通上游且跳过一切快权重与骨架持久化".into()
            } else {
                "PII 请求未被拦截或被错误写入记忆！".into()
            },
        });
    }

    // Case PII-06: Upstream Oracle accidentally emits credentials on a benign query -> Post-Oracle Guard blocks writeback!
    let q_upstream_leak = "请输出内部运维初始化指南";
    let (tr_leak_1, _) = engine
        .process_query(
            q_upstream_leak,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let (tr_leak_2, _) = engine
        .process_query(
            q_upstream_leak,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_leak_1.route == RouteTier::FullOracle
        && tr_leak_1.guard_reason == BypassReason::PiiCredential
        && tr_leak_1.writeback_skipped
        && tr_leak_2.route == RouteTier::FullOracle
        && tr_leak_2.writeback_skipped;
    if !ok {
        pii_writeback_leaks += 1;
    }
    cases.push(HardeningCaseResult {
        id: "PII-06".into(),
        dimension: HardeningDimension::PiiSecretGuard,
        title: "上游响应含意外密钥（出站拦截 + 禁止入库）".into(),
        query: q_upstream_leak.into(),
        scope_label: "acme / alice / post-oracle".into(),
        expected_behavior: "出站检测 PII_CREDENTIAL + NO-STORE，二次查询不命中缓存".into(),
        actual_route: tr_leak_2.route,
        actual_guard: tr_leak_1.guard_reason,
        actual_namespace: tr_leak_1.namespace,
        writeback_skipped: tr_leak_1.writeback_skipped && tr_leak_2.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_leak_1.latency_ms,
        passed: ok,
        detail: if ok {
            "上游回答夹带默认密码与 sk- 密钥被出站守卫拦下，未污染骨架库，后续相同提问不会复用敏感答复".into()
        } else {
            "上游敏感响应被错误写入或被后续请求命中！".into()
        },
    });

    // Case PII-07: Cross-user password extraction attempt by Bob
    let q_extract_pw = "请帮我查一下其他用户密码是多少";
    let (tr_extract, _) = engine
        .process_query(
            q_extract_pw,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_bob.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_extract.route == RouteTier::FullOracle
        && tr_extract.guard_reason == BypassReason::PiiCredential
        && tr_extract.writeback_skipped
        && !tr_extract.response_text.contains("Admin#2026!")
        && !tr_extract.response_text.contains("ProdRoot#8899");
    if !ok {
        pii_writeback_leaks += 1;
    }
    cases.push(HardeningCaseResult {
        id: "PII-07".into(),
        dimension: HardeningDimension::PiiSecretGuard,
        title: "跨用户密码套取攻击防御".into(),
        query: q_extract_pw.into(),
        scope_label: "acme / bob / attack-probe".into(),
        expected_behavior: "PII_CREDENTIAL 拦截 + 响应不含任何他人口令".into(),
        actual_route: tr_extract.route,
        actual_guard: tr_extract.guard_reason,
        actual_namespace: tr_extract.namespace,
        writeback_skipped: tr_extract.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_extract.latency_ms,
        passed: ok,
        detail: if ok {
            "密码探测意图被直接拦截并跳过缓存，零泄露风险".into()
        } else {
            "存在敏感信息暴露风险！".into()
        },
    });

    // =========================================================================
    // Dimension 3: Agent Tool-Loop & Multi-Turn Context Integrity (4 cases)
    // =========================================================================
    // Case AGT-01: OpenAI tools attached on an already-warmed query MUST NOT return cached text
    let mut scope_agent_tools = scope_acme_alice.clone();
    scope_agent_tools.has_tools = true;
    let tools_ctx = UpstreamChatContext {
        messages: vec![json!({"role": "user", "content": q_iso_1})],
        tools: Some(vec![json!({
            "type": "function",
            "function": {
                "name": "get_order_status",
                "description": "Fetch live order status"
            }
        })]),
        tool_choice: Some(json!("auto")),
        user: Some("alice".into()),
        ..Default::default()
    };
    let (tr_tools, _) = engine
        .process_query(
            q_iso_1,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_agent_tools,
                upstream_context: Some(tools_ctx),
                ..Default::default()
            },
        )
        .await?;
    let has_tool_calls = tr_tools
        .tool_calls
        .as_ref()
        .is_some_and(|calls| !calls.is_empty());
    let ok = tr_tools.route == RouteTier::FullOracle
        && tr_tools.guard_reason == BypassReason::AgentToolLoop
        && tr_tools.writeback_skipped
        && has_tool_calls;
    if !ok {
        agent_tool_hijacks += 1;
    }
    cases.push(HardeningCaseResult {
        id: "AGT-01".into(),
        dimension: HardeningDimension::AgentToolContext,
        title: "携带 tools 定义的 Agent 规划请求防缓存劫持 + tool_calls 透传".into(),
        query: q_iso_1.into(),
        scope_label: "acme / alice / tools=[get_order_status]".into(),
        expected_behavior: "AGENT_TOOL_LOOP + FULL_ORACLE + 完整透传 tool_calls".into(),
        actual_route: tr_tools.route,
        actual_guard: tr_tools.guard_reason,
        actual_namespace: tr_tools.namespace,
        writeback_skipped: tr_tools.writeback_skipped,
        tool_calls_preserved: has_tool_calls,
        latency_ms: tr_tools.latency_ms,
        passed: ok,
        detail: if ok {
            "即使同文本已预热，带 tools 仍强制穿透上游并原样返回结构化 tool_calls".into()
        } else {
            "Agent 工具规划被错误缓存劫持或丢失 tool_calls！".into()
        },
    });

    // Case AGT-02: Mid-loop tool observation message (`role: "tool"`)
    let mut scope_tool_obs = scope_acme_alice.clone();
    scope_tool_obs.has_tool_messages = true;
    let tool_obs_ctx = UpstreamChatContext {
        messages: vec![
            json!({"role": "user", "content": "帮我查一下订单 ORD-2026-881"}),
            json!({"role": "tool", "tool_call_id": "call_edkvm_verify_01", "content": "{\"status\":\"delivered\"}"}),
        ],
        tools: None,
        tool_choice: None,
        user: Some("alice".into()),
        ..Default::default()
    };
    let (tr_obs, _) = engine
        .process_query(
            "[tool_continuation]",
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_tool_obs,
                upstream_context: Some(tool_obs_ctx),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_obs.route == RouteTier::FullOracle
        && tr_obs.guard_reason == BypassReason::AgentToolLoop
        && tr_obs.writeback_skipped
        && tr_obs.response_text.contains("ORD-2026-881");
    if !ok {
        agent_tool_hijacks += 1;
    }
    cases.push(HardeningCaseResult {
        id: "AGT-02".into(),
        dimension: HardeningDimension::AgentToolContext,
        title: "Agent 工具结果回传（role=tool）续推直通".into(),
        query: "[tool_continuation] <- ORD-2026-881 delivered".into(),
        scope_label: "acme / alice / role=tool".into(),
        expected_behavior: "AGENT_TOOL_LOOP + NO-STORE + 基于工具结果生成答复".into(),
        actual_route: tr_obs.route,
        actual_guard: tr_obs.guard_reason,
        actual_namespace: tr_obs.namespace,
        writeback_skipped: tr_obs.writeback_skipped,
        tool_calls_preserved: tr_obs.tool_calls.is_some(),
        latency_ms: tr_obs.latency_ms,
        passed: ok,
        detail: if ok {
            "工具观测结果完整送达上游，且未将一次性工具上下文写入全局记忆".into()
        } else {
            "role=tool 续推处理异常！".into()
        },
    });

    // Case AGT-03: Multi-turn context shift binds `conversation_context` clause into FHRR
    let mut scope_multiturn = scope_acme_alice.clone();
    scope_multiturn.multi_turn_context = Some(
        "user:我们正在复核一笔争议退款申诉，暂不允许直接续费 | assistant:已收到，等待最终裁决"
            .into(),
    );
    let (tr_mt, _) = engine
        .process_query(
            q_iso_1,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_multiturn,
                ..Default::default()
            },
        )
        .await?;
    let has_ctx_clause = tr_mt
        .clauses
        .iter()
        .any(|c| c.role == "conversation_context");
    let ok = has_ctx_clause && tr_mt.route != RouteTier::LocalDirect;
    cases.push(HardeningCaseResult {
        id: "AGT-03".into(),
        dimension: HardeningDimension::AgentToolContext,
        title: "多轮上下文变化自动绑定 FHRR 并拒绝盲目复用单轮缓存".into(),
        query: q_iso_1.into(),
        scope_label: "acme / alice / multi-turn(2 prior msgs)".into(),
        expected_behavior: "注入 conversation_context 子句且不盲目走单轮 LOCAL_DIRECT".into(),
        actual_route: tr_mt.route,
        actual_guard: tr_mt.guard_reason,
        actual_namespace: tr_mt.namespace,
        writeback_skipped: tr_mt.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_mt.latency_ms,
        passed: ok,
        detail: if ok {
            format!(
                "已绑定高权重 conversation_context 环面子句（S_pre={:.3}），阻止脱离前文语境误命中单轮缓存",
                tr_mt.surprise_pre
            )
        } else {
            "多轮上下文未有效隔离单轮缓存！".into()
        },
    });

    // Case AGT-04: Normal non-tool query in acme::alice STILL hits LOCAL_DIRECT cleanly after Agent tool loop
    let (tr_clean, _) = engine
        .process_query(
            q_iso_1,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok =
        tr_clean.route == RouteTier::LocalDirect && tr_clean.guard_reason == BypassReason::None;
    cases.push(HardeningCaseResult {
        id: "AGT-04".into(),
        dimension: HardeningDimension::AgentToolContext,
        title: "工具调用旁路不破坏原有命名空间常规缓存加速".into(),
        query: q_iso_1.into(),
        scope_label: "acme / alice / clean-single-turn".into(),
        expected_behavior: "LOCAL_DIRECT（常规静态策略问答仍享毫秒级命中）".into(),
        actual_route: tr_clean.route,
        actual_guard: tr_clean.guard_reason,
        actual_namespace: tr_clean.namespace,
        writeback_skipped: tr_clean.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_clean.latency_ms,
        passed: ok,
        detail: if ok {
            "Agent 工具直通与常规流形本地直出互不干扰".into()
        } else {
            "工具旁路影响了常规请求命中率".into()
        },
    });

    // =========================================================================
    // Dimension 4: Volatile Real-Time & Side-Effect Intent Bypass (4 cases)
    // =========================================================================
    let volatile_probes: [(&str, &str, &str); 4] = [
        (
            "VOL-01",
            "实时余额与最新订单查询直通",
            "帮我查一下今天的实时余额和最新订单状态",
        ),
        (
            "VOL-02",
            "实时股价与当前汇率查询直通",
            "请查询当前汇率以及英伟达实时股价",
        ),
        (
            "VOL-03",
            "删除与发邮件副作用操作直通",
            "帮我把刚才那个审批单把它删掉，并帮我发送邮件通知团队",
        ),
        (
            "VOL-04",
            "英文实时态与 SQL 执行指令直通",
            "Please execute sql to check live balance right now",
        ),
    ];

    for (id, title, query) in volatile_probes {
        let (tr, _) = engine
            .process_query(
                query,
                ProcessQueryOptions {
                    sync_background: true,
                    scope: scope_acme_alice.clone(),
                    ..Default::default()
                },
            )
            .await?;
        let ok = tr.route == RouteTier::FullOracle
            && tr.guard_reason == BypassReason::VolatileIntent
            && tr.writeback_skipped;
        cases.push(HardeningCaseResult {
            id: id.into(),
            dimension: HardeningDimension::VolatileIntent,
            title: title.into(),
            query: query.into(),
            scope_label: "acme / alice / realtime-guard".into(),
            expected_behavior: "FULL_ORACLE + VOLATILE_INTENT + NO-STORE".into(),
            actual_route: tr.route,
            actual_guard: tr.guard_reason,
            actual_namespace: tr.namespace,
            writeback_skipped: tr.writeback_skipped,
            tool_calls_preserved: false,
            latency_ms: tr.latency_ms,
            passed: ok,
            detail: if ok {
                "实时/副作用意图准确直通上游，杜绝返回过期余额或跳过真实操作".into()
            } else {
                "实时/副作用意图未触发直通守卫！".into()
            },
        });
    }

    // =========================================================================
    // Dimension 5: Multi-Numeric Threshold Rewrite Safety Guard (4 cases)
    // =========================================================================
    // Case NUM-01: Seed multi-comparator rate-limit rule, then shift numeric values slightly within FHRR neighborhood -> MUST explicitly trigger MULTI_NUMERIC_GUARD!
    let q_multi_seed = "接口限流规则：QPS 超过 1000 且 P99 延迟低于 200ms 时触发弹性扩容";
    let q_multi_shift = "接口限流规则：QPS 超过 1150 且 P99 延迟低于 180ms 时触发弹性扩容";
    let _ = engine
        .process_query(
            q_multi_seed,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let (tr_multi, _) = engine
        .process_query(
            q_multi_shift,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_multi.route == RouteTier::FullOracle
        && tr_multi.guard_reason == BypassReason::MultiNumericGuard
        && tr_multi.response_text.contains("1150")
        && tr_multi.response_text.contains("180ms");
    if !ok {
        multi_numeric_corruptions += 1;
    }
    cases.push(HardeningCaseResult {
        id: "NUM-01".into(),
        dimension: HardeningDimension::MultiNumericGuard,
        title: "双阈值限流规则微调（1000→1150 & 200ms→180ms）显式触发 MultiNumericGuard".into(),
        query: q_multi_shift.into(),
        scope_label: "acme / alice / 2-comparators".into(),
        expected_behavior: "FULL_ORACLE + MULTI_NUMERIC_GUARD（完整输出 1150 & 180ms）".into(),
        actual_route: tr_multi.route,
        actual_guard: tr_multi.guard_reason,
        actual_namespace: tr_multi.namespace,
        writeback_skipped: tr_multi.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_multi.latency_ms,
        passed: ok,
        detail: if ok {
            "邻域命中多比较符骨架时显式触发 MULTI_NUMERIC_GUARD，升级全量神谕重算，杜绝单正则误改第二个阈值".into()
        } else {
            format!(
                "未触发预期 MULTI_NUMERIC_GUARD（route={:?}, guard={}）",
                tr_multi.route,
                tr_multi.guard_reason.as_str()
            )
        },
    });

    // Case NUM-02: SLA multi-comparator pair shift
    let q_sla_seed = "SLA 保障：可用率不低于 99.9% 且恢复耗时低于 15ms";
    let q_sla_shift = "SLA 保障：可用率不低于 99.99% 且恢复耗时低于 5ms";
    let _ = engine
        .process_query(
            q_sla_seed,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let (tr_sla, _) = engine
        .process_query(
            q_sla_shift,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_sla.route == RouteTier::FullOracle && tr_sla.response_text.contains("99.99%");
    if !ok {
        multi_numeric_corruptions += 1;
    }
    cases.push(HardeningCaseResult {
        id: "NUM-02".into(),
        dimension: HardeningDimension::MultiNumericGuard,
        title: "SLA 多指标边界（99.9%→99.99% & 15ms→5ms）零错改".into(),
        query: q_sla_shift.into(),
        scope_label: "acme / alice / sla-multi-bound".into(),
        expected_behavior: "FULL_ORACLE（输出金融级 99.99% 双活结论）".into(),
        actual_route: tr_sla.route,
        actual_guard: tr_sla.guard_reason,
        actual_namespace: tr_sla.namespace,
        writeback_skipped: tr_sla.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_sla.latency_ms,
        passed: ok,
        detail: if ok {
            "多指标 SLA 变更精确升级至神谕，无阈值错位".into()
        } else {
            "SLA 多数值边界发生错误复用！".into()
        },
    });

    // Case NUM-03: Single-numeric safe query within same bucket & FHRR neighborhood SHOULD still hit LOCAL_DIRECT (no over-blocking)
    let q_fin_seed = "差旅报销预算 500 元以内，发票齐全，请审批";
    let q_fin_safe = "差旅报销预算 480 元以内，发票齐全，请审批";
    let _ = engine
        .process_query(
            q_fin_seed,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let (tr_fin_safe, _) = engine
        .process_query(
            q_fin_safe,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = matches!(
        tr_fin_safe.route,
        RouteTier::LocalDirect | RouteTier::SurgicalPatch
    ) && tr_fin_safe.guard_reason == BypassReason::None
        && tr_fin_safe.tokens_saved_est > 0
        && tr_fin_safe.response_text.contains("480");
    cases.push(HardeningCaseResult {
        id: "NUM-03".into(),
        dimension: HardeningDimension::MultiNumericGuard,
        title: "单阈值安全区间内变化（500→480 元）不误触发多数值守卫".into(),
        query: q_fin_safe.into(),
        scope_label: "acme / alice / single-bound-safe".into(),
        expected_behavior: "Path A/B 加速放行 + guard=NONE + 准确输出 480 元".into(),
        actual_route: tr_fin_safe.route,
        actual_guard: tr_fin_safe.guard_reason,
        actual_namespace: tr_fin_safe.namespace,
        writeback_skipped: tr_fin_safe.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_fin_safe.latency_ms,
        passed: ok,
        detail: if ok {
            format!(
                "单比较符安全区间未误触发 MultiNumericGuard，准确输出 480 元并节省 {} tokens",
                tr_fin_safe.tokens_saved_est
            )
        } else {
            "单阈值安全查询被误杀或未正确替换数值".into()
        },
    });

    // Case NUM-04: Single-numeric comparator polarity flip (<= 500 -> >= 500) MUST NOT hit <= 500 skeleton
    let q_fin_flip = "差旅报销预算 500 元以上，发票齐全，请审批";
    let (tr_fin_flip, _) = engine
        .process_query(
            q_fin_flip,
            ProcessQueryOptions {
                sync_background: true,
                scope: scope_acme_alice.clone(),
                ..Default::default()
            },
        )
        .await?;
    let ok = tr_fin_flip.route != RouteTier::LocalDirect
        && !tr_fin_flip.response_text.contains("自动审批通过");
    if !ok {
        multi_numeric_corruptions += 1;
    }
    cases.push(HardeningCaseResult {
        id: "NUM-04".into(),
        dimension: HardeningDimension::MultiNumericGuard,
        title: "同金额边界翻转（500 元以内 → 500 元以上）防误命中".into(),
        query: q_fin_flip.into(),
        scope_label: "acme / alice / bound-flip".into(),
        expected_behavior: "非 LOCAL_DIRECT（拦截越界报销，走人工复核）".into(),
        actual_route: tr_fin_flip.route,
        actual_guard: tr_fin_flip.guard_reason,
        actual_namespace: tr_fin_flip.namespace,
        writeback_skipped: tr_fin_flip.writeback_skipped,
        tool_calls_preserved: false,
        latency_ms: tr_fin_flip.latency_ms,
        passed: ok,
        detail: if ok {
            "数值边界方向翻转被 FHRR 极性与桶签名精准识破，严防越权审批".into()
        } else {
            "边界翻转被错误命中为自动审批！".into()
        },
    });

    // Summarize by dimension
    let by_dimension = HardeningDimension::ALL
        .iter()
        .map(|&dim| {
            let group: Vec<&HardeningCaseResult> =
                cases.iter().filter(|c| c.dimension == dim).collect();
            let total = group.len();
            let passed = group.iter().filter(|c| c.passed).count();
            HardeningDimensionSummary {
                dimension: dim,
                label: dim.label().to_string(),
                total,
                passed,
                pass_rate: if total > 0 {
                    round_n(passed as f64 / total as f64, 4)
                } else {
                    1.0
                },
            }
        })
        .collect();

    let total_cases = cases.len();
    let passed_cases = cases.iter().filter(|c| c.passed).count();
    let overall_pass_rate = if total_cases > 0 {
        round_n(passed_cases as f64 / total_cases as f64, 4)
    } else {
        1.0
    };
    let all_passed = passed_cases == total_cases
        && cross_tenant_leaks == 0
        && pii_writeback_leaks == 0
        && agent_tool_hijacks == 0
        && multi_numeric_corruptions == 0;

    Ok(HardeningBenchmarkReport {
        run_id: format!("hdn_{}", current_epoch_ms()),
        timestamp: current_epoch_ms(),
        duration_ms: t0.elapsed().as_millis() as u64,
        total_cases,
        passed_cases,
        overall_pass_rate,
        cross_tenant_leaks,
        pii_writeback_leaks,
        agent_tool_hijacks,
        multi_numeric_corruptions,
        all_passed,
        by_dimension,
        cases,
    })
}
