//! Non-blocking SQLite request audit store (`api_request_logs`).
//!
//! Persists every `/v1/chat/completions` request (status, endpoint, model, account/tenant/user,
//! token consumption & cache savings, TTFT & total latency, and full ED-KVM routing/risk/DAG
//! telemetry) in WAL-mode SQLite so arbitrary analytical SQL queries can be executed at any time
//! without pre-aggregating statistics tables.

use std::path::PathBuf;
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

use rusqlite::{params, types::Value as SqlValue, Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::domain::{EdkvmError, EdkvmResult};

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS api_request_logs (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id              TEXT NOT NULL,
    created_at_ms           INTEGER NOT NULL,
    method                  TEXT NOT NULL,
    endpoint                TEXT NOT NULL,
    protocol                TEXT NOT NULL,
    status_code             INTEGER NOT NULL,
    stream                  INTEGER NOT NULL,
    requested_model         TEXT NOT NULL,
    real_model              TEXT NOT NULL,
    account                 TEXT NOT NULL,
    tenant_id               TEXT NOT NULL,
    user_id                 TEXT NOT NULL,
    namespace               TEXT NOT NULL,
    prompt_tokens           INTEGER NOT NULL,
    completion_tokens       INTEGER NOT NULL,
    cached_tokens           INTEGER NOT NULL,
    output_tokens_saved     INTEGER NOT NULL,
    upstream_prompt_tokens  INTEGER NOT NULL,
    upstream_output_tokens  INTEGER NOT NULL,
    path_b_anchor_tokens    INTEGER NOT NULL,
    total_tokens            INTEGER NOT NULL,
    latency_ms              REAL NOT NULL,
    ttft_ms                 REAL NOT NULL,
    route                   TEXT NOT NULL,
    cache_tier              TEXT NOT NULL,
    decision_stage          TEXT NOT NULL,
    guard_reason            TEXT NOT NULL,
    writeback_skipped       INTEGER NOT NULL,
    was_partial_hit         INTEGER NOT NULL,
    was_coalesced           INTEGER NOT NULL,
    was_decontextualized    INTEGER NOT NULL,
    fail_open_triggered     INTEGER NOT NULL,
    roi_gate_bypassed       INTEGER NOT NULL,
    reranker_triggered      INTEGER NOT NULL,
    reranker_score          REAL,
    similarity_score        REAL NOT NULL,
    risk_score              REAL NOT NULL,
    lambda_t                REAL NOT NULL,
    dag_node_count          INTEGER NOT NULL,
    dag_cached_nodes        INTEGER NOT NULL,
    dag_miss_nodes          INTEGER NOT NULL,
    dag_decision            TEXT,
    finish_reason           TEXT,
    error_message           TEXT,
    estimated_cost_usd      REAL NOT NULL,
    estimated_savings_usd   REAL NOT NULL,
    upstream_cached_tokens  INTEGER NOT NULL DEFAULT 0,
    middleware_overhead_ms  REAL NOT NULL DEFAULT 0.0,
    embed_ms                REAL NOT NULL DEFAULT 0.0,
    rerank_ms               REAL NOT NULL DEFAULT 0.0,
    upstream_ttft_ms        REAL NOT NULL DEFAULT 0.0,
    upstream_total_ms       REAL NOT NULL DEFAULT 0.0,
    request_body            TEXT,
    response_body           TEXT
);
CREATE INDEX IF NOT EXISTS idx_api_logs_created_at
    ON api_request_logs(created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_account
    ON api_request_logs(account, created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_model
    ON api_request_logs(real_model, created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_tenant
    ON api_request_logs(tenant_id, created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_route_tier
    ON api_request_logs(route, cache_tier, created_at_ms DESC);
"#;

const MIGRATION_COLUMNS: &[(&str, &str)] = &[
    ("upstream_cached_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("middleware_overhead_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("embed_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("rerank_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("upstream_ttft_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("upstream_total_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("request_body", "TEXT"),
    ("response_body", "TEXT"),
];

const INSERT_SQL: &str = r#"
INSERT INTO api_request_logs (
    request_id, created_at_ms, method, endpoint, protocol, status_code, stream,
    requested_model, real_model, account, tenant_id, user_id, namespace,
    prompt_tokens, completion_tokens, cached_tokens, output_tokens_saved,
    upstream_prompt_tokens, upstream_output_tokens, path_b_anchor_tokens, total_tokens,
    latency_ms, ttft_ms, route, cache_tier, decision_stage, guard_reason,
    writeback_skipped, was_partial_hit, was_coalesced, was_decontextualized,
    fail_open_triggered, roi_gate_bypassed, reranker_triggered, reranker_score,
    similarity_score, risk_score, lambda_t,
    dag_node_count, dag_cached_nodes, dag_miss_nodes, dag_decision,
    finish_reason, error_message, estimated_cost_usd, estimated_savings_usd,
    upstream_cached_tokens, middleware_overhead_ms, embed_ms, rerank_ms,
    upstream_ttft_ms, upstream_total_ms, request_body, response_body
) VALUES (
    ?1, ?2, ?3, ?4, ?5, ?6, ?7,
    ?8, ?9, ?10, ?11, ?12, ?13,
    ?14, ?15, ?16, ?17,
    ?18, ?19, ?20, ?21,
    ?22, ?23, ?24, ?25, ?26, ?27,
    ?28, ?29, ?30, ?31,
    ?32, ?33, ?34, ?35,
    ?36, ?37, ?38,
    ?39, ?40, ?41, ?42,
    ?43, ?44, ?45, ?46,
    ?47, ?48, ?49, ?50,
    ?51, ?52, ?53, ?54
)
"#;

/// Raw per-request audit record stored in SQLite (`api_request_logs`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiRequestLogRecord {
    #[serde(default)]
    pub id: i64,
    pub request_id: String,
    pub created_at_ms: i64,
    pub method: String,
    pub endpoint: String,
    pub protocol: String,
    pub status_code: u16,
    pub stream: bool,
    pub requested_model: String,
    pub real_model: String,
    pub account: String,
    pub tenant_id: String,
    pub user_id: String,
    pub namespace: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens_saved: usize,
    pub upstream_prompt_tokens: usize,
    pub upstream_output_tokens: usize,
    pub path_b_anchor_tokens: usize,
    pub total_tokens: usize,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub route: String,
    pub cache_tier: String,
    pub decision_stage: String,
    pub guard_reason: String,
    pub writeback_skipped: bool,
    pub was_partial_hit: bool,
    pub was_coalesced: bool,
    pub was_decontextualized: bool,
    pub fail_open_triggered: bool,
    pub roi_gate_bypassed: bool,
    pub reranker_triggered: bool,
    pub reranker_score: Option<f64>,
    pub similarity_score: f64,
    pub risk_score: f64,
    pub lambda_t: f64,
    pub dag_node_count: usize,
    pub dag_cached_nodes: usize,
    pub dag_miss_nodes: usize,
    pub dag_decision: Option<String>,
    pub finish_reason: Option<String>,
    pub error_message: Option<String>,
    pub estimated_cost_usd: f64,
    pub estimated_savings_usd: f64,
    #[serde(default)]
    pub upstream_cached_tokens: usize,
    #[serde(default)]
    pub middleware_overhead_ms: f64,
    #[serde(default)]
    pub embed_ms: f64,
    #[serde(default)]
    pub rerank_ms: f64,
    #[serde(default)]
    pub upstream_ttft_ms: f64,
    #[serde(default)]
    pub upstream_total_ms: f64,
    #[serde(default)]
    pub request_body: Option<String>,
    #[serde(default)]
    pub response_body: Option<String>,
}

/// Filter parameters for querying stored request logs (`GET /v1/admin/request-logs`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestLogQuery {
    pub limit: Option<usize>,
    pub offset: Option<usize>,
    pub account: Option<String>,
    pub model: Option<String>,
    pub since_ms: Option<i64>,
}

enum WriteCmd {
    Insert(Box<ApiRequestLogRecord>),
    Flush(Sender<()>),
    Shutdown,
}

/// Thread-safe, non-blocking SQLite audit logger backed by a dedicated WAL writer thread.
pub struct SqliteAuditStore {
    db_path: Option<String>,
    tx: Option<Sender<WriteCmd>>,
    _worker: Option<JoinHandle<()>>,
}

impl SqliteAuditStore {
    /// Create a disabled no-op audit store (used when `sqlite_path` is empty, e.g. unit tests).
    pub fn noop() -> Self {
        Self {
            db_path: None,
            tx: None,
            _worker: None,
        }
    }

    /// Open (or create) the SQLite database in WAL mode and spawn the background writer thread.
    pub fn open(path: &str) -> EdkvmResult<Self> {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return Ok(Self::noop());
        }
        let pb = PathBuf::from(trimmed);
        if let Some(parent) = pb.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|err| {
                    EdkvmError::PersistenceFailure(format!(
                        "failed to create sqlite parent directory '{}': {err}",
                        parent.display()
                    ))
                })?;
            }
        }

        let conn = Connection::open(&pb).map_err(|err| {
            EdkvmError::PersistenceFailure(format!(
                "failed to open sqlite audit database '{}': {err}",
                pb.display()
            ))
        })?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA busy_timeout = 5000;",
        )
        .map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to configure sqlite pragmas: {err}"))
        })?;
        conn.execute_batch(SCHEMA_SQL).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to initialize sqlite schema: {err}"))
        })?;
        migrate_schema(&conn)?;

        let (tx, rx) = mpsc::channel::<WriteCmd>();
        let db_path_str = pb.to_string_lossy().into_owned();
        let worker_path = db_path_str.clone();

        let handle = thread::Builder::new()
            .name("edkvm-sqlite-audit".to_string())
            .spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        WriteCmd::Insert(rec) => {
                            if let Err(err) = insert_record(&conn, &rec) {
                                warn!(path = %worker_path, error = %err, "failed to insert sqlite audit log");
                            }
                        }
                        WriteCmd::Flush(ack) => {
                            let _ = ack.send(());
                        }
                        WriteCmd::Shutdown => break,
                    }
                }
            })
            .map_err(|err| {
                EdkvmError::PersistenceFailure(format!(
                    "failed to spawn sqlite writer thread: {err}"
                ))
            })?;

        info!(path = %db_path_str, "initialized SQLite request audit store (WAL mode)");
        Ok(Self {
            db_path: Some(db_path_str),
            tx: Some(tx),
            _worker: Some(handle),
        })
    }

    /// Returns true when SQLite audit persistence is enabled.
    pub fn is_enabled(&self) -> bool {
        self.db_path.is_some()
    }

    /// Configured SQLite database path, if enabled.
    pub fn db_path(&self) -> Option<&str> {
        self.db_path.as_deref()
    }

    /// Enqueue a single request audit record without blocking the caller.
    pub fn record(&self, record: ApiRequestLogRecord) {
        if let Some(ref tx) = self.tx {
            if let Err(err) = tx.send(WriteCmd::Insert(Box::new(record))) {
                warn!("sqlite audit channel closed while recording request: {err}");
            }
        }
    }

    /// Block until all currently queued writes are committed to SQLite.
    pub fn flush(&self) {
        if let Some(ref tx) = self.tx {
            let (ack_tx, ack_rx) = mpsc::channel();
            if tx.send(WriteCmd::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
    }

    /// Query stored request logs with optional filters (`limit`, `offset`, `account`, `model`, `since_ms`).
    pub fn query_logs(&self, query: &RequestLogQuery) -> EdkvmResult<Vec<ApiRequestLogRecord>> {
        let Some(ref path) = self.db_path else {
            return Ok(Vec::new());
        };
        self.flush();

        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to open sqlite for query: {err}"))
        })?;

        let mut clauses: Vec<&'static str> = Vec::new();
        let mut values: Vec<SqlValue> = Vec::new();

        if let Some(since) = query.since_ms {
            clauses.push("created_at_ms >= ?");
            values.push(SqlValue::Integer(since));
        }
        if let Some(ref acc) = query.account {
            let trimmed = acc.trim();
            if !trimmed.is_empty() {
                clauses.push("account = ?");
                values.push(SqlValue::Text(trimmed.to_string()));
            }
        }
        if let Some(ref model) = query.model {
            let trimmed = model.trim();
            if !trimmed.is_empty() {
                clauses.push("(real_model = ? OR requested_model = ?)");
                values.push(SqlValue::Text(trimmed.to_string()));
                values.push(SqlValue::Text(trimmed.to_string()));
            }
        }

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        let limit = query.limit.unwrap_or(50).clamp(1, 500) as i64;
        let offset = query.offset.unwrap_or(0) as i64;
        values.push(SqlValue::Integer(limit));
        values.push(SqlValue::Integer(offset));

        let sql = format!(
            "SELECT id, request_id, created_at_ms, method, endpoint, protocol, status_code, stream,
                    requested_model, real_model, account, tenant_id, user_id, namespace,
                    prompt_tokens, completion_tokens, cached_tokens, output_tokens_saved,
                    upstream_prompt_tokens, upstream_output_tokens, path_b_anchor_tokens, total_tokens,
                    latency_ms, ttft_ms, route, cache_tier, decision_stage, guard_reason,
                    writeback_skipped, was_partial_hit, was_coalesced, was_decontextualized,
                    fail_open_triggered, roi_gate_bypassed, reranker_triggered, reranker_score,
                    similarity_score, risk_score, lambda_t,
                    dag_node_count, dag_cached_nodes, dag_miss_nodes, dag_decision,
                    finish_reason, error_message, estimated_cost_usd, estimated_savings_usd,
                    upstream_cached_tokens, middleware_overhead_ms, embed_ms, rerank_ms,
                    upstream_ttft_ms, upstream_total_ms, request_body, response_body
             FROM api_request_logs
             {where_sql}
             ORDER BY id DESC
             LIMIT ? OFFSET ?"
        );

        let mut stmt = conn.prepare(&sql).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to prepare sqlite log query: {err}"))
        })?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(values), row_to_record)
            .map_err(|err| {
                EdkvmError::PersistenceFailure(format!("failed to query sqlite logs: {err}"))
            })?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(|err| {
                EdkvmError::PersistenceFailure(format!("failed to decode sqlite log row: {err}"))
            })?);
        }
        Ok(out)
    }
}

impl Drop for SqliteAuditStore {
    fn drop(&mut self) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(WriteCmd::Shutdown);
        }
        if let Some(handle) = self._worker.take() {
            let _ = handle.join();
        }
    }
}

/// Estimate upstream spend and cache savings in USD using configured per-1M-token prices.
pub fn estimate_cost_and_savings_usd(
    upstream_prompt_tokens: usize,
    upstream_output_tokens: usize,
    cached_tokens: usize,
    output_tokens_saved: usize,
    input_price_per_1m: f64,
    output_price_per_1m: f64,
) -> (f64, f64) {
    let cost = (upstream_prompt_tokens as f64 / 1_000_000.0) * input_price_per_1m
        + (upstream_output_tokens as f64 / 1_000_000.0) * output_price_per_1m;
    let input_saved = cached_tokens.saturating_sub(output_tokens_saved);
    let savings = (input_saved as f64 / 1_000_000.0) * input_price_per_1m
        + (output_tokens_saved as f64 / 1_000_000.0) * output_price_per_1m;
    (cost, savings)
}

fn migrate_schema(conn: &Connection) -> EdkvmResult<()> {
    let mut existing = std::collections::HashSet::new();
    {
        let mut stmt = conn
            .prepare("PRAGMA table_info(api_request_logs)")
            .map_err(|err| {
                EdkvmError::PersistenceFailure(format!("failed to inspect sqlite columns: {err}"))
            })?;
        let cols = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(|err| {
                EdkvmError::PersistenceFailure(format!("failed to read sqlite columns: {err}"))
            })?;
        for col in cols.flatten() {
            existing.insert(col);
        }
    }
    for &(col_name, col_def) in MIGRATION_COLUMNS {
        if !existing.contains(col_name) {
            let alter = format!("ALTER TABLE api_request_logs ADD COLUMN {col_name} {col_def}");
            conn.execute_batch(&alter).map_err(|err| {
                EdkvmError::PersistenceFailure(format!(
                    "failed to migrate sqlite column '{col_name}': {err}"
                ))
            })?;
        }
    }
    Ok(())
}

fn insert_record(conn: &Connection, r: &ApiRequestLogRecord) -> rusqlite::Result<usize> {
    conn.execute(
        INSERT_SQL,
        params![
            r.request_id,
            r.created_at_ms,
            r.method,
            r.endpoint,
            r.protocol,
            i64::from(r.status_code),
            i64::from(r.stream),
            r.requested_model,
            r.real_model,
            r.account,
            r.tenant_id,
            r.user_id,
            r.namespace,
            r.prompt_tokens as i64,
            r.completion_tokens as i64,
            r.cached_tokens as i64,
            r.output_tokens_saved as i64,
            r.upstream_prompt_tokens as i64,
            r.upstream_output_tokens as i64,
            r.path_b_anchor_tokens as i64,
            r.total_tokens as i64,
            r.latency_ms,
            r.ttft_ms,
            r.route,
            r.cache_tier,
            r.decision_stage,
            r.guard_reason,
            i64::from(r.writeback_skipped),
            i64::from(r.was_partial_hit),
            i64::from(r.was_coalesced),
            i64::from(r.was_decontextualized),
            i64::from(r.fail_open_triggered),
            i64::from(r.roi_gate_bypassed),
            i64::from(r.reranker_triggered),
            r.reranker_score,
            r.similarity_score,
            r.risk_score,
            r.lambda_t,
            r.dag_node_count as i64,
            r.dag_cached_nodes as i64,
            r.dag_miss_nodes as i64,
            r.dag_decision,
            r.finish_reason,
            r.error_message,
            r.estimated_cost_usd,
            r.estimated_savings_usd,
            r.upstream_cached_tokens as i64,
            r.middleware_overhead_ms,
            r.embed_ms,
            r.rerank_ms,
            r.upstream_ttft_ms,
            r.upstream_total_ms,
            r.request_body,
            r.response_body,
        ],
    )
}

fn row_to_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<ApiRequestLogRecord> {
    Ok(ApiRequestLogRecord {
        id: row.get(0)?,
        request_id: row.get(1)?,
        created_at_ms: row.get(2)?,
        method: row.get(3)?,
        endpoint: row.get(4)?,
        protocol: row.get(5)?,
        status_code: row.get::<_, i64>(6)?.clamp(0, u16::MAX as i64) as u16,
        stream: row.get::<_, i64>(7)? != 0,
        requested_model: row.get(8)?,
        real_model: row.get(9)?,
        account: row.get(10)?,
        tenant_id: row.get(11)?,
        user_id: row.get(12)?,
        namespace: row.get(13)?,
        prompt_tokens: row.get::<_, i64>(14)?.max(0) as usize,
        completion_tokens: row.get::<_, i64>(15)?.max(0) as usize,
        cached_tokens: row.get::<_, i64>(16)?.max(0) as usize,
        output_tokens_saved: row.get::<_, i64>(17)?.max(0) as usize,
        upstream_prompt_tokens: row.get::<_, i64>(18)?.max(0) as usize,
        upstream_output_tokens: row.get::<_, i64>(19)?.max(0) as usize,
        path_b_anchor_tokens: row.get::<_, i64>(20)?.max(0) as usize,
        total_tokens: row.get::<_, i64>(21)?.max(0) as usize,
        latency_ms: row.get(22)?,
        ttft_ms: row.get(23)?,
        route: row.get(24)?,
        cache_tier: row.get(25)?,
        decision_stage: row.get(26)?,
        guard_reason: row.get(27)?,
        writeback_skipped: row.get::<_, i64>(28)? != 0,
        was_partial_hit: row.get::<_, i64>(29)? != 0,
        was_coalesced: row.get::<_, i64>(30)? != 0,
        was_decontextualized: row.get::<_, i64>(31)? != 0,
        fail_open_triggered: row.get::<_, i64>(32)? != 0,
        roi_gate_bypassed: row.get::<_, i64>(33)? != 0,
        reranker_triggered: row.get::<_, i64>(34)? != 0,
        reranker_score: row.get(35)?,
        similarity_score: row.get(36)?,
        risk_score: row.get(37)?,
        lambda_t: row.get(38)?,
        dag_node_count: row.get::<_, i64>(39)?.max(0) as usize,
        dag_cached_nodes: row.get::<_, i64>(40)?.max(0) as usize,
        dag_miss_nodes: row.get::<_, i64>(41)?.max(0) as usize,
        dag_decision: row.get(42)?,
        finish_reason: row.get(43)?,
        error_message: row.get(44)?,
        estimated_cost_usd: row.get(45)?,
        estimated_savings_usd: row.get(46)?,
        upstream_cached_tokens: row.get::<_, i64>(47)?.max(0) as usize,
        middleware_overhead_ms: row.get(48)?,
        embed_ms: row.get(49)?,
        rerank_ms: row.get(50)?,
        upstream_ttft_ms: row.get(51)?,
        upstream_total_ms: row.get(52)?,
        request_body: row.get(53)?,
        response_body: row.get(54)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(
        id: &str,
        created_at_ms: i64,
        account: &str,
        model: &str,
    ) -> ApiRequestLogRecord {
        ApiRequestLogRecord {
            id: 0,
            request_id: id.to_string(),
            created_at_ms,
            method: "POST".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            protocol: "openai".to_string(),
            status_code: 200,
            stream: false,
            requested_model: model.to_string(),
            real_model: model.to_string(),
            account: account.to_string(),
            tenant_id: "t1".to_string(),
            user_id: "u1".to_string(),
            namespace: "global::l2_shared".to_string(),
            prompt_tokens: 328,
            completion_tokens: 65,
            cached_tokens: 393,
            output_tokens_saved: 65,
            upstream_prompt_tokens: 0,
            upstream_output_tokens: 0,
            path_b_anchor_tokens: 0,
            total_tokens: 0,
            latency_ms: 4.5,
            ttft_ms: 4.5,
            route: "LOCAL_DIRECT".to_string(),
            cache_tier: "l2_global".to_string(),
            decision_stage: "l2_hit".to_string(),
            guard_reason: "NONE".to_string(),
            writeback_skipped: false,
            was_partial_hit: false,
            was_coalesced: false,
            was_decontextualized: false,
            fail_open_triggered: false,
            roi_gate_bypassed: false,
            reranker_triggered: true,
            reranker_score: Some(0.94),
            similarity_score: 0.91,
            risk_score: 0.08,
            lambda_t: 0.22,
            dag_node_count: 1,
            dag_cached_nodes: 1,
            dag_miss_nodes: 0,
            dag_decision: None,
            finish_reason: Some("stop".to_string()),
            error_message: None,
            estimated_cost_usd: 0.0,
            estimated_savings_usd: 0.00147,
            upstream_cached_tokens: 0,
            middleware_overhead_ms: 4.5,
            embed_ms: 2.1,
            rerank_ms: 1.8,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
            request_body: Some(
                "{\"model\":\"gpt-4o\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}"
                    .to_string(),
            ),
            response_body: Some(
                "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}"
                    .to_string(),
            ),
        }
    }

    #[test]
    fn sqlite_audit_store_persists_and_queries_request_logs() {
        let dir = std::env::temp_dir().join(format!(
            "edkvm_sqlite_test_{}_{}",
            std::process::id(),
            crate::domain::current_epoch_ms()
        ));
        let db_file = dir.join("edkvm_audit.db");
        let store = SqliteAuditStore::open(&db_file.to_string_lossy()).expect("open sqlite");
        assert!(store.is_enabled());

        store.record(sample_record("req-1", 1_000, "acct-a", "gpt-4o"));
        store.record(sample_record("req-2", 2_000, "acct-b", "gpt-4o-mini"));
        store.flush();

        let all = store
            .query_logs(&RequestLogQuery::default())
            .expect("query all");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].request_id, "req-2");
        assert_eq!(all[1].request_id, "req-1");
        assert!((all[0].embed_ms - 2.1).abs() < 1e-6);

        let by_account = store
            .query_logs(&RequestLogQuery {
                account: Some("acct-a".to_string()),
                ..Default::default()
            })
            .expect("query account");
        assert_eq!(by_account.len(), 1);
        assert_eq!(by_account[0].real_model, "gpt-4o");
        assert_eq!(by_account[0].reranker_score, Some(0.94));

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sqlite_audit_store_migrates_legacy_schema_seamlessly() {
        let dir = std::env::temp_dir().join(format!(
            "edkvm_sqlite_migrate_test_{}_{}",
            std::process::id(),
            crate::domain::current_epoch_ms()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let db_file = dir.join("legacy_audit.db");
        {
            let conn = Connection::open(&db_file).expect("open legacy");
            conn.execute_batch(
                r#"
                CREATE TABLE api_request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
                    method TEXT NOT NULL, endpoint TEXT NOT NULL, protocol TEXT NOT NULL,
                    status_code INTEGER NOT NULL, stream INTEGER NOT NULL,
                    requested_model TEXT NOT NULL, real_model TEXT NOT NULL,
                    account TEXT NOT NULL, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL,
                    namespace TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL,
                    output_tokens_saved INTEGER NOT NULL, upstream_prompt_tokens INTEGER NOT NULL,
                    upstream_output_tokens INTEGER NOT NULL, path_b_anchor_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL, latency_ms REAL NOT NULL, ttft_ms REAL NOT NULL,
                    route TEXT NOT NULL, cache_tier TEXT NOT NULL, decision_stage TEXT NOT NULL,
                    guard_reason TEXT NOT NULL, writeback_skipped INTEGER NOT NULL,
                    was_partial_hit INTEGER NOT NULL, was_coalesced INTEGER NOT NULL,
                    was_decontextualized INTEGER NOT NULL, fail_open_triggered INTEGER NOT NULL,
                    roi_gate_bypassed INTEGER NOT NULL, reranker_triggered INTEGER NOT NULL,
                    reranker_score REAL, similarity_score REAL NOT NULL, risk_score REAL NOT NULL,
                    lambda_t REAL NOT NULL, dag_node_count INTEGER NOT NULL,
                    dag_cached_nodes INTEGER NOT NULL, dag_miss_nodes INTEGER NOT NULL,
                    dag_decision TEXT, finish_reason TEXT, error_message TEXT,
                    estimated_cost_usd REAL NOT NULL, estimated_savings_usd REAL NOT NULL
                );
                "#,
            )
            .expect("create legacy table");
        }

        let store = SqliteAuditStore::open(&db_file.to_string_lossy()).expect("migrate & open");
        let mut rec = sample_record("req-migrated", 3_000, "acct-m", "gemini-4");
        rec.upstream_cached_tokens = 5012;
        rec.prompt_tokens = 7750;
        rec.middleware_overhead_ms = 14.2;
        rec.upstream_ttft_ms = 320.5;
        rec.upstream_total_ms = 980.0;
        rec.request_body = Some("{\"model\":\"gemini-4\"}".to_string());
        rec.response_body = Some("{\"id\":\"chatcmpl-1\"}".to_string());
        store.record(rec);
        store.flush();

        let rows = store
            .query_logs(&RequestLogQuery::default())
            .expect("query migrated");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].upstream_cached_tokens, 5012);
        assert_eq!(rows[0].prompt_tokens, 7750);
        assert!((rows[0].middleware_overhead_ms - 14.2).abs() < 1e-6);
        assert!((rows[0].upstream_ttft_ms - 320.5).abs() < 1e-6);
        assert_eq!(
            rows[0].request_body.as_deref(),
            Some("{\"model\":\"gemini-4\"}")
        );
        assert_eq!(
            rows[0].response_body.as_deref(),
            Some("{\"id\":\"chatcmpl-1\"}")
        );

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
