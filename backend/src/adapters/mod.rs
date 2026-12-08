//! Infrastructure adapters implementing domain ports.

pub mod checkpoint;
pub mod embedder;
pub mod oracle;
pub mod sqlite_store;
pub mod storage;

pub use checkpoint::AtomicJsonCheckpointStore;
pub use embedder::CompositeDenseEmbedder;
pub use oracle::{estimate_tokens, reference_qa_key, CompositeOracleAdapter, ReqwestSlmRenderer};
pub use sqlite_store::{
    estimate_cost_and_savings_usd, ApiRequestLogRecord, RequestLogQuery, SqliteAuditStore,
};
pub use storage::{
    CacheEntryRecord, ClusterSyncEvent, InMemoryL2StorageBackend, PostgresPgVectorBackend,
    ReconciliationOutcome, RedisHealthState, RedisSyncBus, RedisSyncStats, StorageBackend,
    StorageSearchHit, POSTGRES_PGVECTOR_SCHEMA_SQL,
};
