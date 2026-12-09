//! Shared application state and non-blocking concurrent manifold evolution worker.

use std::sync::Arc;

use tokio::sync::{mpsc, RwLock, Semaphore};
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::adapters::{
    AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer, SqliteAuditStore,
};
use crate::domain::{BenchmarkReport, EdkvmConfig};
use crate::pipeline::{DeferredEvolutionJob, EdkvmEngine, IntelligenceJudge, SharedKvGateway};
use crate::ports::{OraclePort, OracleRuntimeConfig};

const MAX_CONCURRENT_BACKGROUND_AUDITS: usize = 16;

/// Thread-safe shared gateway state injected into Axum handlers.
///
/// Uses `Arc<RwLock<EdkvmEngine>>` paired with the 3-phase lock-decoupled query
/// pipeline and the lock-free `SharedKvGateway` (Causal DAG + Semantic Singleflight +
/// 4D Epistemic L1/L2 Storage) so concurrent readers and slow external I/O never block each other.
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<RwLock<EdkvmEngine>>,
    pub shared_gateway: Arc<SharedKvGateway>,
    pub audit_store: Arc<SqliteAuditStore>,
    pub last_benchmark: Arc<RwLock<Option<BenchmarkReport>>>,
    pub oracle: Arc<dyn OraclePort>,
    pub evolution_tx: mpsc::UnboundedSender<DeferredEvolutionJob>,
}

impl AppState {
    /// Construct gateway `AppState` and spawn the non-blocking background evolution worker.
    pub fn new(config: EdkvmConfig, auto_load_checkpoint: bool) -> (Self, JoinHandle<()>) {
        let oracle: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(config.stalk_dim));
        Self::new_with_oracle(config, oracle, auto_load_checkpoint)
    }

    /// Construct gateway `AppState` with a custom `OraclePort` (used by concurrent HTTP tests).
    pub fn new_with_oracle(
        config: EdkvmConfig,
        oracle: Arc<dyn OraclePort>,
        auto_load_checkpoint: bool,
    ) -> (Self, JoinHandle<()>) {
        let slm = Arc::new(ReqwestSlmRenderer::new());
        let store = Arc::new(AtomicJsonCheckpointStore);
        let audit_store = Arc::new(match SqliteAuditStore::open(&config.sqlite_path) {
            Ok(s) => s,
            Err(err) => {
                warn!(error = %err, "failed to open SQLite audit store; falling back to disabled");
                SqliteAuditStore::noop()
            }
        });
        let shared_gateway = Arc::new(SharedKvGateway::new(
            &config,
            Arc::clone(&oracle),
            slm.clone(),
        ));
        if auto_load_checkpoint {
            if let Err(err) = shared_gateway.load_snapshot_sync(&config) {
                warn!(error = %err, "failed to load shared cache snapshot");
            }
        }
        let _cluster_sync =
            shared_gateway.spawn_cluster_sync_loop(std::time::Duration::from_secs(1));

        let engine = Arc::new(RwLock::new(EdkvmEngine::new(
            config,
            Arc::clone(&oracle),
            slm,
            store,
            auto_load_checkpoint,
        )));
        let last_benchmark = Arc::new(RwLock::new(None));
        let (tx, rx) = mpsc::unbounded_channel();

        let worker_handle = spawn_evolution_worker(Arc::clone(&engine), Arc::clone(&oracle), rx);

        let state = Self {
            engine,
            shared_gateway,
            audit_store,
            last_benchmark,
            oracle,
            evolution_tx: tx,
        };
        (state, worker_handle)
    }

    /// Enqueue background TTT/Sheaf/CRC evolution work off the critical latency path.
    pub fn dispatch_evolution(&self, job: Option<DeferredEvolutionJob>) {
        if let Some(job) = job {
            if let Err(err) = self.evolution_tx.send(job) {
                warn!("failed to dispatch deferred manifold evolution job: {err}");
            }
        }
    }
}

fn spawn_evolution_worker(
    engine: Arc<RwLock<EdkvmEngine>>,
    oracle: Arc<dyn OraclePort>,
    mut rx: mpsc::UnboundedReceiver<DeferredEvolutionJob>,
) -> JoinHandle<()> {
    let audit_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_BACKGROUND_AUDITS));

    tokio::spawn(async move {
        while let Some(job) = rx.recv().await {
            match job {
                DeferredEvolutionJob::ShadowAuditPathA {
                    namespace,
                    query_text,
                    response_text,
                    graph,
                    semantics,
                    global_key,
                    global_phase,
                    global_bivector,
                    risk_score,
                } => {
                    let engine_cl = Arc::clone(&engine);
                    let oracle_cl = Arc::clone(&oracle);
                    let permits_cl = Arc::clone(&audit_permits);
                    tokio::spawn(async move {
                        let Ok(_permit) = permits_cl.acquire_owned().await else {
                            return;
                        };
                        let (oracle_cfg, ref_qa) = {
                            let guard = engine_cl.read().await;
                            (
                                OracleRuntimeConfig {
                                    provider: guard.config.oracle_provider,
                                    openai_base_url: guard.config.openai_base_url.clone(),
                                    openai_model: guard.config.openai_model.clone(),
                                },
                                guard.reference_qa_arc(),
                            )
                        };

                        match oracle_cl.call(&query_text, &oracle_cfg, &ref_qa).await {
                            Ok(oracle_res) => {
                                let loss_val = IntelligenceJudge
                                    .evaluate_divergence(&response_text, &oracle_res.text);
                                let mut guard = engine_cl.write().await;
                                guard.apply_audit_outcome(
                                    &namespace,
                                    &graph,
                                    &semantics,
                                    &global_key,
                                    &global_phase,
                                    &global_bivector,
                                    risk_score,
                                    loss_val,
                                    &oracle_res,
                                );
                                debug!(risk_score, loss_val, "completed async Path-A shadow audit");
                            }
                            Err(err) => {
                                warn!("async Path-A shadow audit failed: {err}");
                            }
                        }
                    });
                }
                DeferredEvolutionJob::SurgicalWriteback {
                    namespace,
                    query_text,
                    response_text,
                    graph,
                    semantics,
                    global_key,
                    global_phase,
                    global_bivector,
                    node_keys,
                    pinned_patches,
                    repaired_sections,
                    patch_res,
                    risk_score,
                    run_audit,
                } => {
                    let engine_cl = Arc::clone(&engine);
                    let oracle_cl = Arc::clone(&oracle);
                    let permits_cl = Arc::clone(&audit_permits);
                    tokio::spawn(async move {
                        let Ok(_permit) = permits_cl.acquire_owned().await else {
                            return;
                        };
                        let audit_loss = if run_audit {
                            let (oracle_cfg, ref_qa) = {
                                let guard = engine_cl.read().await;
                                (
                                    OracleRuntimeConfig {
                                        provider: guard.config.oracle_provider,
                                        openai_base_url: guard.config.openai_base_url.clone(),
                                        openai_model: guard.config.openai_model.clone(),
                                    },
                                    guard.reference_qa_arc(),
                                )
                            };
                            match oracle_cl.call(&query_text, &oracle_cfg, &ref_qa).await {
                                Ok(full_oracle) => Some(
                                    IntelligenceJudge
                                        .evaluate_divergence(&response_text, &full_oracle.text),
                                ),
                                Err(err) => {
                                    warn!("async Path-B shadow audit failed: {err}");
                                    None
                                }
                            }
                        } else {
                            None
                        };

                        let mut guard = engine_cl.write().await;
                        guard.apply_surgical_writeback(
                            &namespace,
                            &graph,
                            &semantics,
                            &global_key,
                            &global_phase,
                            &global_bivector,
                            &node_keys,
                            &pinned_patches,
                            &repaired_sections,
                            &patch_res,
                            risk_score,
                            audit_loss,
                        );
                    });
                }
                DeferredEvolutionJob::OracleWriteback {
                    namespace,
                    graph,
                    semantics,
                    global_key,
                    global_phase,
                    global_bivector,
                    node_keys,
                    node_phases,
                    node_bivectors,
                    oracle_res,
                    risk_score,
                    counterfactual_loss,
                } => {
                    let mut guard = engine.write().await;
                    guard.apply_oracle_writeback(
                        &namespace,
                        &graph,
                        &semantics,
                        &global_key,
                        &global_phase,
                        &global_bivector,
                        &node_keys,
                        &node_phases,
                        &node_bivectors,
                        &oracle_res,
                        risk_score,
                        counterfactual_loss,
                    );
                }
            }
        }
    })
}
