//! Shared application state and background asynchronous manifold evolution worker.

use std::sync::Arc;

use tokio::sync::{mpsc, Mutex, RwLock};
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::adapters::{AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer};
use crate::domain::{BenchmarkReport, EdkvmConfig};
use crate::pipeline::{DeferredEvolutionJob, EdkvmEngine};
use crate::ports::{OraclePort, OracleRuntimeConfig};

/// Thread-safe shared gateway state injected into Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Mutex<EdkvmEngine>>,
    pub last_benchmark: Arc<RwLock<Option<BenchmarkReport>>>,
    pub oracle: Arc<dyn OraclePort>,
    pub evolution_tx: mpsc::UnboundedSender<DeferredEvolutionJob>,
}

impl AppState {
    /// Construct gateway `AppState` and spawn the non-blocking background evolution worker.
    pub fn new(config: EdkvmConfig, auto_load_checkpoint: bool) -> (Self, JoinHandle<()>) {
        let oracle: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(config.stalk_dim));
        let slm = Arc::new(ReqwestSlmRenderer::new());
        let store = Arc::new(AtomicJsonCheckpointStore);

        let engine = Arc::new(Mutex::new(EdkvmEngine::new(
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
    engine: Arc<Mutex<EdkvmEngine>>,
    oracle: Arc<dyn OraclePort>,
    mut rx: mpsc::UnboundedReceiver<DeferredEvolutionJob>,
) -> JoinHandle<()> {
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
                    let (oracle_cfg, ref_qa) = {
                        let guard = engine.lock().await;
                        (
                            OracleRuntimeConfig {
                                provider: guard.config.oracle_provider,
                                openai_base_url: guard.config.openai_base_url.clone(),
                                openai_model: guard.config.openai_model.clone(),
                            },
                            guard.reference_qa().clone(),
                        )
                    };

                    match oracle.call(&query_text, &oracle_cfg, &ref_qa).await {
                        Ok(oracle_res) => {
                            let mut guard = engine.lock().await;
                            let loss_val = guard
                                .judge
                                .evaluate_divergence(&response_text, &oracle_res.text);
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
                    let audit_loss = if run_audit {
                        let (oracle_cfg, ref_qa) = {
                            let guard = engine.lock().await;
                            (
                                OracleRuntimeConfig {
                                    provider: guard.config.oracle_provider,
                                    openai_base_url: guard.config.openai_base_url.clone(),
                                    openai_model: guard.config.openai_model.clone(),
                                },
                                guard.reference_qa().clone(),
                            )
                        };
                        match oracle.call(&query_text, &oracle_cfg, &ref_qa).await {
                            Ok(full_oracle) => {
                                let guard = engine.lock().await;
                                Some(
                                    guard
                                        .judge
                                        .evaluate_divergence(&response_text, &full_oracle.text),
                                )
                            }
                            Err(err) => {
                                warn!("async Path-B shadow audit failed: {err}");
                                None
                            }
                        }
                    } else {
                        None
                    };

                    let mut guard = engine.lock().await;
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
                    let mut guard = engine.lock().await;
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
