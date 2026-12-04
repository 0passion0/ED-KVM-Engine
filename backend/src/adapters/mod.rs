//! Infrastructure adapters implementing domain ports.

pub mod checkpoint;
pub mod oracle;

pub use checkpoint::AtomicJsonCheckpointStore;
pub use oracle::{estimate_tokens, reference_qa_key, CompositeOracleAdapter, ReqwestSlmRenderer};
