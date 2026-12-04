//! Atomic filesystem checkpoint store for serialized manifold snapshots.

use std::fs;
use std::path::PathBuf;

use crate::domain::{EdkvmError, EdkvmResult};
use crate::ports::CheckpointStore;

/// Persists JSON manifold state atomically via write-to-temp + rename.
#[derive(Debug, Default, Clone)]
pub struct AtomicJsonCheckpointStore;

impl AtomicJsonCheckpointStore {
    fn resolve_paths(data_dir: &str, filename: &str) -> EdkvmResult<(PathBuf, PathBuf)> {
        if data_dir.trim().is_empty() || filename.trim().is_empty() {
            return Err(EdkvmError::InvalidInput(
                "checkpoint directory and filename must be non-empty".into(),
            ));
        }
        let dir = PathBuf::from(data_dir);
        let file = dir.join(filename);
        Ok((dir, file))
    }
}

impl CheckpointStore for AtomicJsonCheckpointStore {
    fn save_json(
        &self,
        data_dir: &str,
        filename: &str,
        payload: &serde_json::Value,
    ) -> EdkvmResult<String> {
        let (dir, target_path) = Self::resolve_paths(data_dir, filename)?;
        fs::create_dir_all(&dir).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to create checkpoint dir: {err}"))
        })?;

        let tmp_path = dir.join(format!("{filename}.tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(payload).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to serialize checkpoint payload: {err}"))
        })?;

        fs::write(&tmp_path, bytes).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to write temporary checkpoint: {err}"))
        })?;

        fs::rename(&tmp_path, &target_path).map_err(|err| {
            let _ = fs::remove_file(&tmp_path);
            EdkvmError::PersistenceFailure(format!("failed to finalize atomic checkpoint: {err}"))
        })?;

        Ok(target_path.to_string_lossy().into_owned())
    }

    fn load_json(&self, data_dir: &str, filename: &str) -> EdkvmResult<Option<serde_json::Value>> {
        let (_, target_path) = Self::resolve_paths(data_dir, filename)?;
        if !target_path.exists() {
            return Ok(None);
        }
        let raw = fs::read(&target_path).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to read checkpoint file: {err}"))
        })?;
        let parsed = serde_json::from_slice(&raw).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to parse checkpoint json: {err}"))
        })?;
        Ok(Some(parsed))
    }
}
