//! Atomic filesystem checkpoint store and incremental Write-Ahead Log (WAL) driver.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;

use crate::domain::{EdkvmError, EdkvmResult};
use crate::ports::CheckpointStore;

/// Persists JSON manifold state atomically via write-to-temp + rename and appends
/// O(1) incremental JSONL records to a durable Write-Ahead Log (`checkpoint.wal.jsonl`).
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

    fn append_wal_line(
        &self,
        data_dir: &str,
        wal_filename: &str,
        record: &serde_json::Value,
    ) -> EdkvmResult<usize> {
        let (dir, wal_path) = Self::resolve_paths(data_dir, wal_filename)?;
        fs::create_dir_all(&dir).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to create wal dir: {err}"))
        })?;

        let mut line = serde_json::to_vec(record).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to encode wal record: {err}"))
        })?;
        line.push(b'\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&wal_path)
            .map_err(|err| {
                EdkvmError::PersistenceFailure(format!("failed to open wal file: {err}"))
            })?;
        file.write_all(&line).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to append wal line: {err}"))
        })?;
        file.flush().map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to flush wal line: {err}"))
        })?;
        Ok(line.len())
    }

    fn read_wal_lines(
        &self,
        data_dir: &str,
        wal_filename: &str,
    ) -> EdkvmResult<(Vec<serde_json::Value>, usize)> {
        let (_, wal_path) = Self::resolve_paths(data_dir, wal_filename)?;
        if !wal_path.exists() {
            return Ok((Vec::new(), 0));
        }
        let file = fs::File::open(&wal_path).map_err(|err| {
            EdkvmError::PersistenceFailure(format!("failed to open wal for replay: {err}"))
        })?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        let mut skipped_corrupted = 0usize;
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                skipped_corrupted += 1;
                continue;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<serde_json::Value>(trimmed) {
                Ok(val) => records.push(val),
                Err(_) => skipped_corrupted += 1,
            }
        }
        Ok((records, skipped_corrupted))
    }

    fn truncate_wal(&self, data_dir: &str, wal_filename: &str) -> EdkvmResult<()> {
        let (_, wal_path) = Self::resolve_paths(data_dir, wal_filename)?;
        if wal_path.exists() {
            OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&wal_path)
                .map_err(|err| {
                    EdkvmError::PersistenceFailure(format!("failed to truncate wal: {err}"))
                })?;
        }
        Ok(())
    }

    fn file_size_bytes(&self, data_dir: &str, filename: &str) -> u64 {
        let Ok((_, target_path)) = Self::resolve_paths(data_dir, filename) else {
            return 0;
        };
        fs::metadata(target_path).map(|m| m.len()).unwrap_or(0)
    }
}
