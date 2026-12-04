//! Error definitions and HTTP error conversions for the ED-KVM engine.

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;
use thiserror::Error;

/// Unified domain error type for ED-KVM operations.
#[derive(Debug, Error)]
pub enum EdkvmError {
    /// Invalid client request payload or parameter.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Upstream Oracle invocation failed.
    #[error("oracle error: {0}")]
    OracleFailure(String),

    /// Local SLM renderer HTTP failure.
    #[error("decoder error: {0}")]
    DecoderFailure(String),

    /// Checkpoint persistence I/O or serialization failure.
    #[error("persistence error: {0}")]
    PersistenceFailure(String),

    /// Unexpected internal engine failure.
    #[error("internal engine error: {0}")]
    Internal(String),
}

#[derive(Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Serialize)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    error_type: &'static str,
}

impl IntoResponse for EdkvmError {
    fn into_response(self) -> Response {
        let (status, error_type, message) = match &self {
            Self::InvalidInput(msg) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                msg.clone(),
            ),
            Self::OracleFailure(msg) => (StatusCode::BAD_GATEWAY, "oracle_error", msg.clone()),
            Self::DecoderFailure(msg) => (StatusCode::BAD_GATEWAY, "decoder_error", msg.clone()),
            Self::PersistenceFailure(msg) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "persistence_error",
                msg.clone(),
            ),
            Self::Internal(msg) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                msg.clone(),
            ),
        };

        (
            status,
            Json(ErrorEnvelope {
                error: ErrorBody {
                    message,
                    error_type,
                },
            }),
        )
            .into_response()
    }
}

/// Convenient crate-wide Result alias.
pub type EdkvmResult<T> = Result<T, EdkvmError>;
