//! Error and result types for `agent-trace-lance`.

use thiserror::Error;

/// Errors produced when segmenting, encoding, writing, or compacting Lance trace datasets.
#[derive(Debug, Error)]
pub enum LanceTraceError {
    /// Underlying Lance dataset I/O or format error.
    #[error("lance error: {0}")]
    Lance(#[from] lance::Error),
    /// Apache Arrow schema or array construction error.
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    /// Core ATIF validation or normalization error.
    #[error("agent-trace-core error: {0}")]
    Core(#[from] agent_trace_core::TraceError),
    /// JSON serialization or deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Caller supplied an invalid configuration, cursor, or dataset input.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias for `agent-trace-lance` operations.
pub type Result<T> = std::result::Result<T, LanceTraceError>;
