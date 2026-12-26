//! Segment ATIF-v1.8 coding-agent trajectories and persist/compact them in Lance datasets.
//!
//! # Quick Start
//!
//! ```rust
//! use agent_trace_core::{AtifSource, NormalizedStep, SessionMetadata};
//! use agent_trace_lance::{
//!     append_segments, compact_staging_to_target, read_segments, segment_steps, SegmentConfig,
//!     SessionCursor,
//! };
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let staging_uri = dir.path().join("staging.lance");
//! let compacted_uri = dir.path().join("compacted.lance");
//!
//! let mut cursor = SessionCursor::new("claude-code", "sess-1");
//! let steps = vec![
//!     NormalizedStep {
//!         source: AtifSource::User,
//!         message: "Hello".to_owned(),
//!         ..NormalizedStep::default()
//!     },
//!     NormalizedStep {
//!         source: AtifSource::Agent,
//!         model_name: Some("claude-sonnet-4".to_owned()),
//!         message: "Hi there!".to_owned(),
//!         ..NormalizedStep::default()
//!     },
//! ];
//!
//! let segments = segment_steps(
//!     steps,
//!     &SessionMetadata::default(),
//!     &mut cursor,
//!     &SegmentConfig::default(),
//! )?;
//! let receipts = append_segments(staging_uri.to_str().unwrap(), &segments).await?;
//! assert_eq!(receipts.len(), 1);
//! assert_eq!(receipts[0].row_offset, 0);
//!
//! let promoted = compact_staging_to_target(
//!     staging_uri.to_str().unwrap(),
//!     compacted_uri.to_str().unwrap(),
//!     true,
//! )
//! .await?;
//! assert_eq!(promoted.len(), 1);
//!
//! let roundtrip = read_segments(compacted_uri.to_str().unwrap()).await?;
//! assert_eq!(roundtrip, segments);
//! # Ok(())
//! # }
//! ```

pub mod error;
pub mod schema;
pub mod segment;
pub mod writer;

pub use error::{LanceTraceError, Result};
pub use lance::dataset::optimize::CompactionOptions;
pub use schema::{record_batch_to_segments, segment_arrow_schema, segments_to_record_batch};
pub use segment::{
    segment_steps, SegmentConfig, SessionCursor, TraceSegment, DEFAULT_MAX_STEPS_PER_SEGMENT,
    DEFAULT_REDACTION_VERSION,
};
pub use writer::{
    append_segments, compact_dataset, compact_staging_to_target, promote_segments_to_target,
    read_segments, read_segments_by_ids, CompactionPolicy, CompactionReport, LanceTarget,
    WrittenSegmentReceipt,
};
