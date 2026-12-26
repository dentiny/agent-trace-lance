//! Segment ATIF-v1.8 coding-agent trajectories and persist/compact them in Lance datasets.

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
    append_segments, compact_dataset, compact_staging_to_target, read_segments, CompactionReport,
    WrittenSegmentReceipt,
};
