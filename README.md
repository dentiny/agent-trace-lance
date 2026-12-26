# agent-trace-lance

Pure safe Rust library (`unsafe_code = "forbid"`) for chunking [`agent-trace-core`](https://crates.io/crates/agent-trace-core) ATIF-v1.8 coding-agent trajectories into immutable segments, converting them to Apache Arrow `RecordBatch`es, and persisting/compacting them in [Lance](https://crates.io/crates/lance) datasets.

## Features

- **Resumable streaming segmentation (`segment_steps`)**: Chunks incremental `NormalizedStep` batches by step count (`max_steps_per_segment`) and optional estimated byte budget (`max_bytes_per_segment`) while atomically advancing a `SessionCursor` (`flushed_step_idx`, `next_segment_idx`).
- **Canonical Arrow schema (`segment_arrow_schema`)**: Projects identity, session metadata, token/cost totals, and redaction/quarantine fields into flat columnar Arrow columns alongside the full `ATIF-v1.8` JSON document in `LargeUtf8`.
- **Append-only staging & compaction (`append_segments`, `compact_dataset`, `compact_staging_to_target`)**:
  - Creates or appends to Lance datasets and returns per-segment `WrittenSegmentReceipt` (`lance_uri`, `row_offset`, `lance_version`) suitable for indexing in external catalogs (such as DuckDB).
  - Supports in-place fragment compaction (`compact_dataset`) and idempotent staging-to-compacted promotion (`compact_staging_to_target`) with `trajectory_id` deduplication and optional quarantine filtering.
- **Lean default features**: Cloud object-store backends are opt-in via Cargo features (`aws`, `azure`, `gcp`) so local usage compiles without pulling cloud SDKs.

## Installation

```toml
[dependencies]
agent-trace-core = "0.1"
agent-trace-lance = "0.1"
```

Enable cloud storage backends when writing to S3 / GCS / Azure Blob Storage:

```toml
[dependencies]
agent-trace-lance = { version = "0.1", features = ["aws"] }
```

## Quick Start

```rust
use agent_trace_core::{create_normalizer, NormalizedStep, SessionMetadata};
use agent_trace_lance::{
    append_segments, compact_staging_to_target, read_segments, segment_steps, SegmentConfig,
    SessionCursor,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let normalizer = create_normalizer("claude-code");
    let raw_lines = [
        r#"{"type":"user","timestamp":"2026-12-25T10:00:00Z","message":{"role":"user","content":"Hello"}}"#,
        r#"{"type":"assistant","timestamp":"2026-12-25T10:00:01Z","message":{"role":"assistant","model":"claude-sonnet-4","content":[{"type":"text","text":"Hi there!"}],"usage":{"input_tokens":12,"output_tokens":5}}}"#,
    ];

    let mut steps: Vec<NormalizedStep> = Vec::new();
    let mut metadata = SessionMetadata::default();
    for line in raw_lines {
        let parsed = normalizer.parse_line(line)?;
        if let Some(meta) = parsed.metadata {
            metadata.merge_from(&meta);
        }
        steps.extend(parsed.steps);
    }

    let mut cursor = SessionCursor::new("claude-code", "sess-1");
    let segments = segment_steps(steps, &metadata, &mut cursor, &SegmentConfig::default())?;

    // 1. Append to a staging Lance dataset and get exact (uri, row_offset, lance_version) receipts.
    let staging_receipts = append_segments("/tmp/staging.lance", &segments).await?;
    println!("staged {} segment(s): {:?}", staging_receipts.len(), staging_receipts);

    // 2. Promote clean (non-quarantined) segments to a compacted Lance dataset.
    let compacted_receipts =
        compact_staging_to_target("/tmp/staging.lance", "/tmp/compacted.lance", true).await?;
    println!("compacted {} segment(s)", compacted_receipts.len());

    // 3. Read validated ATIF-v1.8 segments back from Lance.
    let stored = read_segments("/tmp/compacted.lance").await?;
    assert_eq!(stored, segments);
    Ok(())
}
```

## Arrow / Lance Schema

Each row in the Lance dataset represents one immutable `TraceSegment`:

| Column Group | Columns |
|---|---|
| Identity & Range | `trajectory_id` (`Utf8`), `trial_id` (`Utf8`), `job_id` (`Utf8`), `user_id` (`Utf8?`), `harness` (`Utf8`), `session_id` (`Utf8`), `segment_idx` (`Int32`), `step_start` (`Int32`), `step_end` (`Int32`), `step_count` (`Int32`) |
| Session Context | `model_name` (`Utf8?`), `workspace_uri` (`Utf8?`), `git_repo` (`Utf8?`), `git_branch` (`Utf8?`), `first_event_ts` (`Utf8?`), `last_event_ts` (`Utf8?`) |
| Aggregated Metrics | `total_input_tokens` (`Int64?`), `total_cached_tokens` (`Int64?`), `total_output_tokens` (`Int64?`), `total_cost_usd` (`Float64?`) |
| Governance | `redaction_version` (`Utf8`), `redaction_hits` (`Int32`), `quarantined` (`Boolean`), `quarantine_reason` (`Utf8?`), `opt_in_training` (`Boolean`) |
| ATIF Payload | `schema_version` (`Utf8`), `atif_trajectory_json` (`LargeUtf8`) |

## License

MIT — see [`LICENSE`](LICENSE).
