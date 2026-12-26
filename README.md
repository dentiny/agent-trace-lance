# agent-trace-lance

Pure safe Rust library (`unsafe_code = "forbid"`) for segmenting [`agent-trace-core`](https://crates.io/crates/agent-trace-core) ATIF-v1.8 coding-agent trajectories, encoding them into Apache Arrow `RecordBatch`es, and persisting/compacting them in [Lance](https://crates.io/crates/lance) datasets.

Part of the `agent-trace` stack:
- [`agent-trace-tail`](https://crates.io/crates/agent-trace-tail) — discover local agent logs and incrementally tail JSONL deltas
- [`agent-trace-core`](https://crates.io/crates/agent-trace-core) — normalize multi-harness JSONL into validated ATIF-v1.8 trajectories
- **`agent-trace-lance`** — chunk trajectories into immutable segments, append to Lance datasets, and compact fragments via Lance SDK

## Installation

Add `agent-trace-lance` (and `agent-trace-core` + `tokio`) to `Cargo.toml` (MSRV: Rust `1.95`):

```toml
[dependencies]
agent-trace-core = "0.1"
agent-trace-lance = "0.1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

### Optional Cloud Storage Features

By default (`default = []`), `agent-trace-lance` builds with local filesystem support only and does not pull cloud SDKs. Enable cloud object-store backends as needed:

| Feature | Target URIs |
| --- | --- |
| `aws` | `s3://bucket/path/to/dataset.lance` |
| `gcp` | `gs://bucket/path/to/dataset.lance` |
| `azure` | `az://container/path/to/dataset.lance` |

```toml
[dependencies]
agent-trace-lance = { version = "0.1", features = ["aws"] }
```

## Usage Guide

### 1. Quick Start: Normalize, Segment, Append, and Read Back

```rust
use agent_trace_core::{create_normalizer, NormalizedStep, SessionMetadata};
use agent_trace_lance::{
    append_segments, read_segments, segment_steps, SegmentConfig, SessionCursor,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Normalize raw harness JSONL lines into ATIF steps + session metadata.
    let normalizer = create_normalizer("claude-code");
    let raw_lines = [
        r#"{"type":"user","timestamp":"2026-12-25T10:00:00Z","cwd":"/repo","message":{"role":"user","content":"Hello"}}"#,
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

    // 2. Chunk steps into immutable TraceSegments and advance the session cursor.
    let mut cursor = SessionCursor::new("claude-code", "sess-1");
    let segments = segment_steps(steps, &metadata, &mut cursor, &SegmentConfig::default())?;

    // 3. Create (first run) or append (subsequent runs) to a Lance dataset.
    let receipts = append_segments("/tmp/traces.lance", &segments).await?;
    for r in &receipts {
        println!(
            "written {} -> {} (row {}, version {})",
            r.trajectory_id, r.lance_uri, r.row_offset, r.lance_version
        );
    }

    // 4. Read validated ATIF-v1.8 segments back from Lance.
    let stored = read_segments("/tmp/traces.lance").await?;
    assert_eq!(stored, segments);
    Ok(())
}
```

### 2. Resumable Incremental Sync Across Runs

`SessionCursor` implements `Serialize` / `Deserialize`, so you can persist it in DuckDB, SQLite, or JSON between runs. On the next poll, only newly appended steps are segmented with contiguous session-global `segment_idx` and `step_start..=step_end` columns, while each segment's standalone `atif_trajectory_json` uses strict 1-based ATIF-v1.8 `step_id`s (`1..=step_count`):

```rust
use agent_trace_core::{NormalizedStep, SessionMetadata};
use agent_trace_lance::{append_segments, segment_steps, SegmentConfig, SessionCursor};

async fn sync_batch(
    new_steps: Vec<NormalizedStep>,
    metadata: &SessionMetadata,
    cursor: &mut SessionCursor,
    dataset_uri: &str,
) -> agent_trace_lance::Result<()> {
    let config = SegmentConfig {
        max_steps_per_segment: 50,
        // Optional soft byte budget per segment (oversized single steps are kept intact).
        max_bytes_per_segment: Some(2 * 1024 * 1024),
        user_id: Some("alice".to_owned()),
        redaction_version: "v1".to_owned(),
        opt_in_training: true,
        ..SegmentConfig::default()
    };

    // `cursor` is only mutated if all segments build and validate cleanly.
    let segments = segment_steps(new_steps, metadata, cursor, &config)?;
    let receipts = append_segments(dataset_uri, &segments).await?;

    // Persist `receipts` (trajectory_id, lance_uri, row_offset, lance_version)
    // and the updated `cursor` (flushed_step_idx, next_segment_idx) to your state DB.
    let _ = receipts;
    Ok(())
}
```

### 3. Cloud URIs (`LanceTarget`) & Native Lance SDK Compaction

Pass explicit cloud credentials (for example translated from DuckDB `CREATE SECRET` without mutating process environment variables) via `LanceTarget`, and delegate fragment compaction directly to Lance SDK via `compact_dataset`:

```rust
use std::collections::HashMap;

use agent_trace_lance::{
    append_segments, compact_dataset, CompactionOptions, LanceTarget, TraceSegment,
};

async fn write_and_compact_s3(segments: &[TraceSegment]) -> agent_trace_lance::Result<()> {
    // Pass explicit S3 credentials via `LanceTarget` (requires `features = ["aws"]`).
    let target = LanceTarget::new("s3://my-bucket/traces.lance").with_storage_options(
        HashMap::from([
            ("aws_access_key_id".to_owned(), "AKIA...".to_owned()),
            ("aws_secret_access_key".to_owned(), "...".to_owned()),
            ("aws_region".to_owned(), "us-west-2".to_owned()),
        ]),
    );

    append_segments(&target, segments).await?;

    // Delegate compaction directly to Lance SDK's `compact_files`.
    let opts = CompactionOptions {
        target_rows_per_fragment: 100_000,
        ..CompactionOptions::default()
    };
    let report = compact_dataset(&target, Some(opts)).await?;
    println!(
        "compacted {} -> {} fragments (version {})",
        report.fragments_removed, report.fragments_added, report.lance_version
    );
    Ok(())
}
```

### 4. End-to-End with `agent-trace-tail` + `agent-trace-core`

Combine all three crates for continuous local coding-agent collection into Lance:

```rust
use std::collections::HashMap;

use agent_trace_core::{create_normalizer, NormalizedStep, SessionMetadata, TraceNormalizer};
use agent_trace_lance::{append_segments, segment_steps, SegmentConfig, SessionCursor};
use agent_trace_tail::{discover_streams, read_deltas, FileWatermarkState};

async fn poll_once(
    watermarks: &mut HashMap<String, FileWatermarkState>,
    cursors: &mut HashMap<(String, String), SessionCursor>,
    dataset_uri: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let streams = discover_streams(None, None, None)?;
    let batch = read_deltas(&streams, watermarks)?;
    for wm in batch.updated_watermarks {
        watermarks.insert(wm.file_key.clone(), wm);
    }

    let mut normalizers: HashMap<String, Box<dyn TraceNormalizer>> = HashMap::new();
    let mut per_session: HashMap<(String, String), (Vec<NormalizedStep>, SessionMetadata)> =
        HashMap::new();

    for delta in &batch.lines {
        let normalizer = normalizers
            .entry(delta.harness.clone())
            .or_insert_with(|| create_normalizer(&delta.harness));
        if let Ok(parsed) = normalizer.parse_line(&delta.line) {
            let entry = per_session
                .entry((delta.harness.clone(), delta.session_id.clone()))
                .or_default();
            if let Some(meta) = parsed.metadata {
                entry.1.merge_from(&meta);
            }
            entry.0.extend(parsed.steps);
        }
    }

    let config = SegmentConfig::default();
    for ((harness, session_id), (steps, metadata)) in per_session {
        let cursor = cursors
            .entry((harness.clone(), session_id.clone()))
            .or_insert_with(|| SessionCursor::new(harness, session_id));
        let segments = segment_steps(steps, &metadata, cursor, &config)?;
        append_segments(dataset_uri, &segments).await?;
    }
    Ok(())
}
```

### 5. Direct Apache Arrow Interop

If you want to feed segments into DataFusion, DuckDB, or another Arrow consumer without going through Lance I/O:

```rust
use agent_trace_lance::{
    record_batch_to_segments, segment_arrow_schema, segments_to_record_batch, TraceSegment,
};

fn arrow_roundtrip(segments: &[TraceSegment]) -> agent_trace_lance::Result<()> {
    let schema = segment_arrow_schema();
    let batch = segments_to_record_batch(segments)?;
    assert_eq!(batch.schema(), schema);

    let decoded = record_batch_to_segments(&batch)?;
    assert_eq!(decoded, segments);
    Ok(())
}
```

## API Overview

| Function | Purpose |
| --- | --- |
| `segment_steps(steps, metadata, cursor, config)` | Chunk `NormalizedStep`s into validated `TraceSegment`s and atomically advance `SessionCursor` |
| `segment_arrow_schema()` | Return the cached 27-column Arrow `Schema` |
| `segments_to_record_batch(segments)` | Encode `&[TraceSegment]` into an Arrow `RecordBatch` |
| `record_batch_to_segments(batch)` | Decode an Arrow `RecordBatch` back into validated `Vec<TraceSegment>` |
| `append_segments(target, segments)` | Create or append segments to a Lance dataset and return `Vec<WrittenSegmentReceipt>` |
| `dataset_stats(target)` | Inspect manifest metadata (`lance_version`, `row_count`, `fragment_count`) without scanning rows |
| `read_segments(target)` | Stream and decode all `TraceSegment`s from a Lance dataset |
| `compact_dataset(target, options)` | Compact fragments in-place via Lance SDK's `compact_files` and return a `CompactionReport` |

## Arrow / Lance Schema

Each row in the Lance dataset represents one immutable `TraceSegment`:

| Column Group | Columns |
| --- | --- |
| Identity & Range | `trajectory_id` (`Utf8`), `trial_id` (`Utf8`), `job_id` (`Utf8`), `user_id` (`Utf8?`), `harness` (`Utf8`), `session_id` (`Utf8`), `segment_idx` (`Int32`), `step_start` (`Int32`), `step_end` (`Int32`), `step_count` (`Int32`) |
| Session Context | `model_name` (`Utf8?`), `workspace_uri` (`Utf8?`), `git_repo` (`Utf8?`), `git_branch` (`Utf8?`), `first_event_ts` (`Utf8?`), `last_event_ts` (`Utf8?`) |
| Aggregated Metrics | `total_input_tokens` (`Int64?`), `total_cached_tokens` (`Int64?`), `total_output_tokens` (`Int64?`), `total_cost_usd` (`Float64?`) |
| Governance | `redaction_version` (`Utf8`), `redaction_hits` (`Int32`), `quarantined` (`Boolean`), `quarantine_reason` (`Utf8?`), `opt_in_training` (`Boolean`) |
| ATIF Payload | `schema_version` (`Utf8`), `atif_trajectory_json` (`LargeUtf8`) |

## License

MIT — see [`LICENSE`](LICENSE).
