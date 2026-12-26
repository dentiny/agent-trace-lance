//! Lance dataset persistence, scanning, and fragment/staging compaction for ATIF segments.

use std::collections::HashSet;

use arrow_array::{Array, RecordBatchIterator, StringArray};
use futures::TryStreamExt;
use lance::dataset::optimize::{compact_files, CompactionOptions};
use lance::dataset::{WriteMode, WriteParams};
use lance::Dataset;
use serde::{Deserialize, Serialize};

use crate::error::{LanceTraceError, Result};
use crate::schema::{record_batch_to_segments, segments_to_record_batch};
use crate::segment::TraceSegment;

/// Location receipt returned after persisting a [`TraceSegment`] into a Lance dataset.
///
/// Maps directly to `agent_sessions.segments.{staging,compacted}_lance_{uri,row_offset,ver}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenSegmentReceipt {
    /// Segment `trajectory_id` that was written.
    pub trajectory_id: String,
    /// 0-based `segment_idx` within `(harness, session_id)`.
    pub segment_idx: i32,
    /// Destination Lance dataset URI.
    pub lance_uri: String,
    /// 0-based row offset of this segment in the destination Lance dataset.
    pub row_offset: i64,
    /// Committed Lance dataset version containing this write.
    pub lance_version: u64,
}

/// Summary returned after compacting fragments inside a Lance dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CompactionReport {
    /// Number of small fragments rewritten/removed.
    pub fragments_removed: usize,
    /// Number of consolidated fragments added.
    pub fragments_added: usize,
    /// Number of data/deletion files removed.
    pub files_removed: usize,
    /// Number of data files created.
    pub files_added: usize,
    /// Dataset version after compaction (unchanged when no compaction was required).
    pub lance_version: u64,
}

/// Create (if absent) or append `segments` into a Lance dataset at `uri`.
///
/// Returns one [`WrittenSegmentReceipt`] per input segment in input order.
/// Passing an empty slice is a no-op and returns an empty `Vec`.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `uri` is blank or row counts overflow,
/// [`LanceTraceError::Core`] / [`LanceTraceError::Arrow`] if encoding fails, or
/// [`LanceTraceError::Lance`] if dataset I/O fails.
pub async fn append_segments(
    uri: &str,
    segments: &[TraceSegment],
) -> Result<Vec<WrittenSegmentReceipt>> {
    validate_uri(uri, "uri")?;
    if segments.is_empty() {
        return Ok(Vec::new());
    }

    // Validate and encode all segments before touching the dataset on disk.
    let batch = segments_to_record_batch(segments)?;
    let schema = batch.schema();

    let (mode, base_offset) = match Dataset::open(uri).await {
        Ok(existing) => {
            let count = existing.count_rows(None).await?;
            let base = i64::try_from(count).map_err(|_| {
                LanceTraceError::InvalidInput("dataset row count exceeds i64::MAX".to_owned())
            })?;
            (WriteMode::Append, base)
        }
        Err(lance::Error::DatasetNotFound { .. } | lance::Error::NotFound { .. }) => {
            (WriteMode::Create, 0)
        }
        Err(err) => return Err(err.into()),
    };

    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let params = WriteParams {
        mode,
        ..WriteParams::default()
    };
    let dataset = Dataset::write(reader, uri, Some(params)).await?;
    let lance_version = dataset.version_id();

    let mut receipts = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        let delta = i64::try_from(idx).map_err(|_| {
            LanceTraceError::InvalidInput("segment batch index exceeds i64::MAX".to_owned())
        })?;
        let row_offset = base_offset
            .checked_add(delta)
            .ok_or_else(|| LanceTraceError::InvalidInput("row_offset overflow".to_owned()))?;
        receipts.push(WrittenSegmentReceipt {
            trajectory_id: seg.trajectory_id.clone(),
            segment_idx: seg.segment_idx,
            lance_uri: uri.to_owned(),
            row_offset,
            lance_version,
        });
    }

    Ok(receipts)
}

/// Scan and decode all [`TraceSegment`]s from an existing Lance dataset at `uri`.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `uri` is blank or decoded columns are invalid,
/// [`LanceTraceError::Lance`] if opening or scanning fails, or [`LanceTraceError::Json`] /
/// [`LanceTraceError::Core`] if stored ATIF JSON fails validation.
pub async fn read_segments(uri: &str) -> Result<Vec<TraceSegment>> {
    validate_uri(uri, "uri")?;
    let dataset = Dataset::open(uri).await?;
    let mut stream = dataset.scan().try_into_stream().await?;

    let mut segments = Vec::new();
    while let Some(batch) = stream.try_next().await? {
        segments.extend(record_batch_to_segments(&batch)?);
    }
    Ok(segments)
}

/// Compact small fragments in-place on an existing Lance dataset at `uri`.
///
/// When `options` is `None`, Lance's default [`CompactionOptions`] are used.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `uri` is blank, or [`LanceTraceError::Lance`]
/// if opening or compacting the dataset fails.
pub async fn compact_dataset(
    uri: &str,
    options: Option<CompactionOptions>,
) -> Result<CompactionReport> {
    validate_uri(uri, "uri")?;
    let mut dataset = Dataset::open(uri).await?;
    let metrics = compact_files(&mut dataset, options.unwrap_or_default(), None).await?;

    Ok(CompactionReport {
        fragments_removed: metrics.fragments_removed,
        fragments_added: metrics.fragments_added,
        files_removed: metrics.files_removed,
        files_added: metrics.files_added,
        lance_version: dataset.version_id(),
    })
}

/// Promote segments from a staging Lance dataset (`staging_uri`) into a compacted target Lance
/// dataset (`target_uri`), deduplicating by `trajectory_id` and optionally excluding quarantined
/// segments.
///
/// After appending newly promoted segments into `target_uri`, an in-place fragment compaction is
/// executed on `target_uri` and each returned [`WrittenSegmentReceipt`] reflects the latest
/// `lance_version`.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if either URI is blank or identical, or propagates
/// Lance/Arrow/ATIF errors from reading, appending, or compacting.
pub async fn compact_staging_to_target(
    staging_uri: &str,
    target_uri: &str,
    exclude_quarantined: bool,
) -> Result<Vec<WrittenSegmentReceipt>> {
    validate_uri(staging_uri, "staging_uri")?;
    validate_uri(target_uri, "target_uri")?;
    if staging_uri.trim() == target_uri.trim() {
        return Err(LanceTraceError::InvalidInput(
            "staging_uri and target_uri must be distinct; use compact_dataset for in-place compaction"
                .to_owned(),
        ));
    }

    let staging_segments = read_segments(staging_uri).await?;
    let mut seen_ids = load_existing_trajectory_ids(target_uri).await?;

    let mut to_promote = Vec::new();
    for seg in staging_segments {
        if exclude_quarantined && seg.quarantined {
            continue;
        }
        if seen_ids.insert(seg.trajectory_id.clone()) {
            to_promote.push(seg);
        }
    }

    if to_promote.is_empty() {
        return Ok(Vec::new());
    }

    let mut receipts = append_segments(target_uri, &to_promote).await?;
    let report = compact_dataset(target_uri, None).await?;
    for receipt in &mut receipts {
        receipt.lance_version = report.lance_version;
    }
    Ok(receipts)
}

async fn load_existing_trajectory_ids(uri: &str) -> Result<HashSet<String>> {
    let dataset = match Dataset::open(uri).await {
        Ok(ds) => ds,
        Err(lance::Error::DatasetNotFound { .. } | lance::Error::NotFound { .. }) => {
            return Ok(HashSet::new());
        }
        Err(err) => return Err(err.into()),
    };

    let mut scanner = dataset.scan();
    scanner.project(&["trajectory_id"])?;
    let mut stream = scanner.try_into_stream().await?;

    let mut ids = HashSet::new();
    while let Some(batch) = stream.try_next().await? {
        let col = batch
            .column_by_name("trajectory_id")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
            .ok_or_else(|| {
                LanceTraceError::InvalidInput(
                    "target dataset missing Utf8 'trajectory_id' column".to_owned(),
                )
            })?;
        for row in 0..col.len() {
            if !col.is_null(row) {
                ids.insert(col.value(row).to_owned());
            }
        }
    }
    Ok(ids)
}

fn validate_uri(uri: &str, name: &str) -> Result<()> {
    if uri.trim().is_empty() {
        return Err(LanceTraceError::InvalidInput(format!(
            "{name} must not be empty"
        )));
    }
    Ok(())
}
