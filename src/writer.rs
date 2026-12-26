//! Lance dataset persistence, scanning, and fragment/staging compaction for ATIF segments.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use arrow_array::{Array, RecordBatchIterator, StringArray};
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::optimize::{compact_files, CompactionOptions};
use lance::dataset::{WriteMode, WriteParams};
use lance::io::{ObjectStoreParams, StorageOptionsAccessor};
use lance::Dataset;
use serde::{Deserialize, Serialize};

use crate::error::{LanceTraceError, Result};
use crate::schema::{record_batch_to_segments, segments_to_record_batch};
use crate::segment::TraceSegment;

/// Destination Lance dataset URI paired with optional object-store credentials / configuration.
///
/// Implements `From<&str>` and `From<String>`, so local paths can be passed directly while cloud
/// targets (`s3://`, `gs://`, `az://`) can supply explicit `storage_options` (for example
/// translated from `DuckDB` `CREATE SECRET` credentials) without relying on process environment
/// variables.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanceTarget {
    /// Local filesystem path or cloud object-store URI (`s3://...`, `gs://...`, `az://...`).
    pub uri: String,
    /// Object-store configuration key/value pairs forwarded to Lance's [`ObjectStoreParams`]
    /// (e.g. `aws_access_key_id`, `aws_secret_access_key`, `aws_region`, `aws_endpoint`,
    /// `allow_http`).
    #[serde(default)]
    pub storage_options: HashMap<String, String>,
}

impl LanceTarget {
    /// Create a target pointing at `uri` with no explicit storage options.
    pub fn new(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            storage_options: HashMap::new(),
        }
    }

    /// Replace this target's `storage_options` map.
    #[must_use]
    pub fn with_storage_options(mut self, options: HashMap<String, String>) -> Self {
        self.storage_options = options;
        self
    }

    /// Insert a single object-store option key/value pair.
    #[must_use]
    pub fn with_option(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.storage_options.insert(key.into(), value.into());
        self
    }

    fn validate(&self, name: &str) -> Result<()> {
        if self.uri.trim().is_empty() {
            return Err(LanceTraceError::InvalidInput(format!(
                "{name} must not be empty"
            )));
        }
        Ok(())
    }

    fn object_store_params(&self) -> Option<ObjectStoreParams> {
        if self.storage_options.is_empty() {
            return None;
        }
        Some(ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                self.storage_options.clone(),
            ))),
            ..ObjectStoreParams::default()
        })
    }

    async fn open_dataset(&self) -> std::result::Result<Dataset, lance::Error> {
        let mut builder = DatasetBuilder::from_uri(&self.uri);
        if !self.storage_options.is_empty() {
            builder = builder.with_storage_options(self.storage_options.clone());
        }
        builder.load().await
    }
}

impl fmt::Debug for LanceTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut keys: Vec<&str> = self.storage_options.keys().map(String::as_str).collect();
        keys.sort_unstable();
        f.debug_struct("LanceTarget")
            .field("uri", &self.uri)
            .field("storage_option_keys", &keys)
            .finish()
    }
}

impl From<&str> for LanceTarget {
    fn from(uri: &str) -> Self {
        Self::new(uri)
    }
}

impl From<String> for LanceTarget {
    fn from(uri: String) -> Self {
        Self::new(uri)
    }
}

impl From<&String> for LanceTarget {
    fn from(uri: &String) -> Self {
        Self::new(uri.as_str())
    }
}

impl From<&Self> for LanceTarget {
    fn from(target: &Self) -> Self {
        target.clone()
    }
}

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

/// Create (if absent) or append `segments` into a Lance dataset at `target`.
///
/// Accepts either a plain URI string (`&str` / `String`) or a [`LanceTarget`] carrying explicit
/// `storage_options`. Returns one [`WrittenSegmentReceipt`] per input segment in input order.
/// Passing an empty slice is a no-op and returns an empty `Vec`.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `target.uri` is blank or row counts overflow,
/// [`LanceTraceError::Core`] / [`LanceTraceError::Arrow`] if encoding fails, or
/// [`LanceTraceError::Lance`] if dataset I/O fails.
pub async fn append_segments(
    target: impl Into<LanceTarget>,
    segments: &[TraceSegment],
) -> Result<Vec<WrittenSegmentReceipt>> {
    let target = target.into();
    target.validate("uri")?;
    if segments.is_empty() {
        return Ok(Vec::new());
    }

    // Validate and encode all segments before touching the dataset on disk.
    let batch = segments_to_record_batch(segments)?;
    let schema = batch.schema();

    let (mode, base_offset) = match target.open_dataset().await {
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
        store_params: target.object_store_params(),
        ..WriteParams::default()
    };
    let dataset = Dataset::write(reader, &target.uri, Some(params)).await?;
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
            lance_uri: target.uri.clone(),
            row_offset,
            lance_version,
        });
    }

    Ok(receipts)
}

/// Scan and decode all [`TraceSegment`]s from an existing Lance dataset at `target`.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `target.uri` is blank or decoded columns are
/// invalid, [`LanceTraceError::Lance`] if opening or scanning fails, or
/// [`LanceTraceError::Json`] / [`LanceTraceError::Core`] if stored ATIF JSON fails validation.
pub async fn read_segments(target: impl Into<LanceTarget>) -> Result<Vec<TraceSegment>> {
    let target = target.into();
    target.validate("uri")?;
    let dataset = target.open_dataset().await?;
    let mut stream = dataset.scan().try_into_stream().await?;

    let mut segments = Vec::new();
    while let Some(batch) = stream.try_next().await? {
        segments.extend(record_batch_to_segments(&batch)?);
    }
    Ok(segments)
}

/// Compact small fragments in-place on an existing Lance dataset at `target`.
///
/// When `options` is `None`, Lance's default [`CompactionOptions`] are used.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `target.uri` is blank, or
/// [`LanceTraceError::Lance`] if opening or compacting the dataset fails.
pub async fn compact_dataset(
    target: impl Into<LanceTarget>,
    options: Option<CompactionOptions>,
) -> Result<CompactionReport> {
    let target = target.into();
    target.validate("uri")?;
    let mut dataset = target.open_dataset().await?;
    let metrics = compact_files(&mut dataset, options.unwrap_or_default(), None).await?;

    Ok(CompactionReport {
        fragments_removed: metrics.fragments_removed,
        fragments_added: metrics.fragments_added,
        files_removed: metrics.files_removed,
        files_added: metrics.files_added,
        lance_version: dataset.version_id(),
    })
}

/// Promote segments from a staging Lance dataset (`staging`) into a compacted target Lance
/// dataset (`target`), deduplicating by `trajectory_id` and optionally excluding quarantined
/// segments.
///
/// After appending newly promoted segments into `target`, an in-place fragment compaction is
/// executed on `target` and each returned [`WrittenSegmentReceipt`] reflects the latest
/// `lance_version`.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if either URI is blank or identical, or propagates
/// Lance/Arrow/ATIF errors from reading, appending, or compacting.
pub async fn compact_staging_to_target(
    staging: impl Into<LanceTarget>,
    target: impl Into<LanceTarget>,
    exclude_quarantined: bool,
) -> Result<Vec<WrittenSegmentReceipt>> {
    let staging = staging.into();
    let target = target.into();
    staging.validate("staging_uri")?;
    target.validate("target_uri")?;
    if staging.uri.trim() == target.uri.trim() {
        return Err(LanceTraceError::InvalidInput(
            "staging_uri and target_uri must be distinct; use compact_dataset for in-place compaction"
                .to_owned(),
        ));
    }

    let staging_segments = read_segments(&staging).await?;
    let mut seen_ids = load_existing_trajectory_ids(&target).await?;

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

    let mut receipts = append_segments(&target, &to_promote).await?;
    let report = compact_dataset(&target, None).await?;
    for receipt in &mut receipts {
        receipt.lance_version = report.lance_version;
    }
    Ok(receipts)
}

async fn load_existing_trajectory_ids(target: &LanceTarget) -> Result<HashSet<String>> {
    let dataset = match target.open_dataset().await {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lance_target_debug_redacts_secret_values_and_builds_store_params() {
        let plain = LanceTarget::from("/tmp/local.lance");
        assert!(plain.object_store_params().is_none());

        let cloud = LanceTarget::new("s3://bucket/staging.lance")
            .with_option("aws_access_key_id", "AKIA_FAKE")
            .with_option("aws_secret_access_key", "super-secret-value")
            .with_option("aws_region", "us-west-2");

        assert!(cloud.object_store_params().is_some());
        let debug_str = format!("{cloud:?}");
        assert!(debug_str.contains("s3://bucket/staging.lance"));
        assert!(debug_str.contains("aws_access_key_id"));
        assert!(debug_str.contains("aws_secret_access_key"));
        assert!(!debug_str.contains("super-secret-value"));
        assert!(!debug_str.contains("AKIA_FAKE"));
    }
}
