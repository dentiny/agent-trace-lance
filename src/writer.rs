//! Lance dataset persistence, scanning, and native Lance SDK compaction for ATIF segments.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use arrow_array::RecordBatchIterator;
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

/// Lightweight metadata snapshot of an existing Lance dataset for compaction triggers and
/// status reporting without scanning segment rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DatasetStats {
    /// Current committed Lance dataset version.
    pub lance_version: u64,
    /// Total number of segment rows currently stored in the dataset.
    pub row_count: usize,
    /// Total number of data fragments currently backing the dataset.
    pub fragment_count: usize,
}

/// Summary returned after compacting fragments via Lance's native `compact_files`.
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

/// Return lightweight manifest statistics for an existing Lance dataset at `target`, or `Ok(None)`
/// if the dataset has not been created yet.
///
/// Reads dataset metadata only (no segment scan), making it suitable for fragment-count
/// compaction triggers and background status checks.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `target.uri` is blank, or
/// [`LanceTraceError::Lance`] if opening or inspecting the dataset fails for reasons other than
/// the dataset not existing yet.
pub async fn dataset_stats(target: impl Into<LanceTarget>) -> Result<Option<DatasetStats>> {
    let target = target.into();
    target.validate("uri")?;
    let dataset = match target.open_dataset().await {
        Ok(ds) => ds,
        Err(lance::Error::DatasetNotFound { .. } | lance::Error::NotFound { .. }) => {
            return Ok(None);
        }
        Err(err) => return Err(err.into()),
    };

    let row_count = dataset.count_rows(None).await?;
    let fragment_count = dataset.count_fragments();
    Ok(Some(DatasetStats {
        lance_version: dataset.version_id(),
        row_count,
        fragment_count,
    }))
}

/// Compact fragments in-place on an existing Lance dataset via Lance's native `compact_files`.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lance_target_debug_redacts_secret_values_and_builds_store_params() {
        let plain = LanceTarget::from("/tmp/local.lance");
        assert!(plain.object_store_params().is_none());

        let cloud = LanceTarget::new("s3://bucket/traces.lance")
            .with_option("aws_access_key_id", "AKIA_FAKE")
            .with_option("aws_secret_access_key", "super-secret-value")
            .with_option("aws_region", "us-west-2");

        assert!(cloud.object_store_params().is_some());
        let debug_str = format!("{cloud:?}");
        assert!(debug_str.contains("s3://bucket/traces.lance"));
        assert!(debug_str.contains("aws_access_key_id"));
        assert!(debug_str.contains("aws_secret_access_key"));
        assert!(!debug_str.contains("super-secret-value"));
        assert!(!debug_str.contains("AKIA_FAKE"));
    }
}
