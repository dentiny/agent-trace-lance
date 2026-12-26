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

/// Policy controlling when and how staged segments are promoted and compacted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionPolicy {
    /// Minimum number of eligible (new, non-quarantined) segments required before triggering
    /// promotion and compaction (must be `>= 1`).
    pub min_segments_to_compact: usize,
    /// Whether segments marked `quarantined = true` are skipped during promotion.
    pub exclude_quarantined: bool,
    /// Optional override for Lance's `CompactionOptions::target_rows_per_fragment`.
    pub target_rows_per_fragment: Option<usize>,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            min_segments_to_compact: 1,
            exclude_quarantined: true,
            target_rows_per_fragment: None,
        }
    }
}

impl CompactionPolicy {
    /// Returns `true` when `pending_segments` meets the configured compaction trigger threshold.
    pub const fn should_compact(&self, pending_segments: usize) -> bool {
        pending_segments > 0 && pending_segments >= self.min_segments_to_compact
    }

    fn validate(&self) -> Result<()> {
        if self.min_segments_to_compact == 0 {
            return Err(LanceTraceError::InvalidInput(
                "CompactionPolicy::min_segments_to_compact must be >= 1".to_owned(),
            ));
        }
        if self.target_rows_per_fragment == Some(0) {
            return Err(LanceTraceError::InvalidInput(
                "CompactionPolicy::target_rows_per_fragment must be >= 1 when set".to_owned(),
            ));
        }
        Ok(())
    }

    fn to_compaction_options(&self) -> Option<CompactionOptions> {
        self.target_rows_per_fragment.map(|rows| CompactionOptions {
            target_rows_per_fragment: rows,
            ..CompactionOptions::default()
        })
    }
}

const TRAJECTORY_ID_FILTER_CHUNK_SIZE: usize = 512;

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

/// Scan and decode only the [`TraceSegment`]s whose `trajectory_id` appears in `trajectory_ids`.
///
/// Large ID slices are automatically chunked into bounded SQL `IN (...)` predicates.
/// Passing an empty slice is a no-op and returns an empty `Vec`.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `target.uri` is blank or decoded columns are
/// invalid, or propagates Lance/JSON/ATIF errors.
pub async fn read_segments_by_ids(
    target: impl Into<LanceTarget>,
    trajectory_ids: &[String],
) -> Result<Vec<TraceSegment>> {
    let target = target.into();
    target.validate("uri")?;
    if trajectory_ids.is_empty() {
        return Ok(Vec::new());
    }

    let dataset = target.open_dataset().await?;
    let mut segments = Vec::new();
    for chunk in trajectory_ids.chunks(TRAJECTORY_ID_FILTER_CHUNK_SIZE) {
        let filter_sql = build_trajectory_id_in_filter(chunk);
        let mut scanner = dataset.scan();
        scanner.filter(&filter_sql)?;
        let mut stream = scanner.try_into_stream().await?;
        while let Some(batch) = stream.try_next().await? {
            segments.extend(record_batch_to_segments(&batch)?);
        }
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
/// dataset (`target`) according to `policy`.
///
/// - When `trajectory_ids` is `Some(ids)`, only those specific IDs are scanned from `staging`
///   (O(delta) instead of scanning the entire staging table).
/// - When `trajectory_ids` is `None`, all rows in `staging` are considered.
/// - Segments already present in `target` (by `trajectory_id`) and, when
///   `policy.exclude_quarantined` is `true`, quarantined segments are skipped.
/// - If the number of eligible segments is below `policy.min_segments_to_compact`, promotion is
///   skipped and an empty `Vec` is returned.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if either URI is blank/identical or `policy` is
/// invalid, or propagates Lance/Arrow/ATIF errors from reading, appending, or compacting.
pub async fn promote_segments_to_target(
    staging: impl Into<LanceTarget>,
    target: impl Into<LanceTarget>,
    trajectory_ids: Option<&[String]>,
    policy: &CompactionPolicy,
) -> Result<Vec<WrittenSegmentReceipt>> {
    policy.validate()?;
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

    let staging_segments = match trajectory_ids {
        Some([]) => return Ok(Vec::new()),
        Some(ids) => read_segments_by_ids(&staging, ids).await?,
        None => read_segments(&staging).await?,
    };

    let mut seen_ids = load_existing_trajectory_ids(&target).await?;
    let mut to_promote = Vec::new();
    for seg in staging_segments {
        if policy.exclude_quarantined && seg.quarantined {
            continue;
        }
        if seen_ids.insert(seg.trajectory_id.clone()) {
            to_promote.push(seg);
        }
    }

    if !policy.should_compact(to_promote.len()) {
        return Ok(Vec::new());
    }

    let mut receipts = append_segments(&target, &to_promote).await?;
    let report = compact_dataset(&target, policy.to_compaction_options()).await?;
    for receipt in &mut receipts {
        receipt.lance_version = report.lance_version;
    }
    Ok(receipts)
}

/// Promote all eligible segments from `staging` into `target` using default
/// [`CompactionPolicy`] thresholds (`min_segments_to_compact = 1`).
///
/// Convenience wrapper around [`promote_segments_to_target`].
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
    let policy = CompactionPolicy {
        exclude_quarantined,
        ..CompactionPolicy::default()
    };
    promote_segments_to_target(staging, target, None, &policy).await
}

fn build_trajectory_id_in_filter(ids: &[String]) -> String {
    let mut sql = String::from("trajectory_id IN (");
    for (idx, id) in ids.iter().enumerate() {
        if idx > 0 {
            sql.push_str(", ");
        }
        sql.push('\'');
        for ch in id.chars() {
            if ch == '\'' {
                sql.push_str("''");
            } else {
                sql.push(ch);
            }
        }
        sql.push('\'');
    }
    sql.push(')');
    sql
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

    #[test]
    fn compaction_policy_threshold_and_filter_escaping() {
        let policy = CompactionPolicy {
            min_segments_to_compact: 3,
            exclude_quarantined: true,
            target_rows_per_fragment: Some(10_000),
        };
        assert!(!policy.should_compact(0));
        assert!(!policy.should_compact(2));
        assert!(policy.should_compact(3));
        assert!(policy.validate().is_ok());
        assert_eq!(
            policy
                .to_compaction_options()
                .unwrap()
                .target_rows_per_fragment,
            10_000
        );

        let bad = CompactionPolicy {
            min_segments_to_compact: 0,
            ..CompactionPolicy::default()
        };
        assert!(bad.validate().is_err());

        let sql = build_trajectory_id_in_filter(&[
            "claude-code:s1:0".to_owned(),
            "custom:it's-quoted:1".to_owned(),
        ]);
        assert_eq!(
            sql,
            "trajectory_id IN ('claude-code:s1:0', 'custom:it''s-quoted:1')"
        );
    }
}
