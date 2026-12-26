//! Apache Arrow schema definition and lossless `TraceSegment` <-> `RecordBatch` conversions.

use std::sync::{Arc, OnceLock};

use agent_trace_core::AtifTrajectory;
use arrow_array::builder::{
    BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, LargeStringBuilder, StringBuilder,
};
use arrow_array::{Array, BooleanArray, Int32Array, LargeStringArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use uuid::Uuid;

use crate::error::{LanceTraceError, Result};
use crate::segment::TraceSegment;

static SEGMENT_SCHEMA: OnceLock<Arc<Schema>> = OnceLock::new();

/// Return the canonical Apache Arrow [`Schema`] for Lance trajectory segment datasets.
pub fn segment_arrow_schema() -> Arc<Schema> {
    Arc::clone(SEGMENT_SCHEMA.get_or_init(|| {
        Arc::new(Schema::new(vec![
            Field::new("trajectory_id", DataType::Utf8, false),
            Field::new("trial_id", DataType::Utf8, false),
            Field::new("job_id", DataType::Utf8, false),
            Field::new("user_id", DataType::Utf8, true),
            Field::new("harness", DataType::Utf8, false),
            Field::new("session_id", DataType::Utf8, false),
            Field::new("segment_idx", DataType::Int32, false),
            Field::new("step_start", DataType::Int32, false),
            Field::new("step_end", DataType::Int32, false),
            Field::new("step_count", DataType::Int32, false),
            Field::new("model_name", DataType::Utf8, true),
            Field::new("workspace_uri", DataType::Utf8, true),
            Field::new("git_repo", DataType::Utf8, true),
            Field::new("git_branch", DataType::Utf8, true),
            Field::new("first_event_ts", DataType::Utf8, true),
            Field::new("last_event_ts", DataType::Utf8, true),
            Field::new("total_input_tokens", DataType::Int64, true),
            Field::new("total_cached_tokens", DataType::Int64, true),
            Field::new("total_output_tokens", DataType::Int64, true),
            Field::new("total_cost_usd", DataType::Float64, true),
            Field::new("redaction_version", DataType::Utf8, false),
            Field::new("redaction_hits", DataType::Int32, false),
            Field::new("quarantined", DataType::Boolean, false),
            Field::new("quarantine_reason", DataType::Utf8, true),
            Field::new("opt_in_training", DataType::Boolean, false),
            Field::new("schema_version", DataType::Utf8, false),
            Field::new("atif_trajectory_json", DataType::LargeUtf8, false),
        ]))
    }))
}

/// Encode a slice of [`TraceSegment`]s into an Arrow [`RecordBatch`] conforming to
/// [`segment_arrow_schema`].
///
/// # Errors
///
/// Returns [`LanceTraceError::Core`] if any segment's ATIF trajectory fails validation or JSON
/// serialization, or [`LanceTraceError::Arrow`] if Arrow `RecordBatch` construction fails.
pub fn segments_to_record_batch(segments: &[TraceSegment]) -> Result<RecordBatch> {
    let n = segments.len();

    let mut trajectory_id = StringBuilder::with_capacity(n, n * 32);
    let mut trial_id = StringBuilder::with_capacity(n, n * 36);
    let mut job_id = StringBuilder::with_capacity(n, n * 36);
    let mut user_id = StringBuilder::with_capacity(n, n * 16);
    let mut harness = StringBuilder::with_capacity(n, n * 12);
    let mut session_id = StringBuilder::with_capacity(n, n * 36);
    let mut segment_idx = Int32Builder::with_capacity(n);
    let mut step_start = Int32Builder::with_capacity(n);
    let mut step_end = Int32Builder::with_capacity(n);
    let mut step_count = Int32Builder::with_capacity(n);
    let mut model_name = StringBuilder::with_capacity(n, n * 24);
    let mut workspace_uri = StringBuilder::with_capacity(n, n * 32);
    let mut git_repo = StringBuilder::with_capacity(n, n * 32);
    let mut git_branch = StringBuilder::with_capacity(n, n * 16);
    let mut first_event_ts = StringBuilder::with_capacity(n, n * 24);
    let mut last_event_ts = StringBuilder::with_capacity(n, n * 24);
    let mut total_input_tokens = Int64Builder::with_capacity(n);
    let mut total_cached_tokens = Int64Builder::with_capacity(n);
    let mut total_output_tokens = Int64Builder::with_capacity(n);
    let mut total_cost_usd = Float64Builder::with_capacity(n);
    let mut redaction_version = StringBuilder::with_capacity(n, n * 8);
    let mut redaction_hits = Int32Builder::with_capacity(n);
    let mut quarantined = BooleanBuilder::with_capacity(n);
    let mut quarantine_reason = StringBuilder::with_capacity(n, n * 16);
    let mut opt_in_training = BooleanBuilder::with_capacity(n);
    let mut schema_version = StringBuilder::with_capacity(n, n * 12);
    let mut atif_trajectory_json = LargeStringBuilder::with_capacity(n, n * 256);

    for seg in segments {
        seg.trajectory.validate()?;
        let trajectory_json = seg.trajectory.to_json()?;
        let final_metrics = seg.trajectory.final_metrics.as_ref();

        trajectory_id.append_value(&seg.trajectory_id);
        trial_id.append_value(seg.trial_id.to_string());
        job_id.append_value(seg.job_id.to_string());
        user_id.append_option(seg.user_id.as_deref());
        harness.append_value(&seg.harness);
        session_id.append_value(&seg.session_id);
        segment_idx.append_value(seg.segment_idx);
        step_start.append_value(seg.step_start);
        step_end.append_value(seg.step_end);
        step_count.append_value(seg.step_count);
        model_name.append_option(seg.model_name.as_deref());
        workspace_uri.append_option(seg.workspace_uri.as_deref());
        git_repo.append_option(seg.git_repo.as_deref());
        git_branch.append_option(seg.git_branch.as_deref());
        first_event_ts.append_option(seg.first_event_ts.as_deref());
        last_event_ts.append_option(seg.last_event_ts.as_deref());
        total_input_tokens.append_option(final_metrics.and_then(|m| m.total_prompt_tokens));
        total_cached_tokens.append_option(final_metrics.and_then(|m| m.total_cached_tokens));
        total_output_tokens.append_option(final_metrics.and_then(|m| m.total_completion_tokens));
        total_cost_usd.append_option(final_metrics.and_then(|m| m.total_cost_usd));
        redaction_version.append_value(&seg.redaction_version);
        redaction_hits.append_value(seg.redaction_hits);
        quarantined.append_value(seg.quarantined);
        quarantine_reason.append_option(seg.quarantine_reason.as_deref());
        opt_in_training.append_value(seg.opt_in_training);
        schema_version.append_value(&seg.trajectory.schema_version);
        atif_trajectory_json.append_value(&trajectory_json);
    }

    let columns: Vec<Arc<dyn Array>> = vec![
        Arc::new(trajectory_id.finish()),
        Arc::new(trial_id.finish()),
        Arc::new(job_id.finish()),
        Arc::new(user_id.finish()),
        Arc::new(harness.finish()),
        Arc::new(session_id.finish()),
        Arc::new(segment_idx.finish()),
        Arc::new(step_start.finish()),
        Arc::new(step_end.finish()),
        Arc::new(step_count.finish()),
        Arc::new(model_name.finish()),
        Arc::new(workspace_uri.finish()),
        Arc::new(git_repo.finish()),
        Arc::new(git_branch.finish()),
        Arc::new(first_event_ts.finish()),
        Arc::new(last_event_ts.finish()),
        Arc::new(total_input_tokens.finish()),
        Arc::new(total_cached_tokens.finish()),
        Arc::new(total_output_tokens.finish()),
        Arc::new(total_cost_usd.finish()),
        Arc::new(redaction_version.finish()),
        Arc::new(redaction_hits.finish()),
        Arc::new(quarantined.finish()),
        Arc::new(quarantine_reason.finish()),
        Arc::new(opt_in_training.finish()),
        Arc::new(schema_version.finish()),
        Arc::new(atif_trajectory_json.finish()),
    ];

    Ok(RecordBatch::try_new(segment_arrow_schema(), columns)?)
}

/// Decode an Arrow [`RecordBatch`] back into [`TraceSegment`] values.
///
/// Columns are resolved by name so minor schema projections/reordering remain safe.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if required columns are missing, have unexpected
/// types/nulls, or contain invalid UUIDs; [`LanceTraceError::Json`] if `atif_trajectory_json`
/// fails to parse; or [`LanceTraceError::Core`] if the decoded trajectory fails validation.
pub fn record_batch_to_segments(batch: &RecordBatch) -> Result<Vec<TraceSegment>> {
    let trajectory_id = get_str_col(batch, "trajectory_id")?;
    let trial_id = get_str_col(batch, "trial_id")?;
    let job_id = get_str_col(batch, "job_id")?;
    let user_id = get_str_col(batch, "user_id")?;
    let harness = get_str_col(batch, "harness")?;
    let session_id = get_str_col(batch, "session_id")?;
    let segment_idx = get_i32_col(batch, "segment_idx")?;
    let step_start = get_i32_col(batch, "step_start")?;
    let step_end = get_i32_col(batch, "step_end")?;
    let step_count = get_i32_col(batch, "step_count")?;
    let model_name = get_str_col(batch, "model_name")?;
    let workspace_uri = get_str_col(batch, "workspace_uri")?;
    let git_repo = get_str_col(batch, "git_repo")?;
    let git_branch = get_str_col(batch, "git_branch")?;
    let first_event_ts = get_str_col(batch, "first_event_ts")?;
    let last_event_ts = get_str_col(batch, "last_event_ts")?;
    let redaction_version = get_str_col(batch, "redaction_version")?;
    let redaction_hits = get_i32_col(batch, "redaction_hits")?;
    let quarantined = get_bool_col(batch, "quarantined")?;
    let quarantine_reason = get_str_col(batch, "quarantine_reason")?;
    let opt_in_training = get_bool_col(batch, "opt_in_training")?;
    let atif_trajectory_json = get_any_str_col(batch, "atif_trajectory_json")?;

    let mut segments = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let trial_uuid = parse_uuid(req_str(trial_id, row, "trial_id")?, "trial_id")?;
        let job_uuid = parse_uuid(req_str(job_id, row, "job_id")?, "job_id")?;
        let raw_json = atif_trajectory_json.req_value(row, "atif_trajectory_json")?;
        let trajectory: AtifTrajectory = serde_json::from_str(raw_json)?;
        trajectory.validate()?;

        segments.push(TraceSegment {
            trajectory_id: req_str(trajectory_id, row, "trajectory_id")?.to_owned(),
            trial_id: trial_uuid,
            job_id: job_uuid,
            user_id: opt_str(user_id, row),
            harness: req_str(harness, row, "harness")?.to_owned(),
            session_id: req_str(session_id, row, "session_id")?.to_owned(),
            segment_idx: req_i32(segment_idx, row, "segment_idx")?,
            step_start: req_i32(step_start, row, "step_start")?,
            step_end: req_i32(step_end, row, "step_end")?,
            step_count: req_i32(step_count, row, "step_count")?,
            model_name: opt_str(model_name, row),
            workspace_uri: opt_str(workspace_uri, row),
            git_repo: opt_str(git_repo, row),
            git_branch: opt_str(git_branch, row),
            first_event_ts: opt_str(first_event_ts, row),
            last_event_ts: opt_str(last_event_ts, row),
            redaction_version: req_str(redaction_version, row, "redaction_version")?.to_owned(),
            redaction_hits: req_i32(redaction_hits, row, "redaction_hits")?,
            quarantined: req_bool(quarantined, row, "quarantined")?,
            quarantine_reason: opt_str(quarantine_reason, row),
            opt_in_training: req_bool(opt_in_training, row, "opt_in_training")?,
            trajectory,
        });
    }

    Ok(segments)
}

fn col_by_name<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
    batch
        .column_by_name(name)
        .map(Arc::as_ref)
        .ok_or_else(|| LanceTraceError::InvalidInput(format!("missing column '{name}'")))
}

fn get_str_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    col_by_name(batch, name)?
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| LanceTraceError::InvalidInput(format!("column '{name}' is not Utf8")))
}

enum StringCol<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
}

impl<'a> StringCol<'a> {
    fn req_value(&self, row: usize, name: &str) -> Result<&'a str> {
        match self {
            Self::Utf8(col) => req_str(col, row, name),
            Self::LargeUtf8(col) => {
                if col.is_null(row) {
                    return Err(LanceTraceError::InvalidInput(format!(
                        "column '{name}' is null at row {row}"
                    )));
                }
                Ok(col.value(row))
            }
        }
    }
}

fn get_any_str_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<StringCol<'a>> {
    let col = col_by_name(batch, name)?;
    if let Some(large) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Ok(StringCol::LargeUtf8(large));
    }
    if let Some(small) = col.as_any().downcast_ref::<StringArray>() {
        return Ok(StringCol::Utf8(small));
    }
    Err(LanceTraceError::InvalidInput(format!(
        "column '{name}' is neither LargeUtf8 nor Utf8"
    )))
}

fn get_i32_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Int32Array> {
    col_by_name(batch, name)?
        .as_any()
        .downcast_ref::<Int32Array>()
        .ok_or_else(|| LanceTraceError::InvalidInput(format!("column '{name}' is not Int32")))
}

fn get_bool_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray> {
    col_by_name(batch, name)?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| LanceTraceError::InvalidInput(format!("column '{name}' is not Boolean")))
}

fn req_str<'a>(col: &'a StringArray, row: usize, name: &str) -> Result<&'a str> {
    if col.is_null(row) {
        return Err(LanceTraceError::InvalidInput(format!(
            "column '{name}' is null at row {row}"
        )));
    }
    Ok(col.value(row))
}

fn opt_str(col: &StringArray, row: usize) -> Option<String> {
    (!col.is_null(row)).then(|| col.value(row).to_owned())
}

fn req_i32(col: &Int32Array, row: usize, name: &str) -> Result<i32> {
    if col.is_null(row) {
        return Err(LanceTraceError::InvalidInput(format!(
            "column '{name}' is null at row {row}"
        )));
    }
    Ok(col.value(row))
}

fn req_bool(col: &BooleanArray, row: usize, name: &str) -> Result<bool> {
    if col.is_null(row) {
        return Err(LanceTraceError::InvalidInput(format!(
            "column '{name}' is null at row {row}"
        )));
    }
    Ok(col.value(row))
}

fn parse_uuid(raw: &str, field: &str) -> Result<Uuid> {
    Uuid::parse_str(raw).map_err(|err| {
        LanceTraceError::InvalidInput(format!("invalid {field} UUID '{raw}': {err}"))
    })
}

#[cfg(test)]
mod tests {
    use agent_trace_core::{AtifMetrics, AtifSource, NormalizedStep, SessionMetadata};
    use arrow_array::{Float64Array, Int64Array};

    use super::*;
    use crate::segment::{segment_steps, SegmentConfig, SessionCursor};

    #[test]
    fn roundtrips_full_and_minimal_segments_through_record_batch() {
        // Minimal segment (all optional fields None).
        let mut cursor_min = SessionCursor::new("cursor", "sess-min");
        let min_steps = vec![NormalizedStep {
            source: AtifSource::User,
            message: "ping".to_owned(),
            ..NormalizedStep::default()
        }];
        let mut segments = segment_steps(
            min_steps,
            &SessionMetadata::default(),
            &mut cursor_min,
            &SegmentConfig::default(),
        )
        .unwrap();

        // Rich segment (all optional fields populated, plus quarantine & metrics).
        let mut cursor_rich = SessionCursor::new("claude-code", "sess-rich");
        let rich_config = SegmentConfig {
            user_id: Some("alice".to_owned()),
            redaction_version: "redact-v2".to_owned(),
            opt_in_training: true,
            ..SegmentConfig::default()
        };
        let rich_meta = SessionMetadata {
            workspace_uri: Some("/workspace/app".to_owned()),
            git_repo: Some("https://github.com/org/app".to_owned()),
            git_branch: Some("feat/lance".to_owned()),
            model_name: Some("claude-opus-4".to_owned()),
            ..SessionMetadata::default()
        };
        let rich_steps = vec![NormalizedStep {
            timestamp: Some("2026-12-25T12:00:00Z".to_owned()),
            source: AtifSource::Agent,
            model_name: Some("claude-opus-4".to_owned()),
            message: "done".to_owned(),
            reasoning_content: Some("thought".to_owned()),
            metrics: AtifMetrics {
                input_tokens: Some(120),
                cached_tokens: Some(30),
                output_tokens: Some(45),
                cost_usd: Some(0.0125),
            },
            ..NormalizedStep::default()
        }];
        let mut rich_segs =
            segment_steps(rich_steps, &rich_meta, &mut cursor_rich, &rich_config).unwrap();
        rich_segs[0].redaction_hits = 3;
        rich_segs[0].quarantined = true;
        rich_segs[0].quarantine_reason = Some("detected private key".to_owned());
        segments.extend(rich_segs);

        let batch = segments_to_record_batch(&segments).unwrap();
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.schema(), segment_arrow_schema());

        // Verify projected metric columns directly on the Arrow batch.
        let input_col = batch
            .column_by_name("total_input_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert!(input_col.is_null(0));
        assert_eq!(input_col.value(1), 120);

        let cost_col = batch
            .column_by_name("total_cost_usd")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!(cost_col.is_null(0));
        assert!((cost_col.value(1) - 0.0125).abs() < f64::EPSILON);

        let decoded = record_batch_to_segments(&batch).unwrap();
        assert_eq!(decoded, segments);
    }

    #[test]
    fn empty_segment_slice_produces_zero_row_batch() {
        let batch = segments_to_record_batch(&[]).unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.schema(), segment_arrow_schema());
        assert!(record_batch_to_segments(&batch).unwrap().is_empty());
    }

    #[test]
    fn decodes_utf8_atif_trajectory_json_column_for_external_arrow_compat() {
        let mut cursor = SessionCursor::new("codex", "sess-utf8");
        let segments = segment_steps(
            vec![NormalizedStep {
                source: AtifSource::User,
                message: "compat".to_owned(),
                ..NormalizedStep::default()
            }],
            &SessionMetadata::default(),
            &mut cursor,
            &SegmentConfig::default(),
        )
        .unwrap();

        let batch = segments_to_record_batch(&segments).unwrap();
        let json_idx = batch.schema().index_of("atif_trajectory_json").unwrap();
        let large_col = batch
            .column(json_idx)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .unwrap();
        let utf8_col: Arc<dyn Array> = Arc::new(StringArray::from(vec![large_col.value(0)]));

        let mut fields: Vec<Arc<Field>> = batch.schema().fields().iter().cloned().collect();
        fields[json_idx] = Arc::new(Field::new("atif_trajectory_json", DataType::Utf8, false));
        let mut columns = batch.columns().to_vec();
        columns[json_idx] = utf8_col;

        let utf8_batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let decoded = record_batch_to_segments(&utf8_batch).unwrap();
        assert_eq!(decoded, segments);
    }
}
