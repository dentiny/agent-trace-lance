//! Streaming step segmentation and resumable session cursor tracking.

use agent_trace_core::{AtifAgent, AtifStep, AtifTrajectory, NormalizedStep, SessionMetadata};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{LanceTraceError, Result};

/// Default maximum number of ATIF steps packed into a single Lance segment.
pub const DEFAULT_MAX_STEPS_PER_SEGMENT: usize = 100;

/// Default `redaction_version` tag when no redactor has transformed the segment.
pub const DEFAULT_REDACTION_VERSION: &str = "none";

/// Resumable per-session cursor mirroring `agent_trace_state.session_cursors`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCursor {
    /// Harness identifier (e.g. `claude-code`, `codex`, `cursor`, `antigravity`).
    pub harness: String,
    /// Session identifier within the harness.
    pub session_id: String,
    /// 0-based index of the last step already flushed into a segment (`-1` initially).
    pub flushed_step_idx: i64,
    /// Next 0-based `segment_idx` to assign to the next emitted segment.
    pub next_segment_idx: u32,
}

impl SessionCursor {
    /// Initialize a fresh cursor at `flushed_step_idx = -1` and `next_segment_idx = 0`.
    pub fn new(harness: impl Into<String>, session_id: impl Into<String>) -> Self {
        Self {
            harness: harness.into(),
            session_id: session_id.into(),
            flushed_step_idx: -1,
            next_segment_idx: 0,
        }
    }
}

/// Configuration controlling how incoming [`NormalizedStep`] streams are chunked into segments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentConfig {
    /// Hard upper bound on steps per segment (must be `>= 1`).
    pub max_steps_per_segment: usize,
    /// Optional soft byte budget per segment (estimated from step payloads).
    /// A single step larger than this budget is still emitted alone rather than dropped.
    pub max_bytes_per_segment: Option<usize>,
    /// Sync job UUID shared across segments emitted by one batch run.
    pub job_id: Uuid,
    /// Optional owner/user identifier recorded on each segment.
    pub user_id: Option<String>,
    /// Redaction policy/ruleset version recorded on each segment.
    pub redaction_version: String,
    /// Whether emitted segments are opted into downstream model training.
    pub opt_in_training: bool,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        Self {
            max_steps_per_segment: DEFAULT_MAX_STEPS_PER_SEGMENT,
            max_bytes_per_segment: None,
            job_id: Uuid::new_v4(),
            user_id: None,
            redaction_version: DEFAULT_REDACTION_VERSION.to_owned(),
            opt_in_training: false,
        }
    }
}

/// One immutable ATIF-v1.8 trajectory segment stored as a single row in a Lance dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceSegment {
    /// Globally unique segment trajectory identifier (`{harness}:{session_id}:{segment_idx}`).
    pub trajectory_id: String,
    /// Unique UUID v4 generated per segment (maps to `agent_sessions.segments.trial_id`).
    pub trial_id: Uuid,
    /// Sync job UUID (maps to `agent_sessions.segments.job_id`).
    pub job_id: Uuid,
    /// Optional owner/user identifier.
    pub user_id: Option<String>,
    /// Harness identifier.
    pub harness: String,
    /// Session identifier within the harness.
    pub session_id: String,
    /// 0-based monotonically increasing segment index within `(harness, session_id)`.
    pub segment_idx: i32,
    /// Inclusive 0-based start step index within the session.
    pub step_start: i32,
    /// Inclusive 0-based end step index within the session.
    pub step_end: i32,
    /// Number of ATIF steps contained in this segment (`step_end - step_start + 1`).
    pub step_count: i32,
    /// Primary model observed in this segment or session metadata.
    pub model_name: Option<String>,
    /// Workspace URI / working directory reported by the harness.
    pub workspace_uri: Option<String>,
    /// Git repository URL, if known.
    pub git_repo: Option<String>,
    /// Git branch name, if known.
    pub git_branch: Option<String>,
    /// Earliest ISO-8601 timestamp observed in this segment.
    pub first_event_ts: Option<String>,
    /// Latest ISO-8601 timestamp observed in this segment.
    pub last_event_ts: Option<String>,
    /// Redaction ruleset version applied to `trajectory`.
    pub redaction_version: String,
    /// Number of redaction replacements applied to `trajectory`.
    pub redaction_hits: i32,
    /// Whether this segment is quarantined from training / compacted promotion.
    pub quarantined: bool,
    /// Optional human-readable reason explaining why `quarantined` is `true`.
    pub quarantine_reason: Option<String>,
    /// Whether this segment is opted into training datasets.
    pub opt_in_training: bool,
    /// Validated ATIF-v1.8 trajectory document for this segment.
    pub trajectory: AtifTrajectory,
}

/// Chunk newly normalized `steps` into one or more validated [`TraceSegment`]s and advance `cursor`.
///
/// `cursor` is only mutated if all segments build and validate cleanly.
///
/// # Errors
///
/// Returns [`LanceTraceError::InvalidInput`] if `cursor` or `config` contains invalid values
/// (blank identifiers, `flushed_step_idx < -1`, zero limits, or index overflow), or
/// [`LanceTraceError::Core`] if ATIF trajectory validation fails.
pub fn segment_steps(
    steps: Vec<NormalizedStep>,
    metadata: &SessionMetadata,
    cursor: &mut SessionCursor,
    config: &SegmentConfig,
) -> Result<Vec<TraceSegment>> {
    validate_inputs(cursor, config)?;
    if steps.is_empty() {
        return Ok(Vec::new());
    }

    let chunks = partition_steps(
        steps,
        config.max_steps_per_segment,
        config.max_bytes_per_segment,
    );

    let mut next_step_idx = cursor.flushed_step_idx + 1;
    let mut next_segment_idx = cursor.next_segment_idx;
    let mut segments = Vec::with_capacity(chunks.len());

    for chunk in chunks {
        let count = chunk.len();
        let chunk_start = next_step_idx;
        let chunk_end = chunk_start
            .checked_add(i64::try_from(count - 1).map_err(|_| {
                LanceTraceError::InvalidInput("segment step count overflow".to_owned())
            })?)
            .ok_or_else(|| {
                LanceTraceError::InvalidInput("segment step index overflow".to_owned())
            })?;

        let segment_idx = i32::try_from(next_segment_idx).map_err(|_| {
            LanceTraceError::InvalidInput("segment_idx exceeds i32::MAX".to_owned())
        })?;
        let step_start = i32::try_from(chunk_start)
            .map_err(|_| LanceTraceError::InvalidInput("step_start exceeds i32::MAX".to_owned()))?;
        let step_end = i32::try_from(chunk_end)
            .map_err(|_| LanceTraceError::InvalidInput("step_end exceeds i32::MAX".to_owned()))?;
        let step_count = i32::try_from(count)
            .map_err(|_| LanceTraceError::InvalidInput("step_count exceeds i32::MAX".to_owned()))?;

        let mut first_ts: Option<String> = None;
        let mut last_ts: Option<String> = None;
        let mut model_name: Option<String> = None;
        let mut atif_steps: Vec<AtifStep> = Vec::with_capacity(count);

        for (offset, step) in chunk.into_iter().enumerate() {
            if let Some(ts) = step.timestamp.as_deref().filter(|s| !s.is_empty()) {
                if first_ts.as_deref().is_none_or(|cur| ts < cur) {
                    first_ts = Some(ts.to_owned());
                }
                if last_ts.as_deref().is_none_or(|cur| ts > cur) {
                    last_ts = Some(ts.to_owned());
                }
            }
            if let Some(model) = step.model_name.as_deref().filter(|s| !s.is_empty()) {
                model_name = Some(model.to_owned());
            }

            // Strict ATIF-v1.8 requires standalone trajectory `step_id`s to start at 1 and be
            // contiguous (`1..=step_count`); global session offsets live in `step_start`/`step_end`.
            let step_id = i64::try_from(offset)
                .map_err(|_| LanceTraceError::InvalidInput("step offset overflow".to_owned()))?
                + 1;
            atif_steps.push(step.into_atif_step(step_id));
        }

        let resolved_model = model_name.or_else(|| metadata.model_name.clone());
        let agent = AtifAgent {
            name: cursor.harness.clone(),
            model_name: resolved_model.clone(),
        };
        let trajectory = AtifTrajectory::new(agent, cursor.session_id.clone(), atif_steps);
        trajectory.validate()?;

        let trajectory_id = format!("{}:{}:{segment_idx}", cursor.harness, cursor.session_id);
        segments.push(TraceSegment {
            trajectory_id,
            trial_id: Uuid::new_v4(),
            job_id: config.job_id,
            user_id: config.user_id.clone(),
            harness: cursor.harness.clone(),
            session_id: cursor.session_id.clone(),
            segment_idx,
            step_start,
            step_end,
            step_count,
            model_name: resolved_model,
            workspace_uri: metadata.workspace_uri.clone(),
            git_repo: metadata.git_repo.clone(),
            git_branch: metadata.git_branch.clone(),
            first_event_ts: first_ts.or_else(|| metadata.first_event_ts.clone()),
            last_event_ts: last_ts.or_else(|| metadata.last_event_ts.clone()),
            redaction_version: config.redaction_version.clone(),
            redaction_hits: 0,
            quarantined: false,
            quarantine_reason: None,
            opt_in_training: config.opt_in_training,
            trajectory,
        });

        next_step_idx = chunk_end + 1;
        next_segment_idx = next_segment_idx
            .checked_add(1)
            .ok_or_else(|| LanceTraceError::InvalidInput("next_segment_idx overflow".to_owned()))?;
    }

    cursor.flushed_step_idx = next_step_idx - 1;
    cursor.next_segment_idx = next_segment_idx;
    Ok(segments)
}

fn validate_inputs(cursor: &SessionCursor, config: &SegmentConfig) -> Result<()> {
    if cursor.harness.trim().is_empty() {
        return Err(LanceTraceError::InvalidInput(
            "cursor.harness must not be empty".to_owned(),
        ));
    }
    if cursor.session_id.trim().is_empty() {
        return Err(LanceTraceError::InvalidInput(
            "cursor.session_id must not be empty".to_owned(),
        ));
    }
    if cursor.flushed_step_idx < -1 {
        return Err(LanceTraceError::InvalidInput(format!(
            "cursor.flushed_step_idx must be >= -1, got {}",
            cursor.flushed_step_idx
        )));
    }
    if config.max_steps_per_segment == 0 {
        return Err(LanceTraceError::InvalidInput(
            "config.max_steps_per_segment must be >= 1".to_owned(),
        ));
    }
    if config.max_bytes_per_segment == Some(0) {
        return Err(LanceTraceError::InvalidInput(
            "config.max_bytes_per_segment must be >= 1 when set".to_owned(),
        ));
    }
    if config.redaction_version.trim().is_empty() {
        return Err(LanceTraceError::InvalidInput(
            "config.redaction_version must not be empty".to_owned(),
        ));
    }
    Ok(())
}

fn partition_steps(
    steps: Vec<NormalizedStep>,
    max_steps: usize,
    max_bytes: Option<usize>,
) -> Vec<Vec<NormalizedStep>> {
    let mut chunks = Vec::new();
    let mut current: Vec<NormalizedStep> = Vec::new();
    let mut current_bytes: usize = 0;

    for step in steps {
        let step_bytes = max_bytes.map_or(0, |_| estimate_step_bytes(&step));
        let would_exceed_steps = current.len() >= max_steps;
        let would_exceed_bytes = max_bytes
            .is_some_and(|limit| !current.is_empty() && current_bytes + step_bytes > limit);

        if would_exceed_steps || would_exceed_bytes {
            chunks.push(std::mem::take(&mut current));
            current_bytes = 0;
        }

        current_bytes = current_bytes.saturating_add(step_bytes);
        current.push(step);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn estimate_json_bytes(val: &serde_json::Value) -> usize {
    match val {
        serde_json::Value::Null => 4,
        serde_json::Value::Bool(b) => {
            if *b {
                4
            } else {
                5
            }
        }
        serde_json::Value::Number(_) => 8,
        serde_json::Value::String(s) => s.len() + 2,
        serde_json::Value::Array(items) => 2 + items.iter().map(estimate_json_bytes).sum::<usize>(),
        serde_json::Value::Object(map) => {
            2 + map
                .iter()
                .map(|(k, v)| k.len() + 3 + estimate_json_bytes(v))
                .sum::<usize>()
        }
    }
}

fn estimate_step_bytes(step: &NormalizedStep) -> usize {
    let mut size = step.message.len();
    if let Some(ts) = &step.timestamp {
        size += ts.len();
    }
    if let Some(model) = &step.model_name {
        size += model.len();
    }
    if let Some(reasoning) = &step.reasoning_content {
        size += reasoning.len();
    }
    for call in &step.tool_calls {
        size += call.tool_call_id.len() + call.function_name.len();
        size += call
            .arguments
            .iter()
            .map(|(k, v)| k.len() + 3 + estimate_json_bytes(v))
            .sum::<usize>();
    }
    for obs in &step.observations {
        size += obs.source_call_id.len() + obs.content.len();
    }
    if let Some(extra) = &step.extra {
        size += extra
            .iter()
            .map(|(k, v)| k.len() + 3 + estimate_json_bytes(v))
            .sum::<usize>();
    }
    size.max(1)
}

#[cfg(test)]
mod tests {
    use agent_trace_core::{AtifMetrics, AtifSource};

    use super::*;

    fn make_step(source: AtifSource, msg: &str, ts: &str, tokens: Option<i64>) -> NormalizedStep {
        NormalizedStep {
            timestamp: Some(ts.to_owned()),
            source,
            model_name: (source == AtifSource::Agent).then(|| "claude-sonnet-4".to_owned()),
            message: msg.to_owned(),
            metrics: AtifMetrics {
                input_tokens: tokens,
                output_tokens: tokens.map(|t| t / 2),
                ..AtifMetrics::default()
            },
            ..NormalizedStep::default()
        }
    }

    #[test]
    fn segments_steps_across_multiple_batches_and_advances_cursor() {
        let mut cursor = SessionCursor::new("claude-code", "sess-1");
        let config = SegmentConfig {
            max_steps_per_segment: 2,
            user_id: Some("u-1".to_owned()),
            redaction_version: "v1".to_owned(),
            opt_in_training: true,
            ..SegmentConfig::default()
        };
        let meta = SessionMetadata {
            workspace_uri: Some("/repo".to_owned()),
            git_repo: Some("https://github.com/org/repo".to_owned()),
            git_branch: Some("main".to_owned()),
            ..SessionMetadata::default()
        };

        let batch1 = vec![
            make_step(AtifSource::User, "q1", "2026-12-25T10:00:00Z", None),
            make_step(AtifSource::Agent, "a1", "2026-12-25T10:00:01Z", Some(100)),
            make_step(AtifSource::User, "q2", "2026-12-25T10:00:02Z", None),
        ];
        let segs1 = segment_steps(batch1, &meta, &mut cursor, &config).unwrap();
        assert_eq!(segs1.len(), 2);

        assert_eq!(segs1[0].trajectory_id, "claude-code:sess-1:0");
        assert_eq!(segs1[0].segment_idx, 0);
        assert_eq!(segs1[0].step_start, 0);
        assert_eq!(segs1[0].step_end, 1);
        assert_eq!(segs1[0].step_count, 2);
        assert_eq!(segs1[0].trajectory.steps[0].step_id, 1);
        assert_eq!(segs1[0].trajectory.steps[1].step_id, 2);
        assert_eq!(
            segs1[0].first_event_ts.as_deref(),
            Some("2026-12-25T10:00:00Z")
        );
        assert_eq!(
            segs1[0].last_event_ts.as_deref(),
            Some("2026-12-25T10:00:01Z")
        );
        assert_eq!(
            segs1[0]
                .trajectory
                .final_metrics
                .as_ref()
                .unwrap()
                .total_prompt_tokens,
            Some(100)
        );

        assert_eq!(segs1[1].trajectory_id, "claude-code:sess-1:1");
        assert_eq!(segs1[1].segment_idx, 1);
        assert_eq!(segs1[1].step_start, 2);
        assert_eq!(segs1[1].step_end, 2);
        assert_eq!(segs1[1].step_count, 1);
        assert_eq!(segs1[1].trajectory.steps[0].step_id, 1);
        assert_eq!(cursor.flushed_step_idx, 2);
        assert_eq!(cursor.next_segment_idx, 2);

        // Incremental second batch resumes cleanly from cursor.
        let batch2 = vec![make_step(
            AtifSource::Agent,
            "a2",
            "2026-12-25T10:00:03Z",
            Some(40),
        )];
        let segs2 = segment_steps(batch2, &meta, &mut cursor, &config).unwrap();
        assert_eq!(segs2.len(), 1);
        assert_eq!(segs2[0].trajectory_id, "claude-code:sess-1:2");
        assert_eq!(segs2[0].segment_idx, 2);
        assert_eq!(segs2[0].step_start, 3);
        assert_eq!(segs2[0].step_end, 3);
        assert_eq!(segs2[0].trajectory.steps[0].step_id, 1);
        assert_eq!(cursor.flushed_step_idx, 3);
        assert_eq!(cursor.next_segment_idx, 3);
    }

    #[test]
    fn splits_on_byte_budget_and_keeps_oversized_single_step() {
        let mut cursor = SessionCursor::new("codex", "sess-bytes");
        let config = SegmentConfig {
            max_steps_per_segment: 100,
            max_bytes_per_segment: Some(25),
            ..SegmentConfig::default()
        };
        let steps = vec![
            NormalizedStep {
                message: "a".repeat(20),
                ..NormalizedStep::default()
            },
            NormalizedStep {
                message: "b".repeat(20),
                ..NormalizedStep::default()
            },
            NormalizedStep {
                message: "c".repeat(100),
                ..NormalizedStep::default()
            },
        ];

        let segs = segment_steps(steps, &SessionMetadata::default(), &mut cursor, &config).unwrap();
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].step_count, 1);
        assert_eq!(segs[1].step_count, 1);
        assert_eq!(segs[2].step_count, 1);
        assert_eq!(segs[2].trajectory.steps[0].message.len(), 100);
    }

    #[test]
    fn empty_steps_is_noop_and_invalid_inputs_are_rejected() {
        let mut cursor = SessionCursor::new("cursor", "s1");
        let config = SegmentConfig::default();
        let segs = segment_steps(
            Vec::new(),
            &SessionMetadata::default(),
            &mut cursor,
            &config,
        )
        .unwrap();
        assert!(segs.is_empty());
        assert_eq!(cursor.flushed_step_idx, -1);
        assert_eq!(cursor.next_segment_idx, 0);

        let mut bad_config = SegmentConfig {
            max_steps_per_segment: 0,
            ..SegmentConfig::default()
        };
        assert!(segment_steps(
            Vec::new(),
            &SessionMetadata::default(),
            &mut cursor,
            &bad_config
        )
        .is_err());

        bad_config.max_steps_per_segment = 10;
        bad_config.redaction_version = "  ".to_owned();
        assert!(segment_steps(
            Vec::new(),
            &SessionMetadata::default(),
            &mut cursor,
            &bad_config
        )
        .is_err());

        let mut bad_cursor = SessionCursor::new("", "s1");
        assert!(segment_steps(
            Vec::new(),
            &SessionMetadata::default(),
            &mut bad_cursor,
            &config
        )
        .is_err());
    }
}
