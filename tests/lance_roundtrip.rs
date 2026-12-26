use agent_trace_core::{AtifMetrics, AtifSource, NormalizedStep, SessionMetadata};
use agent_trace_lance::{
    append_segments, compact_dataset, compact_staging_to_target, promote_segments_to_target,
    read_segments, read_segments_by_ids, segment_steps, CompactionPolicy, LanceTarget,
    SegmentConfig, SessionCursor,
};
use lance::Dataset;
use tempfile::TempDir;

fn step(source: AtifSource, msg: &str, ts: &str, tokens: Option<i64>) -> NormalizedStep {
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

#[tokio::test]
async fn create_append_read_and_compact_in_place() {
    let dir = TempDir::new().unwrap();
    let uri = dir.path().join("staging.lance");
    let uri_str = uri.to_str().unwrap();

    let mut cursor = SessionCursor::new("claude-code", "sess-1");
    let config = SegmentConfig {
        max_steps_per_segment: 2,
        user_id: Some("dev-1".to_owned()),
        redaction_version: "v1".to_owned(),
        opt_in_training: true,
        ..SegmentConfig::default()
    };
    let meta = SessionMetadata {
        workspace_uri: Some("/repo".to_owned()),
        git_branch: Some("main".to_owned()),
        ..SessionMetadata::default()
    };

    // Empty append is a no-op and does not create a dataset.
    assert!(append_segments(uri_str, &[]).await.unwrap().is_empty());
    assert!(!uri.exists());

    // Batch 1: creates dataset with 2 segments (offsets 0, 1).
    let segs1 = segment_steps(
        vec![
            step(AtifSource::User, "q1", "2026-12-25T10:00:00Z", None),
            step(AtifSource::Agent, "a1", "2026-12-25T10:00:01Z", Some(100)),
            step(AtifSource::User, "q2", "2026-12-25T10:00:02Z", None),
        ],
        &meta,
        &mut cursor,
        &config,
    )
    .unwrap();
    let r1 = append_segments(uri_str, &segs1).await.unwrap();
    assert_eq!(r1.len(), 2);
    assert_eq!(r1[0].row_offset, 0);
    assert_eq!(r1[1].row_offset, 1);
    assert_eq!(r1[0].lance_version, 1);
    assert_eq!(r1[0].trajectory_id, "claude-code:sess-1:0");

    // Batch 2: appends 1 more segment (offset 2, version 2).
    let segs2 = segment_steps(
        vec![step(
            AtifSource::Agent,
            "a2",
            "2026-12-25T10:00:03Z",
            Some(50),
        )],
        &meta,
        &mut cursor,
        &config,
    )
    .unwrap();
    let r2 = append_segments(uri_str, &segs2).await.unwrap();
    assert_eq!(r2.len(), 1);
    assert_eq!(r2[0].row_offset, 2);
    assert_eq!(r2[0].lance_version, 2);
    assert_eq!(r2[0].trajectory_id, "claude-code:sess-1:2");

    // Two appends created 2 fragments; in-place compaction consolidates them into 1.
    let ds_before = Dataset::open(uri_str).await.unwrap();
    assert_eq!(ds_before.get_fragments().len(), 2);

    let report = compact_dataset(uri_str, None).await.unwrap();
    assert_eq!(report.fragments_removed, 2);
    assert_eq!(report.fragments_added, 1);
    assert!(report.lance_version > r2[0].lance_version);

    let ds_after = Dataset::open(uri_str).await.unwrap();
    assert_eq!(ds_after.get_fragments().len(), 1);

    // Full lossless roundtrip check.
    let mut expected = segs1;
    expected.extend(segs2);
    let read_back = read_segments(uri_str).await.unwrap();
    assert_eq!(read_back, expected);
}

#[tokio::test]
async fn compact_staging_to_target_filters_quarantined_and_deduplicates() {
    let dir = TempDir::new().unwrap();
    let staging_uri = dir.path().join("staging.lance");
    let target_uri = dir.path().join("compacted.lance");
    let staging_str = staging_uri.to_str().unwrap();
    let target_str = target_uri.to_str().unwrap();

    let mut cursor = SessionCursor::new("codex", "sess-promo");
    let config = SegmentConfig {
        max_steps_per_segment: 1,
        redaction_version: "redact-v1".to_owned(),
        ..SegmentConfig::default()
    };

    let mut segs = segment_steps(
        vec![
            step(AtifSource::User, "safe-1", "2026-12-25T11:00:00Z", None),
            step(
                AtifSource::Agent,
                "secret-leak",
                "2026-12-25T11:00:01Z",
                Some(20),
            ),
            step(AtifSource::User, "safe-2", "2026-12-25T11:00:02Z", None),
        ],
        &SessionMetadata::default(),
        &mut cursor,
        &config,
    )
    .unwrap();
    segs[1].quarantined = true;
    segs[1].quarantine_reason = Some("detected aws secret key".to_owned());

    append_segments(staging_str, &segs).await.unwrap();

    // First promotion skips the quarantined middle segment.
    let promoted = compact_staging_to_target(staging_str, target_str, true)
        .await
        .unwrap();
    assert_eq!(promoted.len(), 2);
    assert_eq!(promoted[0].trajectory_id, "codex:sess-promo:0");
    assert_eq!(promoted[0].row_offset, 0);
    assert_eq!(promoted[1].trajectory_id, "codex:sess-promo:2");
    assert_eq!(promoted[1].row_offset, 1);

    // Second run with no new staging rows is idempotent (deduplicated by trajectory_id).
    let second_run = compact_staging_to_target(staging_str, target_str, true)
        .await
        .unwrap();
    assert!(second_run.is_empty());

    // Appending a new clean segment to staging promotes only the new segment and compacts target.
    let segs_more = segment_steps(
        vec![step(
            AtifSource::Agent,
            "safe-3",
            "2026-12-25T11:00:03Z",
            Some(30),
        )],
        &SessionMetadata::default(),
        &mut cursor,
        &config,
    )
    .unwrap();
    append_segments(staging_str, &segs_more).await.unwrap();

    let promoted2 = compact_staging_to_target(staging_str, target_str, true)
        .await
        .unwrap();
    assert_eq!(promoted2.len(), 1);
    assert_eq!(promoted2[0].trajectory_id, "codex:sess-promo:3");
    assert_eq!(promoted2[0].row_offset, 2);

    let target_rows = read_segments(target_str).await.unwrap();
    assert_eq!(target_rows.len(), 3);
    assert_eq!(target_rows[0], segs[0]);
    assert_eq!(target_rows[1], segs[2]);
    assert_eq!(target_rows[2], segs_more[0]);

    // Passing identical URIs is rejected cleanly.
    assert!(compact_staging_to_target(staging_str, staging_str, true)
        .await
        .is_err());
}

#[tokio::test]
async fn lance_target_with_storage_options_roundtrips_cleanly() {
    let dir = TempDir::new().unwrap();
    let target = LanceTarget::new(dir.path().join("with_opts.lance").to_str().unwrap())
        .with_option("allow_http", "true");

    let mut cursor = SessionCursor::new("cursor", "sess-opts");
    let segs = segment_steps(
        vec![step(
            AtifSource::User,
            "hello",
            "2026-12-25T12:00:00Z",
            None,
        )],
        &SessionMetadata::default(),
        &mut cursor,
        &SegmentConfig::default(),
    )
    .unwrap();

    let receipts = append_segments(&target, &segs).await.unwrap();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].lance_uri, target.uri);

    let read_back = read_segments(&target).await.unwrap();
    assert_eq!(read_back, segs);
}

#[tokio::test]
async fn promote_segments_honors_compaction_policy_and_selective_ids() {
    let dir = TempDir::new().unwrap();
    let staging_uri = dir.path().join("staging.lance");
    let target_uri = dir.path().join("compacted.lance");
    let staging = staging_uri.to_str().unwrap();
    let target = target_uri.to_str().unwrap();

    let mut cursor = SessionCursor::new("claude-code", "sess'quoted");
    let config = SegmentConfig {
        max_steps_per_segment: 1,
        ..SegmentConfig::default()
    };
    let segs = segment_steps(
        vec![
            step(AtifSource::User, "m0", "2026-12-25T13:00:00Z", None),
            step(AtifSource::Agent, "m1", "2026-12-25T13:00:01Z", Some(10)),
            step(AtifSource::User, "m2", "2026-12-25T13:00:02Z", None),
        ],
        &SessionMetadata::default(),
        &mut cursor,
        &config,
    )
    .unwrap();
    append_segments(staging, &segs).await.unwrap();

    // Selective read by IDs (including a trajectory_id containing a single quote).
    let subset_ids = vec![segs[0].trajectory_id.clone(), segs[2].trajectory_id.clone()];
    let fetched = read_segments_by_ids(staging, &subset_ids).await.unwrap();
    assert_eq!(fetched.len(), 2);
    assert_eq!(fetched[0], segs[0]);
    assert_eq!(fetched[1], segs[2]);

    // Policy requires at least 3 segments, so promoting 2 does not trigger compaction yet.
    let policy_3 = CompactionPolicy {
        min_segments_to_compact: 3,
        exclude_quarantined: true,
        target_rows_per_fragment: Some(1_000),
    };
    let deferred = promote_segments_to_target(staging, target, Some(&subset_ids), &policy_3)
        .await
        .unwrap();
    assert!(deferred.is_empty());
    assert!(!target_uri.exists());

    // Lower threshold to 2: promotes only the requested 2 IDs.
    let policy_2 = CompactionPolicy {
        min_segments_to_compact: 2,
        ..policy_3
    };
    let promoted = promote_segments_to_target(staging, target, Some(&subset_ids), &policy_2)
        .await
        .unwrap();
    assert_eq!(promoted.len(), 2);
    assert_eq!(promoted[0].trajectory_id, segs[0].trajectory_id);
    assert_eq!(promoted[1].trajectory_id, segs[2].trajectory_id);

    let target_rows = read_segments(target).await.unwrap();
    assert_eq!(target_rows, vec![segs[0].clone(), segs[2].clone()]);
}
