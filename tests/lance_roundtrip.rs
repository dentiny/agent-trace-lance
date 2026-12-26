use agent_trace_core::{AtifMetrics, AtifSource, NormalizedStep, SessionMetadata};
use agent_trace_lance::{
    append_segments, compact_dataset, dataset_stats, read_segments, segment_steps,
    CompactionOptions, DatasetStats, LanceTarget, SegmentConfig, SessionCursor,
};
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
    let uri = dir.path().join("traces.lance");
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
    assert_eq!(dataset_stats(uri_str).await.unwrap(), None);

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
    assert_eq!(
        dataset_stats(uri_str).await.unwrap(),
        Some(DatasetStats {
            lance_version: 1,
            row_count: 2,
            fragment_count: 1,
        })
    );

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

    // Two appends created 2 fragments; Lance SDK compaction consolidates them into 1.
    assert_eq!(
        dataset_stats(uri_str).await.unwrap(),
        Some(DatasetStats {
            lance_version: 2,
            row_count: 3,
            fragment_count: 2,
        })
    );

    let opts = CompactionOptions {
        target_rows_per_fragment: 1_000,
        ..CompactionOptions::default()
    };
    let report = compact_dataset(uri_str, Some(opts)).await.unwrap();
    assert_eq!(report.fragments_removed, 2);
    assert_eq!(report.fragments_added, 1);
    assert!(report.lance_version > r2[0].lance_version);

    assert_eq!(
        dataset_stats(uri_str).await.unwrap(),
        Some(DatasetStats {
            lance_version: report.lance_version,
            row_count: 3,
            fragment_count: 1,
        })
    );

    // Full lossless roundtrip check.
    let mut expected = segs1;
    expected.extend(segs2);
    let read_back = read_segments(uri_str).await.unwrap();
    assert_eq!(read_back, expected);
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

    let stats = dataset_stats(&target).await.unwrap().unwrap();
    assert_eq!(stats.row_count, 1);
    assert_eq!(stats.fragment_count, 1);
    assert_eq!(stats.lance_version, receipts[0].lance_version);

    let read_back = read_segments(&target).await.unwrap();
    assert_eq!(read_back, segs);
}
