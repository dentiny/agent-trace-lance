use agent_trace_core::{create_normalizer, AtifSource, NormalizedStep, SessionMetadata};
use agent_trace_lance::{
    append_segments, compact_staging_to_target, read_segments, segment_steps, SegmentConfig,
    SessionCursor,
};
use tempfile::TempDir;

fn parse_raw_lines(harness: &str, lines: &[&str]) -> (Vec<NormalizedStep>, SessionMetadata) {
    let normalizer = create_normalizer(harness);
    let mut steps = Vec::new();
    let mut metadata = SessionMetadata::default();
    for line in lines {
        let parsed = normalizer.parse_line(line).unwrap();
        if let Some(meta) = parsed.metadata {
            metadata.merge_from(&meta);
        }
        steps.extend(parsed.steps);
    }
    (steps, metadata)
}

#[tokio::test]
async fn multi_harness_core_normalize_segment_stage_and_compact_e2e() {
    let dir = TempDir::new().unwrap();
    let staging_uri = dir.path().join("staging.lance");
    let compacted_uri = dir.path().join("compacted.lance");
    let staging = staging_uri.to_str().unwrap();
    let compacted = compacted_uri.to_str().unwrap();

    let claude_lines = [
        r#"{"type":"user","timestamp":"2026-12-25T10:00:00Z","sessionId":"cc-1","cwd":"/repo","gitBranch":"main","message":{"role":"user","content":"Check parser.rs"}}"#,
        r#"{"type":"assistant","timestamp":"2026-12-25T10:00:01Z","sessionId":"cc-1","cwd":"/repo","costUSD":0.015,"message":{"role":"assistant","model":"claude-sonnet-4","content":[{"type":"thinking","thinking":"inspect"},{"type":"text","text":"reading"},{"type":"tool_use","id":"tu_1","name":"Read","input":{"path":"parser.rs"}}],"usage":{"input_tokens":100,"cache_read_input_tokens":40,"output_tokens":25}}}"#,
        r#"{"type":"user","timestamp":"2026-12-25T10:00:02Z","sessionId":"cc-1","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu_1","content":"fn parse() {}"}]}}"#,
    ];
    let codex_lines = [
        r#"{"type":"session_meta","timestamp":"2026-12-25T11:00:00Z","payload":{"id":"cx-1","cwd":"/repo","model":"gpt-5","git":{"repository_url":"https://github.com/org/repo","branch":"feat"}}}"#,
        r#"{"type":"response_item","timestamp":"2026-12-25T11:00:01Z","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"fix bug"}]}}"#,
        r#"{"type":"response_item","timestamp":"2026-12-25T11:00:02Z","payload":{"type":"function_call","call_id":"call_1","name":"shell","arguments":"{\"cmd\":\"cargo test\"}"}}"#,
    ];
    let cursor_lines = [
        r#"{"role":"user","timestamp":"2026-12-25T12:00:00Z","cwd":"/repo","message":{"content":[{"type":"text","text":"explain lib.rs"}]}}"#,
        r#"{"role":"assistant","timestamp":"2026-12-25T12:00:01Z","message":{"model":"claude-opus-4","content":[{"type":"text","text":"exports public API"}],"usage":{"input_tokens":64,"output_tokens":18}}}"#,
    ];
    let antigravity_lines = [
        r#"{"timestamp":"2026-12-25T13:00:00Z","role":"user","parts":[{"text":"grep foo"}]}"#,
        r#"{"timestamp":"2026-12-25T13:00:01Z","role":"model","model":"gemini-3","parts":[{"thought":true,"text":"plan"},{"text":"found"},{"functionCall":{"id":"fc_1","name":"grep","args":{"q":"foo"}}}],"usageMetadata":{"promptTokenCount":50,"cachedContentTokenCount":10,"candidatesTokenCount":12}}"#,
    ];

    let config = SegmentConfig {
        max_steps_per_segment: 2,
        user_id: Some("engineer-1".to_owned()),
        redaction_version: "v1".to_owned(),
        opt_in_training: true,
        ..SegmentConfig::default()
    };

    let fixtures: [(&str, &str, &[&str]); 4] = [
        ("claude-code", "cc-1", &claude_lines),
        ("codex", "cx-1", &codex_lines),
        ("cursor", "cur-1", &cursor_lines),
        ("antigravity", "ag-1", &antigravity_lines),
    ];

    let mut total_staged = 0usize;
    for (harness, session_id, lines) in fixtures {
        let (steps, meta) = parse_raw_lines(harness, lines);
        let mut cursor = SessionCursor::new(harness, session_id);
        let segments = segment_steps(steps, &meta, &mut cursor, &config).unwrap();
        let receipts = append_segments(staging, &segments).await.unwrap();
        assert_eq!(receipts.len(), segments.len());
        total_staged += segments.len();
    }

    // claude-code (3 steps -> 2 segs), codex (2 steps -> 1 seg), cursor (2 steps -> 1 seg), antigravity (2 steps -> 1 seg)
    assert_eq!(total_staged, 5);

    let compacted_receipts = compact_staging_to_target(staging, compacted, true)
        .await
        .unwrap();
    assert_eq!(compacted_receipts.len(), 5);

    let stored = read_segments(compacted).await.unwrap();
    assert_eq!(stored.len(), 5);
    for seg in &stored {
        seg.trajectory.validate().unwrap();
        assert_eq!(seg.user_id.as_deref(), Some("engineer-1"));
        assert!(seg.opt_in_training);
    }

    // Spot-check Claude Code segment 0 (tool call + tokens) and segment 1 (tool result observation).
    assert_eq!(stored[0].trajectory_id, "claude-code:cc-1:0");
    assert_eq!(stored[0].trajectory.steps[0].source, AtifSource::User);
    assert_eq!(stored[0].trajectory.steps[1].tool_calls.len(), 1);
    assert_eq!(
        stored[0].trajectory.steps[1].tool_calls[0].function_name,
        "Read"
    );
    assert_eq!(
        stored[0]
            .trajectory
            .final_metrics
            .as_ref()
            .unwrap()
            .total_prompt_tokens,
        Some(100)
    );

    assert_eq!(stored[1].trajectory_id, "claude-code:cc-1:1");
    assert_eq!(stored[1].trajectory.steps[0].step_id, 3);
    assert_eq!(
        stored[1].trajectory.steps[0]
            .observation
            .as_ref()
            .unwrap()
            .results[0]
            .content,
        "fn parse() {}"
    );

    // Spot-check Codex metadata propagation.
    assert_eq!(stored[2].trajectory_id, "codex:cx-1:0");
    assert_eq!(
        stored[2].git_repo.as_deref(),
        Some("https://github.com/org/repo")
    );
    assert_eq!(stored[2].git_branch.as_deref(), Some("feat"));

    // Spot-check Antigravity reasoning + function call + usage metrics.
    assert_eq!(stored[4].trajectory_id, "antigravity:ag-1:0");
    assert_eq!(
        stored[4].trajectory.steps[1].reasoning_content.as_deref(),
        Some("plan")
    );
    assert_eq!(
        stored[4].trajectory.steps[1].tool_calls[0].function_name,
        "grep"
    );
}
