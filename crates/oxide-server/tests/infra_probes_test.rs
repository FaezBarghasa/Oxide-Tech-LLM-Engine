use axum::http::StatusCode;
use axum_test::TestServer;
use oxide_server::server::MockEngineContext;
use std::sync::atomic::Ordering;

#[tokio::test]
async fn test_healthz_readyz_and_drain_transition() {
    let ctx = MockEngineContext::new();
    let draining = ctx.state.is_draining.clone();
    let server = TestServer::new(oxide_server::create_router(ctx.state));

    let res = server.get("/healthz").await;
    res.assert_status_ok();

    let res = server.get("/readyz").await;
    res.assert_status_ok();

    // Flip draining flag (simulating SIGTERM)
    draining.store(true, Ordering::Release);

    // Liveness stays 200; readiness flips to 503
    server.get("/healthz").await.assert_status_ok();
    server
        .get("/readyz")
        .await
        .assert_status(StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn test_prometheus_metrics_and_429_admission_control() {
    let mut ctx = MockEngineContext::new();
    // Force saturation with 0 available permits
    ctx.state = ctx.state.with_max_concurrency(1);
    let _held = ctx
        .state
        .admission_semaphore
        .clone()
        .try_acquire_owned()
        .unwrap();

    let server = TestServer::new(oxide_server::create_router(ctx.state));

    let res = server
        .post("/v1/chat/completions")
        .json(&serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4
        }))
        .await;
    res.assert_status(StatusCode::TOO_MANY_REQUESTS);
    res.assert_header("retry-after", "1");

    let metrics_res = server.get("/metrics").await;
    metrics_res.assert_status_ok();
    let body = metrics_res.text();
    assert!(body.contains("oxide_up 1"));
    assert!(body.contains("oxide_ready 1"));
    assert!(body.contains("oxide_requests_total{status=\"429\"} 1"));
    assert!(body.contains("oxide_ttft_seconds_bucket"));
    assert!(body.contains("oxide_tpot_seconds_bucket"));
}
