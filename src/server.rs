//! Optional Axum HTTP service for model-resident transcription.

use crate::AsrBackend;
use axum::{
    extract::DefaultBodyLimit,
    routing::{get, post},
    Router,
};
use std::time::Duration;
use tower_http::trace::TraceLayer;

mod handlers;
mod state;

use handlers::{health, models, status, transcriptions};
use state::AppState;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub queue_timeout: Duration,
    pub max_upload_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            queue_timeout: Duration::from_secs(120),
            max_upload_bytes: 25 * 1024 * 1024,
        }
    }
}

pub fn router(backend: Box<dyn AsrBackend>, config: ServerConfig) -> Router {
    let state = AppState::new(backend, &config);
    Router::new()
        .route("/health", get(health))
        .route("/status", get(status))
        .route("/v1/models", get(models))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .layer(DefaultBodyLimit::max(config.max_upload_bytes))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

pub fn run(backend: Box<dyn AsrBackend>, config: ServerConfig) -> Result<(), String> {
    if config.host.trim().is_empty() {
        return Err("HTTP host must not be empty".into());
    }
    if config.queue_timeout.is_zero() {
        return Err("HTTP queue timeout must be greater than zero".into());
    }
    if config.max_upload_bytes == 0 {
        return Err("HTTP maximum upload size must be greater than zero".into());
    }

    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("audire=info,tower_http=info")
            }),
        )
        .try_init();

    let address = format!("{}:{}", config.host, config.port);
    let max_upload_bytes = config.max_upload_bytes;
    let queue_timeout = config.queue_timeout;
    let app = router(backend, config);
    tokio::runtime::Runtime::new()
        .map_err(|error| format!("failed to create Tokio runtime: {error}"))?
        .block_on(async move {
            let listener = tokio::net::TcpListener::bind(&address)
                .await
                .map_err(|error| format!("failed to bind HTTP server to {address}: {error}"))?;
            println!("HTTP server started at http://{address}");
            println!("Model loaded; GPU inference is serialized");
            println!("Queue timeout: {:.0}s", queue_timeout.as_secs_f64());
            println!("Maximum request body: {max_upload_bytes} bytes");
            println!();
            println!("Endpoints:");
            println!("  GET  /health");
            println!("  GET  /status");
            println!("  GET  /v1/models");
            println!("  POST /v1/audio/transcriptions");
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await
                .map_err(|error| format!("HTTP server error: {error}"))
        })
}

async fn shutdown_signal() {
    if tokio::signal::ctrl_c().await.is_ok() {
        tracing::info!("shutdown signal received");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AsrBackend, AudioBuffer, BackendCapabilities, ModelDescriptor, ModelStatus, Result,
        TranscribeOptions, Transcript,
    };
    use axum::{
        body::{to_bytes, Body},
        http::{header, Request, StatusCode},
    };
    use tower::ServiceExt;

    static MOCK_MODEL: ModelDescriptor = ModelDescriptor {
        id: "mock-asr",
        family: "Mock",
        status: ModelStatus::Candidate,
        priority_languages: ["zh", "en"],
        capabilities: BackendCapabilities {
            streaming: false,
            timestamps: false,
            language_detection: true,
            long_audio: true,
        },
    };

    struct MockBackend;

    impl AsrBackend for MockBackend {
        fn descriptor(&self) -> &ModelDescriptor {
            &MOCK_MODEL
        }

        fn transcribe(
            &mut self,
            audio: &AudioBuffer,
            options: &TranscribeOptions,
        ) -> Result<Transcript> {
            Ok(Transcript {
                text: options
                    .prompt
                    .clone()
                    .unwrap_or_else(|| "hello world".into()),
                language: options.language.clone().or_else(|| Some("en".into())),
                duration_seconds: audio.duration_seconds(),
                processing_seconds: 0.01,
                segments: Vec::new(),
            })
        }
    }

    struct SlowMockBackend;

    impl AsrBackend for SlowMockBackend {
        fn descriptor(&self) -> &ModelDescriptor {
            &MOCK_MODEL
        }

        fn transcribe(
            &mut self,
            audio: &AudioBuffer,
            options: &TranscribeOptions,
        ) -> Result<Transcript> {
            std::thread::sleep(Duration::from_millis(100));
            MockBackend.transcribe(audio, options)
        }
    }

    fn test_router() -> Router {
        router(Box::new(MockBackend), ServerConfig::default())
    }

    fn wav_bytes() -> Vec<u8> {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut writer = hound::WavWriter::new(
            file.reopen().unwrap(),
            hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        for _ in 0..160 {
            writer.write_sample(0_i16).unwrap();
        }
        writer.finalize().unwrap();
        std::fs::read(file.path()).unwrap()
    }

    fn multipart_request(model: &str, response_format: &str) -> Request<Body> {
        let boundary = "audire-test-boundary";
        let mut body = Vec::new();
        for (name, value) in [
            ("model", model.as_bytes()),
            ("prompt", b"test prompt".as_slice()),
            ("response_format", response_format.as_bytes()),
        ] {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            );
            body.extend_from_slice(value);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n",
        );
        body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
        body.extend_from_slice(&wav_bytes());
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn exposes_health_status_and_models() {
        let health = test_router()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        let status = test_router()
            .oneshot(Request::get("/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status_body = to_bytes(status.into_body(), usize::MAX).await.unwrap();
        let status_json: serde_json::Value = serde_json::from_slice(&status_body).unwrap();
        assert_eq!(status_json["backend"], "mock-asr");
        assert_eq!(status_json["gpu_inference_serialized"], true);

        let models = test_router()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let models_body = to_bytes(models.into_body(), usize::MAX).await.unwrap();
        let models_json: serde_json::Value = serde_json::from_slice(&models_body).unwrap();
        assert_eq!(models_json["data"][0]["id"], "mock-asr");
    }

    #[tokio::test]
    async fn transcribes_openai_multipart_as_json() {
        let response = test_router()
            .oneshot(multipart_request("mock-asr", "json"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["text"], "test prompt");
    }

    #[tokio::test]
    async fn rejects_a_model_other_than_the_resident_backend() {
        let response = test_router()
            .oneshot(multipart_request("other-model", "json"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("resident model"));
    }

    #[tokio::test]
    async fn bounds_waiting_requests_with_queue_timeout() {
        let app = router(
            Box::new(SlowMockBackend),
            ServerConfig {
                queue_timeout: Duration::from_millis(10),
                ..ServerConfig::default()
            },
        );
        let first_app = app.clone();
        let first = tokio::spawn(async move {
            first_app
                .oneshot(multipart_request("mock-asr", "json"))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(25)).await;

        let second = app
            .oneshot(multipart_request("mock-asr", "json"))
            .await
            .unwrap();
        assert_eq!(second.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(first.await.unwrap().status(), StatusCode::OK);
    }
}
