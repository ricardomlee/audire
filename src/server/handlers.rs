use super::state::AppState;
use crate::{decode_wav_bytes, AudireError, TranscribeOptions, Transcript};
use axum::{
    body::Body,
    extract::{multipart::MultipartRejection, Multipart, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use std::time::Instant;

pub(super) async fn health() -> &'static str {
    "OK"
}

pub(super) async fn status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let runtime = state.status();
    Json(json!({
        "status": "ready",
        "backend": state.descriptor().id,
        "family": state.descriptor().family,
        "busy": runtime.busy,
        "queued_requests": runtime.queued_requests,
        "completed_requests": runtime.completed_requests,
        "failed_requests": runtime.failed_requests,
        "gpu_inference_serialized": true,
        "queue_timeout_seconds": state.queue_timeout().as_secs(),
        "max_upload_bytes": state.max_upload_bytes(),
    }))
}

pub(super) async fn models(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.descriptor().id,
            "object": "model",
            "created": 0,
            "owned_by": "audire",
        }]
    }))
}

pub(super) async fn transcriptions(
    State(state): State<AppState>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart {
        Ok(multipart) => multipart,
        Err(error) => return ApiError::bad_request(error.to_string(), None).into_response(),
    };
    match transcribe_request(state, multipart).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn transcribe_request(
    state: AppState,
    mut multipart: Multipart,
) -> Result<Response, ApiError> {
    let mut request = TranscriptionRequest::default();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string(), None))?
    {
        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "file" => {
                if request.file.is_some() {
                    return Err(ApiError::bad_request(
                        "file must be provided once",
                        Some("file"),
                    ));
                }
                request.filename = field.file_name().map(str::to_owned);
                request.file = Some(
                    field
                        .bytes()
                        .await
                        .map_err(|error| ApiError::bad_request(error.to_string(), Some("file")))?
                        .to_vec(),
                );
            }
            "model" => request.model = Some(field_text(field, "model").await?),
            "language" => request.language = Some(field_text(field, "language").await?),
            "prompt" => request.prompt = Some(field_text(field, "prompt").await?),
            "response_format" => {
                request.response_format = Some(field_text(field, "response_format").await?)
            }
            "stream" => request.stream = Some(field_text(field, "stream").await?),
            "temperature" => request.temperature = Some(field_text(field, "temperature").await?),
            "timestamp_granularities" | "timestamp_granularities[]" => {
                request.timestamp_granularities = true;
                let _ = field_text(field, "timestamp_granularities").await?;
            }
            _ => {
                let _ = field.bytes().await.map_err(|error| {
                    ApiError::bad_request(error.to_string(), Some(name.as_str()))
                })?;
            }
        }
    }

    let request = request.validate(state.descriptor().id)?;
    let audio = decode_wav_bytes(&request.file, 16_000).map_err(|error| {
        ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            format!("invalid WAV upload: {error}"),
            "invalid_request_error",
            Some("file"),
            Some("unsupported_audio_format"),
        )
    })?;
    let queue_started = Instant::now();
    let backend = state.acquire_backend().await.map_err(|_| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "inference queue wait exceeded {} seconds",
                state.queue_timeout().as_secs()
            ),
            "server_error",
            None,
            Some("queue_timeout"),
        )
    })?;
    let queue_seconds = queue_started.elapsed().as_secs_f64();
    let task_state = state.clone();
    let options = TranscribeOptions {
        language: request.language,
        prompt: request.prompt,
        timestamps: false,
    };
    let result = tokio::task::spawn_blocking(move || {
        let _busy = task_state.begin_inference();
        let mut backend = backend;
        backend.transcribe(&audio, &options)
    })
    .await
    .map_err(|error| {
        state.record_failed();
        ApiError::server(format!("inference worker failed: {error}"))
    })?;

    match result {
        Ok(transcript) => {
            state.record_completed();
            Ok(transcription_response(
                transcript,
                request.response_format,
                state.descriptor().id,
                queue_seconds,
            ))
        }
        Err(error) => {
            state.record_failed();
            Err(backend_error(error))
        }
    }
}

async fn field_text(
    field: axum::extract::multipart::Field<'_>,
    name: &str,
) -> Result<String, ApiError> {
    field
        .text()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string(), Some(name)))
}

#[derive(Default)]
struct TranscriptionRequest {
    file: Option<Vec<u8>>,
    filename: Option<String>,
    model: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: Option<String>,
    stream: Option<String>,
    temperature: Option<String>,
    timestamp_granularities: bool,
}

struct ValidatedRequest {
    file: Vec<u8>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: ResponseFormat,
}

impl TranscriptionRequest {
    fn validate(self, resident_model: &str) -> Result<ValidatedRequest, ApiError> {
        let file = self
            .file
            .filter(|file| !file.is_empty())
            .ok_or_else(|| ApiError::bad_request("file is required", Some("file")))?;
        if let Some(filename) = self.filename {
            if !filename.to_ascii_lowercase().ends_with(".wav") {
                return Err(ApiError::new(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "Audire currently accepts WAV uploads only",
                    "invalid_request_error",
                    Some("file"),
                    Some("unsupported_audio_format"),
                ));
            }
        }
        let model = self
            .model
            .filter(|model| !model.trim().is_empty())
            .ok_or_else(|| ApiError::bad_request("model is required", Some("model")))?;
        if model != resident_model {
            return Err(ApiError::bad_request(
                format!("model {model:?} is not loaded; resident model is {resident_model:?}"),
                Some("model"),
            ));
        }
        if self.timestamp_granularities {
            return Err(ApiError::bad_request(
                "timestamp_granularities are not supported by the HTTP service yet",
                Some("timestamp_granularities"),
            ));
        }
        if let Some(stream) = self.stream {
            let stream = parse_bool(&stream, "stream")?;
            if stream {
                return Err(ApiError::bad_request(
                    "streaming transcription is not implemented",
                    Some("stream"),
                ));
            }
        }
        if let Some(temperature) = self.temperature {
            let temperature = temperature.parse::<f32>().map_err(|_| {
                ApiError::bad_request("temperature must be a number", Some("temperature"))
            })?;
            if temperature != 0.0 {
                return Err(ApiError::bad_request(
                    "this deterministic backend supports temperature=0 only",
                    Some("temperature"),
                ));
            }
        }
        let response_format = ResponseFormat::parse(self.response_format.as_deref())?;
        Ok(ValidatedRequest {
            file,
            language: nonempty(self.language),
            prompt: nonempty(self.prompt),
            response_format,
        })
    }
}

fn nonempty(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.trim().is_empty())
}

fn parse_bool(value: &str, name: &'static str) -> Result<bool, ApiError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(ApiError::bad_request(
            format!("{name} must be true or false"),
            Some(name),
        )),
    }
}

#[derive(Clone, Copy)]
enum ResponseFormat {
    Json,
    Text,
}

impl ResponseFormat {
    fn parse(value: Option<&str>) -> Result<Self, ApiError> {
        match value.unwrap_or("json").trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            other => Err(ApiError::bad_request(
                format!("unsupported response_format {other:?}; supported formats: json, text"),
                Some("response_format"),
            )),
        }
    }
}

fn transcription_response(
    transcript: Transcript,
    format: ResponseFormat,
    backend: &str,
    queue_seconds: f64,
) -> Response {
    let processing_seconds = transcript.processing_seconds;
    let builder = Response::builder()
        .status(StatusCode::OK)
        .header("x-audire-backend", backend)
        .header(
            "x-audire-processing-ms",
            format!("{:.3}", processing_seconds * 1_000.0),
        )
        .header(
            "x-audire-queue-ms",
            format!("{:.3}", queue_seconds * 1_000.0),
        );
    match format {
        ResponseFormat::Json => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({ "text": transcript.text }).to_string()))
            .unwrap(),
        ResponseFormat::Text => builder
            .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
            .body(Body::from(transcript.text))
            .unwrap(),
    }
}

fn backend_error(error: AudireError) -> ApiError {
    match error {
        AudireError::UnsupportedOption(_)
        | AudireError::InvalidSampleRate
        | AudireError::EmptyAudio => ApiError::bad_request(error.to_string(), None),
        AudireError::Audio(_) => ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            error.to_string(),
            "invalid_request_error",
            Some("file"),
            Some("unsupported_audio_format"),
        ),
        _ => ApiError::server(error.to_string()),
    }
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
    kind: &'static str,
    param: Option<String>,
    code: Option<&'static str>,
}

impl ApiError {
    fn new(
        status: StatusCode,
        message: impl Into<String>,
        kind: &'static str,
        param: Option<&str>,
        code: Option<&'static str>,
    ) -> Self {
        Self {
            status,
            message: message.into(),
            kind,
            param: param.map(str::to_owned),
            code,
        }
    }

    fn bad_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            param,
            None,
        )
    }

    fn server(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            message,
            "server_error",
            None,
            None,
        )
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({
                "error": {
                    "message": self.message,
                    "type": self.kind,
                    "param": self.param,
                    "code": self.code,
                }
            })),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_supported_openai_options() {
        assert!(matches!(
            ResponseFormat::parse(None).unwrap(),
            ResponseFormat::Json
        ));
        assert!(matches!(
            ResponseFormat::parse(Some("text")).unwrap(),
            ResponseFormat::Text
        ));
        assert!(ResponseFormat::parse(Some("verbose_json")).is_err());
        assert!(!parse_bool("false", "stream").unwrap());
        assert!(parse_bool("maybe", "stream").is_err());
    }
}
