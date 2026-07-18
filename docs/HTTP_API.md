# HTTP API

Audire's optional HTTP service keeps one ASR backend resident and exposes the
OpenAI audio transcription request shape. It follows the same operational
pattern as `gpt-sovits-rs`: health and runtime status are separate, blocking
model work runs outside Tokio's async executor, and mutable GPU inference is
serialized with a queue timeout.

## Build and start

```bash
cargo build --release --features "cuda,http-api"
target/release/audire serve \
  --backend qwen3-asr \
  --model-dir ./models/Qwen3-ASR-0.6B \
  --device cuda \
  --cuda-graph \
  --host 127.0.0.1 \
  --port 8080
```

The model is loaded before the listener starts. A successful `/health` call
therefore means both model loading and socket binding completed. The default
host is loopback; binding `0.0.0.0` exposes the unauthenticated service to the
network and should be done only behind an appropriate trusted proxy or
firewall.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Lightweight readiness check; returns `OK`. |
| `GET` | `/status` | Runtime queue, request counters, limits, and resident backend. |
| `GET` | `/v1/models` | OpenAI-style list containing the one resident backend. |
| `POST` | `/v1/audio/transcriptions` | Multipart audio transcription. |

### Runtime status

```bash
curl http://127.0.0.1:8080/status
```

Example:

```json
{
  "status": "ready",
  "backend": "qwen3-asr-0.6b",
  "family": "Qwen3-ASR",
  "busy": false,
  "queued_requests": 0,
  "completed_requests": 12,
  "failed_requests": 1,
  "gpu_inference_serialized": true,
  "queue_timeout_seconds": 120,
  "max_upload_bytes": 26214400
}
```

`queued_requests` counts requests waiting to acquire the backend. `busy` covers
the blocking transcription call. Counters are process-local and reset after a
restart. A request that waits longer than `--queue-timeout-secs` receives HTTP
503; an inference that has already started is allowed to finish.

## Create transcription

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav \
  -F model=qwen3-asr-0.6b \
  -F language=zh \
  -F prompt='产品名是 Audire' \
  -F response_format=json
```

Default JSON response:

```json
{"text":"这是识别结果。"}
```

Use `-F response_format=text` for a UTF-8 plain-text body. Successful responses
also include:

- `x-audire-backend`: resident backend ID.
- `x-audire-queue-ms`: time spent waiting for the inference worker.
- `x-audire-processing-ms`: backend-reported inference time.

## Compatibility boundary

The accepted multipart fields are:

| Field | Required | Behavior |
| --- | --- | --- |
| `file` | yes | A non-empty WAV file. |
| `model` | yes | Must equal the ID returned by `/v1/models`. |
| `language` | no | ISO-style language code forwarded to the backend. |
| `prompt` | no | Prior text/context forwarded to the backend. |
| `response_format` | no | `json` (default) or `text`. |
| `stream` | no | `false` is accepted; `true` returns HTTP 400. |
| `temperature` | no | `0` is accepted; nonzero values return HTTP 400. |

`timestamp_granularities`, `verbose_json`, `srt`, `vtt`, and non-WAV containers
are not implemented yet. Requests for them fail explicitly. OpenAI's upstream
endpoint accepts a broader set of audio containers and response modes; Audire
currently implements the interoperable subset backed by its native WAV input
and whole-buffer result contract.

Errors use the OpenAI-style envelope:

```json
{
  "error": {
    "message": "model \"other\" is not loaded; resident model is \"qwen3-asr-0.6b\"",
    "type": "invalid_request_error",
    "param": "model",
    "code": null
  }
}
```

## CUDA Graph serving

Use `--cuda-graph` for serialized, repeated service workloads. Graphs are
cached by audio frame shape and decoder token offset, so the first compatible
request uses the eager path, the next captures, and later requests can replay.
The existing `--cuda-graph-max-tokens` limit controls retained decoder graphs
and their memory cost.
