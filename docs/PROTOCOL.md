# VoiceGate Protocol Specification (v1)

VoiceGate exposes a minimal HTTP + WebSocket interface designed so any web or mobile client can obtain WeChat-style real-time streaming transcription with live filler-word removal regardless of the underlying ASR engine.

---

## 1. Authentication

VoiceGate supports three authentication modes controlled by environment variables:

1. **Open / Local Dev Mode** (default when both `VOICEGATE_API_KEYS` and `VOICEGATE_STATIC_TOKEN` are empty): no token required.
2. **Static Token Mode** (`VOICEGATE_STATIC_TOKEN=...`): clients pass `?token=<STATIC_TOKEN>` or `Authorization: Bearer <STATIC_TOKEN>`.
3. **Signed Short-Lived WS Token Mode** (`VOICEGATE_API_KEYS=key1,key2`):
   - Your application backend calls `POST /v1/auth/token` with header `Authorization: Bearer <API_KEY>` (or `X-API-Key: <API_KEY>`).
   - VoiceGate returns a short-lived HMAC-SHA256 signed token (`vg1.<payload>.<sig>`).
   - The browser connects to `WS /v1/transcribe?token=<WS_TOKEN>` without ever exposing your master API key.

---

## 2. HTTP Endpoints

### `GET /health`
Returns server readiness without failing while local models are still downloading:
```json
{
  "status": "ready",
  "version": "0.1.0",
  "default_asr_provider": "sherpa",
  "auth_mode": "open",
  "providers": [
    {
      "name": "sherpa",
      "kind": "asr",
      "label": "Sherpa-ONNX Local Streaming (CPU)",
      "streaming": true,
      "local": true,
      "state": "ready",
      "detail": "sherpa-onnx-streaming-paraformer-bilingual-zh-en + punctuation"
    }
  ]
}
```
`status` is one of `"ready" | "loading" | "degraded"`.

### `GET /v1/providers`
Lists registered ASR and Polish providers and their current state (`ready | loading | unconfigured | error`).

### `POST /v1/auth/token`
Headers: `Authorization: Bearer <API_KEY>` or `X-API-Key: <API_KEY>`

Body (optional):
```json
{
  "subject": "studyos-user-123",
  "ttl_seconds": 300,
  "allowed_provider": "sherpa"
}
```
Response:
```json
{
  "token": "vg1.eyJ...",
  "expires_at": 1765682000,
  "ttl_seconds": 300
}
```

### `POST /v1/polish`
Standalone endpoint to remove filler words and correct domain terms in raw transcript text:
```json
{
  "text": "嗯那个我觉得货币成数其实就是银行放贷创造货币的过程",
  "context": "宏观经济学：货币乘数",
  "history": []
}
```
Response:
```json
{
  "text": "我觉得货币乘数其实就是银行放贷创造货币的过程。",
  "raw_text": "嗯那个我觉得货币成数其实就是银行放贷创造货币的过程",
  "provider": "openai_compatible",
  "changed": true
}
```

---

## 3. Streaming WebSocket (`WS /v1/transcribe`)

Connect to `ws(s)://<host>/v1/transcribe?token=<TOKEN>`.

### Client -> Server Frames

1. **Start Config (JSON Text Frame, sent first)**:
   ```json
   {
     "type": "start",
     "provider": "sherpa",
     "sample_rate": 16000,
     "language": "zh",
     "polish_mode": "segment",
     "live_clean": true,
     "context": "当前课程：宏观经济学"
   }
   ```
   - `polish_mode`:
     - `"segment"` (default): asynchronously polish each finalized sentence on VAD pause without blocking continued speech.
     - `"final"`: skip per-sentence LLM calls and run one full-transcript polish when the user stops speaking.
     - `"off"`: disable post-polish completely.
2. **Audio Stream (Binary Frames)**:
   - Raw mono **16-bit signed little-endian PCM** (`Int16Array`), recommended 16000 Hz, ~100ms per frame (3200 bytes).
3. **Optional Dynamic Context Update (JSON Text Frame)**:
   ```json
   { "type": "config", "context": "新话题关键词" }
   ```
4. **Stop Signal (JSON Text Frame)**:
   ```json
   { "type": "stop" }
   ```
   Tells VoiceGate to flush the final tokens, finish any pending polish tasks, and return `done`.

### Server -> Client Frames

1. **`ready`**: session initialized, safe to stream audio.
   ```json
   {
     "type": "ready",
     "session_id": "vg_a1b2c3d4e5f6",
     "provider": "sherpa",
     "polish_provider": "openai_compatible",
     "polish_mode": "segment"
   }
   ```
2. **`interim`**: live partial text updated continuously while speaking (render in muted/gray text).
   ```json
   {
     "type": "interim",
     "segment_id": "seg_1",
     "text": "我觉得货币乘数",
     "raw_text": "嗯那个我觉得货币乘数"
   }
   ```
3. **`segment_final`**: utterance finalized on natural pause / VAD endpoint (render in normal text color).
   ```json
   {
     "type": "segment_final",
     "segment_id": "seg_1",
     "text": "嗯，那个我觉得货币成数就是银行放贷。",
     "raw_text": "嗯，那个我觉得货币成数就是银行放贷。"
   }
   ```
4. **`segment_polished`**: async refined text replacing `segment_id` in place.
   ```json
   {
     "type": "segment_polished",
     "segment_id": "seg_1",
     "text": "我觉得货币乘数就是银行放贷。",
     "raw_text": "嗯，那个我觉得货币成数就是银行放贷。",
     "provider": "openai_compatible"
   }
   ```
5. **`done`**: final aggregated result after client sends `stop`.
   ```json
   {
     "type": "done",
     "session_id": "vg_a1b2c3d4e5f6",
     "text": "我觉得货币乘数就是银行放贷。",
     "raw_text": "嗯，那个我觉得货币成数就是银行放贷。",
     "segments": [
       {
         "segment_id": "seg_1",
         "raw_text": "嗯，那个我觉得货币成数就是银行放贷。",
         "text": "我觉得货币乘数就是银行放贷。",
         "polished": true
       }
     ]
   }
   ```
6. **`error`**: `{ "type": "error", "message": "..." }`
