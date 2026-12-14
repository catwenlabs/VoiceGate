# VoiceGate

Self-hosted, WeChat-style **real-time streaming voice-to-clean-text gateway** with pluggable local/cloud ASR engines and async LLM filler-word removal.

说话的同时实时显示文字并动态修正；停顿或结束时自动去除「嗯、啊、那个、就是说」等口语语气词，并结合业务上下文（如当前学科/项目术语）纠正同音错字。一次部署，多个项目通过统一的 WebSocket 协议与前端 SDK 复用。

---

## Highlights

- **开箱即用的纯 CPU 本地开源流式识别**：默认内置 [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx) 中英双语流式 Paraformer + CT-Transformer 标点模型，纯 CPU 即可低延迟逐字输出，零语音 API 费用、语音数据不出内网。
- **双层去语气词 & 术语纠偏**：
  - 说话过程中：零延迟本地规则过滤明显口头禅与口吃，不卡顿实时字流；
  - 句末停顿 / 结束录音时：异步调用任意 **OpenAI 兼容 LLM**（GLM / DeepSeek / Qwen / Ollama / OpenAI）按 `context` 原地平滑替换成干净文本，不阻塞下一句继续说；未配置 LLM Key 时自动降级本地规则。
- **可插拔多平台 Provider 架构**：对外协议完全统一，内置 3 个可切换 ASR Provider：
  1. `sherpa`（默认 · 本地 CPU 开源流式）
  2. `dashscope`（阿里云百炼 `paraformer-realtime-v2` 实时流式）
  3. `openai_compatible`（任意 OpenAI `/audio/transcriptions` 接口，如硅基流动 `SenseVoiceSmall` / Groq / OpenAI Whisper，带服务端 VAD 分段）
- **公网/内网双模式鉴权**：支持主 API Key 签发短期签名 WS Token（`POST /v1/auth/token`，防止前端暴露主密钥），也支持静态 Token 或本地开放模式 + CORS Origin 白名单。
- **国内网络友好**：本地 `./models` 挂载卷优先，自动下载支持镜像前缀（`VOICEGATE_MODEL_MIRROR_URL`）与断点续传；`/health` 区分 `loading / ready / degraded`。
- **内置 `/demo` 实测页 + 零配置 TypeScript SDK**：内联 `AudioWorklet`（自动降采样至 16kHz Int16 PCM + 实时音量电平），附带 React Hook `useVoiceGate`。

---

## Quick Start (Docker Compose)

```bash
git clone https://github.com/catwenlabs/VoiceGate.git
cd VoiceGate
cp .env.example .env
# 可选：在 .env 中填入你的 OpenAI 兼容 LLM Key 开启语义去语气词；国内网络可设 VOICEGATE_MODEL_MIRROR_URL
docker compose up -d
```

打开浏览器访问 `http://localhost:8765/demo` 即可直接开麦实测。

> **提示（HTTPS 要求）**：浏览器仅允许 `localhost` 或 **HTTPS** 站点调用麦克风权限。部署到服务器后，请通过 Caddy / Nginx 反代 HTTPS 并开启 WebSocket `Upgrade`。

### Nginx WebSocket 反代示例

```nginx
location / {
    proxy_pass http://127.0.0.1:8765;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_read_timeout 3600s;
}
```

---

## Local Development

```bash
# 1. Python backend (requires Python 3.11+ and uv)
uv sync --extra sherpa --extra dev
cp .env.example .env
uv run voicegate

# 2. Run automated tests
uv run pytest -v

# 3. Build TypeScript SDK
cd sdk && npm install && npm run build
```

---

## Frontend SDK Usage (`@catwenlabs/voicegate-client`)

### Vanilla TypeScript / Browser

```ts
import { VoiceGateClient } from "@catwenlabs/voicegate-client";

const client = new VoiceGateClient({
  url: "https://voice.example.com",
  token: async () => {
    const res = await fetch("/api/voice-token"); // your backend calls POST /v1/auth/token
    return (await res.json()).token;
  },
  context: "当前课程：宏观经济学 - 货币乘数",
  polishMode: "segment",
  onStateChange(state) {
    // state.committedText (normal) + state.interimText (gray draft) + state.audioLevel (0..1)
    console.log(state.text);
  },
  onDone({ text }) {
    console.log("最终干净文本：", text);
  },
});

await client.start();
// ...speak...
await client.stop();
```

### React Hook

```tsx
import { useVoiceGate } from "@catwenlabs/voicegate-client/react";

export function VoiceComposer({ topic }: { topic: string }) {
  const voice = useVoiceGate({
    url: process.env.NEXT_PUBLIC_VOICEGATE_URL!,
    context: topic,
    polishMode: "segment",
  });

  return (
    <div>
      <p>
        <span>{voice.committedText}</span>
        <span style={{ opacity: 0.5 }}>{voice.interimText}</span>
      </p>
      <button onClick={() => voice.toggle()}>
        {voice.isRecording ? "停止说话" : "开始说话"}
      </button>
    </div>
  );
}
```

---

## Documentation

- [Debian + Dockge Deployment Guide](docs/DEPLOY_DEBIAN_DOCKGE.md) ([Dockge `compose.yaml`](deploy/dockge/compose.yaml))
- [WebSocket & HTTP Protocol](docs/PROTOCOL.md)
- [Adding New ASR / Polish Providers](docs/PROVIDERS.md)
