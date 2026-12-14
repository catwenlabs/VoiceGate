# Debian + Dockge 部署指南（本地 Sherpa-ONNX 纯 CPU）

本指南面向在 **Debian 12 / 13** 上使用 **Dockge**（`/opt/stacks/<stack>/compose.yaml`）自托管部署 VoiceGate，默认使用 **本地开源 Sherpa-ONNX 纯 CPU 实时流式语音识别**（中英双语 Paraformer + CT-Transformer 标点）。

---

## 1. 服务器资源建议

- **架构**：`amd64`（x86_64）或 `arm64`（aarch64）
- **CPU**：建议 ≥ 2 vCPU（单路实时识别仅需 1~2 线程）
- **内存**：建议 ≥ 2 GB（加载中英 Paraformer + 标点模型常驻约 450~700 MB）
- **磁盘**：建议预留 ≥ 2.5 GB（首次自动下载并解压模型压缩包约 1 GB，解压后自动删除压缩包，常驻目录占用约 1.1 GB）
- **软件**：Docker + Docker Compose v2 + Dockge

---

## 2. 在 Dockge 中创建 Stack

### 方式 A：直接拉取 GHCR 预构建镜像（推荐）

1. 打开 Dockge Web UI，点击 **+ Compose**。
2. Stack Name 填写：`voicegate`（Dockge 会自动在 `/opt/stacks/voicegate/` 下创建 `compose.yaml` 和 `.env`）。
3. 左侧 **YAML** 粘贴 [`deploy/dockge/compose.yaml`](../deploy/dockge/compose.yaml) 的内容。
4. 右侧 **`.env`** 粘贴 [`deploy/dockge/.env.example`](../deploy/dockge/.env.example) 的内容，按需修改：
   - **国内服务器下载加速**：设置 `VOICEGATE_MODEL_MIRROR_URL=https://ghfast.top/`（或其他可用的 GitHub Release 加速前缀）。
   - **公网安全鉴权**（强烈建议）：在 Debian 终端运行 `openssl rand -hex 24` 生成随机密钥，填入 `VOICEGATE_API_KEYS`、`VOICEGATE_TOKEN_SECRET`（如需直接给 `/demo` 或内部调试用，可填 `VOICEGATE_STATIC_TOKEN`），并将 `VOICEGATE_CORS_ORIGINS` 限制为你的前端域名。
   - **CPU 线程数**：按机器核数调整 `VOICEGATE_SHERPA_NUM_THREADS`（2~4 核机器设为 `2`，4 核以上可设 `4`）。
5. 点击 **Deploy** 启动。

### 方式 B：在 Debian 本地构建镜像（如果还没推送到 GHCR 或有本地改动）

在 Debian 终端执行：

```bash
git clone https://github.com/catwenlabs/VoiceGate.git /opt/src/VoiceGate
cd /opt/src/VoiceGate
docker build -t voicegate:local .
```

然后在 Dockge 的 `.env` 中把镜像改为：

```env
VOICEGATE_IMAGE=voicegate:local
```

再点击 **Deploy** 即可。

---

## 3. 首次启动：模型下载与离线预置

### 自动下载（默认）

首次启动后，容器会立刻对外开放 HTTP 端口，并在后台下载以下两个模型到 `/opt/stacks/voicegate/models/`（挂载至容器 `/data/models`）：

1. ASR 模型：`sherpa-onnx-streaming-paraformer-bilingual-zh-en`（约 1 GB 压缩包）
2. 标点模型：`sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8`（约 62 MB 压缩包）

下载支持断点续传，且可在 Dockge 日志或 `/health` 接口实时看到下载百分比：

```bash
curl -s http://127.0.0.1:8765/health | python3 -m json.tool
```

当返回中 `"status": "ready"` 且 `sherpa` 的 `"state": "ready"` 时，即表示模型加载完成。后续重启或更新镜像都会直接复用 `./models` 目录，**秒级启动且零网络下载**。

### 离线/手动预置模型（可选）

如果服务器完全无法访问 GitHub（即使加了镜像），可在其他机器下载并解压后上传到 `/opt/stacks/voicegate/models/`，目录结构如下：

```text
/opt/stacks/voicegate/models/
├── sherpa-onnx-streaming-paraformer-bilingual-zh-en/
│   ├── tokens.txt
│   ├── encoder.int8.onnx   (或 encoder.onnx)
│   └── decoder.int8.onnx   (或 decoder.onnx)
└── sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8/
    └── model.int8.onnx     (或 model.onnx)
```

同时在 Dockge `.env` 中设置 `VOICEGATE_AUTO_DOWNLOAD_MODELS=false`。

---

## 4. 配置 HTTPS 反向代理（必选）

> **重要**：现代浏览器安全策略规定，除 `localhost` 外，**只有 HTTPS 站点才允许调用麦克风**（`navigator.mediaDevices.getUserMedia`）。部署到 Debian 服务器后，必须套一层 HTTPS 反代并开启 WebSocket 升级。

默认 `compose.yaml` 仅监听 `127.0.0.1:8765`，按你使用的反代工具选一种：

### 选项 1：Caddy（最简单，自动签发 HTTPS 证书）

参考 [`deploy/caddy/Caddyfile.example`](../deploy/caddy/Caddyfile.example)：

```caddyfile
voice.example.com {
    reverse_proxy 127.0.0.1:8765 {
        flush_interval -1
    }
}
```

### 选项 2：Nginx + Certbot

参考 [`deploy/nginx/voicegate.conf.example`](../deploy/nginx/voicegate.conf.example)，关键项：
- `proxy_http_version 1.1;`
- `proxy_set_header Upgrade $http_upgrade;`
- `proxy_set_header Connection "upgrade";`
- `proxy_read_timeout 3600s;`
- `proxy_buffering off;`

### 选项 3：Nginx Proxy Manager（如果和 Dockge 一起用）

1. 如果 NPM 运行在 Docker 容器内，需要在 Dockge `.env` 中把 `VOICEGATE_BIND_HOST` 设为宿主机网桥 IP（或把两者加入同一 Docker 网络后填容器名 `voicegate:8765`）。
2. 在 NPM Proxy Host 中务必勾选 **WebSockets Support** 和 **Force SSL**。
3. 在 Advanced 中加入 `proxy_read_timeout 3600s; proxy_buffering off;` 防止长语音连接被超时断开。

---

## 5. 部署验收检查

```bash
# 1. 检查本机健康状态（确认 status 为 ready）
curl -fsS http://127.0.0.1:8765/health

# 2. 检查公网 HTTPS 入口
curl -fsS https://voice.example.com/health
```

随后在浏览器打开 `https://voice.example.com/demo`：
1. 确认右上角状态徽章显示 **服务就绪**，ASR 引擎为 `Sherpa-ONNX Local Streaming (CPU) [ready]`。
2. 如开启了鉴权，在页面「鉴权 Token」栏填入你的 `VOICEGATE_STATIC_TOKEN` 或签发的短期 WS Token。
3. 点击 **开始说话** 或 **按住说话**，边说边观察实时字流、停顿自动加标点以及语气词清理效果。

---

## 6. 常见问题排查

- **点击录音提示拒绝访问麦克风**：检查是否通过 `https://` 访问，而非 `http://服务器IP:8765`。
- **一直显示 `loading`**：在 Dockge 中点击该 Stack 的日志，查看模型下载进度；国内网络请配置 `VOICEGATE_MODEL_MIRROR_URL`。
- **WebSocket 403 / 401**：检查反代是否转发了 `Upgrade` / `Connection` 头，以及 `VOICEGATE_CORS_ORIGINS` 是否包含当前访问域名（注意带 `https://` 且不带末尾 `/`）。
- **容器更新后之前签发的 WS Token 失效**：确保在 `.env` 中固定配置了 `VOICEGATE_TOKEN_SECRET`（未配置时每次重启会随机生成）。
