import type {
  VoiceGateClientOptions,
  VoiceGateState,
  VoiceSegment,
} from "./types.js";
import { PCM_WORKLET_CODE } from "./worklet.js";

function joinParts(parts: string[]): string {
  let out = "";
  for (const raw of parts) {
    const piece = raw.trim();
    if (!piece) continue;
    if (!out) {
      out = piece;
      continue;
    }
    const prevAscii = /[A-Za-z0-9]$/.test(out);
    const nextAscii = /^[A-Za-z0-9]/.test(piece);
    out = prevAscii && nextAscii ? `${out} ${piece}` : `${out}${piece}`;
  }
  return out;
}

function toWebSocketUrl(baseUrl: string, token?: string): string {
  const trimmed = baseUrl.replace(/\/+$/, "");
  let wsBase: string;
  if (trimmed.startsWith("ws://") || trimmed.startsWith("wss://")) {
    wsBase = trimmed;
  } else if (trimmed.startsWith("https://")) {
    wsBase = `wss://${trimmed.slice("https://".length)}`;
  } else if (trimmed.startsWith("http://")) {
    wsBase = `ws://${trimmed.slice("http://".length)}`;
  } else {
    const proto =
      typeof window !== "undefined" && window.location.protocol === "https:"
        ? "wss:"
        : "ws:";
    const host =
      typeof window !== "undefined" ? window.location.host : "localhost:8765";
    wsBase = `${proto}//${host}${trimmed.startsWith("/") ? trimmed : `/${trimmed}`}`;
  }

  const endpoint = wsBase.endsWith("/v1/transcribe")
    ? wsBase
    : `${wsBase}/v1/transcribe`;
  if (!token) return endpoint;
  const sep = endpoint.includes("?") ? "&" : "?";
  return `${endpoint}${sep}token=${encodeURIComponent(token)}`;
}

export class VoiceGateClient {
  private opts: VoiceGateClientOptions;
  private state: VoiceGateState = this.createInitialState();
  private ws: WebSocket | null = null;
  private mediaStream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private scriptNode: ScriptProcessorNode | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletBlobUrl: string | null = null;

  constructor(options: VoiceGateClientOptions) {
    this.opts = options;
  }

  public getState(): VoiceGateState {
    return { ...this.state, segments: [...this.state.segments] };
  }

  public updateOptions(partial: Partial<VoiceGateClientOptions>): void {
    this.opts = { ...this.opts, ...partial };
    if (
      partial.context !== undefined &&
      this.ws &&
      this.ws.readyState === WebSocket.OPEN
    ) {
      this.ws.send(JSON.stringify({ type: "config", context: partial.context }));
    }
  }

  public reset(): void {
    this.state = this.createInitialState();
    this.emitState();
  }

  public async start(): Promise<void> {
    if (
      this.state.status === "connecting" ||
      this.state.status === "recording"
    ) {
      return;
    }

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices?.getUserMedia
    ) {
      this.fail(
        "当前环境不支持麦克风采集（提示：非 localhost 站点必须使用 HTTPS 才能调用麦克风）"
      );
      return;
    }

    this.state = {
      ...this.createInitialState(),
      status: "connecting",
    };
    this.emitState();

    try {
      const token =
        typeof this.opts.token === "function"
          ? await this.opts.token()
          : this.opts.token;

      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      const wsUrl = toWebSocketUrl(this.opts.url, token);
      await this.connectWebSocket(wsUrl);
      await this.startAudioCapture();

      this.state.status = "recording";
      this.emitState();
    } catch (err) {
      this.cleanupAudio();
      this.cleanupWs();
      const msg = err instanceof Error ? err.message : String(err);
      this.fail(msg);
    }
  }

  public async stop(): Promise<void> {
    if (this.state.status !== "recording" && this.state.status !== "connecting") {
      return;
    }

    this.cleanupAudio();
    this.state.audioLevel = 0;

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.state.status = "finalizing";
      this.emitState();
      this.ws.send(JSON.stringify({ type: "stop" }));
    } else {
      this.state.status = "idle";
      this.emitState();
      this.cleanupWs();
    }
  }

  public cancel(): void {
    this.cleanupAudio();
    this.cleanupWs();
    this.state.status = "idle";
    this.state.audioLevel = 0;
    this.state.interimText = "";
    this.emitState();
  }

  public async toggle(): Promise<void> {
    if (
      this.state.status === "recording" ||
      this.state.status === "connecting"
    ) {
      await this.stop();
    } else {
      await this.start();
    }
  }

  public destroy(): void {
    this.cancel();
  }

  private createInitialState(): VoiceGateState {
    return {
      status: "idle",
      text: "",
      committedText: "",
      interimText: "",
      rawText: "",
      segments: [],
      audioLevel: 0,
      provider: null,
      polishProvider: null,
      error: null,
    };
  }

  private recomputeTexts(): void {
    const committed = joinParts(this.state.segments.map((s) => s.text));
    const rawCommitted = joinParts(this.state.segments.map((s) => s.rawText));
    this.state.committedText = committed;
    this.state.text = joinParts([committed, this.state.interimText]);
    this.state.rawText = joinParts([rawCommitted, this.state.interimText]);
  }

  private emitState(): void {
    this.opts.onStateChange?.(this.getState());
  }

  private fail(message: string): void {
    this.state.status = "error";
    this.state.error = message;
    this.state.audioLevel = 0;
    this.emitState();
    this.opts.onError?.(message);
  }

  private connectWebSocket(wsUrl: string): Promise<void> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      this.ws = ws;
      let settled = false;

      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            type: "start",
            provider: this.opts.provider,
            sample_rate: this.opts.sampleRate ?? 16000,
            language: this.opts.language ?? "zh",
            polish_mode: this.opts.polishMode ?? "segment",
            live_clean: this.opts.liveClean ?? true,
            context: this.opts.context ?? "",
          })
        );
      };

      ws.onmessage = (event) => {
        if (typeof event.data !== "string") return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data);
        } catch {
          return;
        }

        const type = String(msg.type ?? "");
        if (type === "ready") {
          this.state.provider = String(msg.provider ?? "");
          this.state.polishProvider = String(msg.polish_provider ?? "");
          this.emitState();
          if (!settled) {
            settled = true;
            resolve();
          }
          return;
        }

        if (type === "interim") {
          this.state.interimText = String(msg.text ?? "");
          this.recomputeTexts();
          this.emitState();
          return;
        }

        if (type === "segment_final") {
          const segId = String(msg.segment_id ?? `seg_${this.state.segments.length + 1}`);
          const text = String(msg.text ?? "");
          const rawText = String(msg.raw_text ?? text);
          const idx = this.state.segments.findIndex((s) => s.segmentId === segId);
          const nextSeg: VoiceSegment = {
            segmentId: segId,
            rawText,
            text,
            polished: false,
          };
          if (idx >= 0) {
            this.state.segments[idx] = nextSeg;
          } else {
            this.state.segments.push(nextSeg);
          }
          this.state.interimText = "";
          this.recomputeTexts();
          this.emitState();
          return;
        }

        if (type === "segment_polished") {
          const segId = String(msg.segment_id ?? "");
          const text = String(msg.text ?? "");
          const rawText = String(msg.raw_text ?? text);
          const existing = this.state.segments.find((s) => s.segmentId === segId);
          if (existing) {
            existing.text = text;
            existing.polished = true;
          } else if (segId) {
            this.state.segments.push({
              segmentId: segId,
              rawText,
              text,
              polished: true,
            });
          }
          this.recomputeTexts();
          this.emitState();
          return;
        }

        if (type === "done") {
          const finalText = String(msg.text ?? this.state.committedText);
          const rawFull = String(msg.raw_text ?? this.state.rawText);
          this.state.interimText = "";
          this.state.committedText = finalText;
          this.state.text = finalText;
          this.state.rawText = rawFull;
          this.state.status = "idle";
          this.state.audioLevel = 0;
          this.emitState();
          this.opts.onDone?.({
            text: finalText,
            rawText: rawFull,
            segments: [...this.state.segments],
          });
          this.cleanupWs();
          return;
        }

        if (type === "error") {
          const message = String(msg.message ?? "VoiceGate error");
          if (!settled) {
            settled = true;
            reject(new Error(message));
          } else {
            this.cleanupAudio();
            this.cleanupWs();
            this.fail(message);
          }
        }
      };

      ws.onerror = () => {
        if (!settled) {
          settled = true;
          reject(new Error("无法连接到 VoiceGate WebSocket 服务"));
        }
      };

      ws.onclose = (ev) => {
        if (!settled) {
          settled = true;
          reject(
            new Error(ev.reason || `WebSocket closed (code=${ev.code})`)
          );
          return;
        }
        if (
          this.state.status === "recording" ||
          this.state.status === "finalizing"
        ) {
          this.cleanupAudio();
          this.state.status = "idle";
          this.state.audioLevel = 0;
          this.emitState();
        }
      };
    });
  }

  private async startAudioCapture(): Promise<void> {
    if (!this.mediaStream) return;
    const targetSampleRate = this.opts.sampleRate ?? 16000;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;

    const ctx = new AudioCtx();
    this.audioCtx = ctx;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    const source = ctx.createMediaStreamSource(this.mediaStream);
    this.sourceNode = source;

    if (ctx.audioWorklet) {
      const blob = new Blob([PCM_WORKLET_CODE], {
        type: "application/javascript",
      });
      this.workletBlobUrl = URL.createObjectURL(blob);
      await ctx.audioWorklet.addModule(this.workletBlobUrl);

      const node = new AudioWorkletNode(ctx, "voicegate-pcm-processor", {
        processorOptions: {
          targetSampleRate,
          chunkMs: 100,
        },
      });
      node.port.onmessage = (event: MessageEvent<{ pcm: ArrayBuffer; level: number }>) => {
        const { pcm, level } = event.data;
        this.state.audioLevel = level;
        this.emitState();
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(pcm);
        }
      };
      source.connect(node);
      this.workletNode = node;
    } else {
      // Fallback for older browsers without AudioWorklet
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      const ratio = ctx.sampleRate / targetSampleRate;
      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        const outLen = Math.max(1, Math.floor(input.length / ratio));
        const pcm = new Int16Array(outLen);
        let sumSq = 0;
        for (let i = 0; i < outLen; i++) {
          const s = Math.max(-1, Math.min(1, input[Math.floor(i * ratio)] ?? 0));
          sumSq += s * s;
          pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        this.state.audioLevel = Math.min(1, Math.sqrt(sumSq / outLen) * 3.2);
        this.emitState();
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(pcm.buffer);
        }
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      this.scriptNode = processor;
    }
  }

  private cleanupAudio(): void {
    try {
      this.workletNode?.disconnect();
      this.scriptNode?.disconnect();
      this.sourceNode?.disconnect();
    } catch {
      // ignore disconnect errors
    }
    this.workletNode = null;
    this.scriptNode = null;
    this.sourceNode = null;

    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.stop();
      }
      this.mediaStream = null;
    }

    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }

    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }
  }

  private cleanupWs(): void {
    if (this.ws) {
      try {
        this.ws.onclose = null;
        this.ws.onerror = null;
        this.ws.onmessage = null;
        if (
          this.ws.readyState === WebSocket.OPEN ||
          this.ws.readyState === WebSocket.CONNECTING
        ) {
          this.ws.close();
        }
      } catch {
        // ignore close errors
      }
      this.ws = null;
    }
  }
}
