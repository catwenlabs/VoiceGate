export type PolishMode = "segment" | "final" | "off";

export type VoiceGateStatus =
  | "idle"
  | "connecting"
  | "recording"
  | "finalizing"
  | "error";

export interface VoiceSegment {
  segmentId: string;
  rawText: string;
  text: string;
  polished: boolean;
}

export interface VoiceGateState {
  status: VoiceGateStatus;
  /** Live combined transcript (finalized + polished segments + current interim). */
  text: string;
  /** Finalized/polished text only (without active interim draft). */
  committedText: string;
  /** Currently spoken interim draft (render in lighter/gray style). */
  interimText: string;
  /** Untouched raw ASR transcript for diff/debugging. */
  rawText: string;
  segments: VoiceSegment[];
  /** Live microphone RMS level in [0, 1] for waveform visualization. */
  audioLevel: number;
  provider: string | null;
  polishProvider: string | null;
  error: string | null;
}

export interface VoiceGateClientOptions {
  /** Base HTTP or WS URL of your VoiceGate server (e.g. "https://voice.example.com" or "ws://localhost:8765"). */
  url: string;
  /** Optional static token, or async getter that fetches a short-lived token from your backend. */
  token?: string | (() => Promise<string | undefined> | string | undefined);
  /** Optional ASR provider override (e.g. "sherpa", "dashscope", "openai_compatible"). */
  provider?: string;
  /** Domain context passed to ASR/LLM polisher (e.g. "当前课程：宏观经济学"). */
  context?: string;
  language?: string;
  polishMode?: PolishMode;
  liveClean?: boolean;
  sampleRate?: number;
  onStateChange?: (state: VoiceGateState) => void;
  onDone?: (result: { text: string; rawText: string; segments: VoiceSegment[] }) => void;
  onError?: (message: string) => void;
}
