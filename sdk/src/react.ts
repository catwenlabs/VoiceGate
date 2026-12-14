import { useCallback, useEffect, useRef, useState } from "react";
import { VoiceGateClient } from "./client.js";
import type { VoiceGateClientOptions, VoiceGateState } from "./types.js";

export type UseVoiceGateOptions = Omit<VoiceGateClientOptions, "onStateChange">;

export interface UseVoiceGateReturn extends VoiceGateState {
  start: () => Promise<void>;
  stop: () => Promise<void>;
  toggle: () => Promise<void>;
  cancel: () => void;
  reset: () => void;
  isRecording: boolean;
  isBusy: boolean;
}

const INITIAL_STATE: VoiceGateState = {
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

export function useVoiceGate(options: UseVoiceGateOptions): UseVoiceGateReturn {
  const [state, setState] = useState<VoiceGateState>(INITIAL_STATE);
  const clientRef = useRef<VoiceGateClient | null>(null);

  if (!clientRef.current) {
    clientRef.current = new VoiceGateClient({
      ...options,
      onStateChange: (next) => setState(next),
    });
  }

  useEffect(() => {
    clientRef.current?.updateOptions({
      url: options.url,
      token: options.token,
      provider: options.provider,
      context: options.context,
      language: options.language,
      polishMode: options.polishMode,
      liveClean: options.liveClean,
      sampleRate: options.sampleRate,
      onDone: options.onDone,
      onError: options.onError,
    });
  }, [
    options.url,
    options.token,
    options.provider,
    options.context,
    options.language,
    options.polishMode,
    options.liveClean,
    options.sampleRate,
    options.onDone,
    options.onError,
  ]);

  useEffect(() => {
    return () => {
      clientRef.current?.destroy();
    };
  }, []);

  const start = useCallback(async () => {
    await clientRef.current?.start();
  }, []);

  const stop = useCallback(async () => {
    await clientRef.current?.stop();
  }, []);

  const toggle = useCallback(async () => {
    await clientRef.current?.toggle();
  }, []);

  const cancel = useCallback(() => {
    clientRef.current?.cancel();
  }, []);

  const reset = useCallback(() => {
    clientRef.current?.reset();
  }, []);

  return {
    ...state,
    start,
    stop,
    toggle,
    cancel,
    reset,
    isRecording: state.status === "recording",
    isBusy:
      state.status === "connecting" ||
      state.status === "recording" ||
      state.status === "finalizing",
  };
}
