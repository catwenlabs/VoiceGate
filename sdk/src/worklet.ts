/**
 * Self-contained AudioWorkletProcessor code loaded via Blob URL so consumers
 * never need to configure static file copying in Next.js / Vite / Webpack.
 *
 * Downsamples browser native audio (e.g. 48kHz / 44.1kHz) to 16kHz mono Int16 PCM
 * and emits ~100ms chunks alongside normalized RMS volume level [0, 1].
 */
export const PCM_WORKLET_CODE = `
class VoiceGatePcmProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetRate = opts.targetSampleRate || 16000;
    this.chunkSamples = Math.round(this.targetRate * ((opts.chunkMs || 100) / 1000));
    this.buffer = [];
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const channel = input[0];

    const ratio = sampleRate / this.targetRate;
    if (Math.abs(ratio - 1) < 0.001) {
      for (let i = 0; i < channel.length; i++) {
        this.buffer.push(channel[i]);
      }
    } else {
      const outLen = Math.max(1, Math.floor(channel.length / ratio));
      for (let i = 0; i < outLen; i++) {
        const start = Math.floor(i * ratio);
        const end = Math.min(channel.length, Math.floor((i + 1) * ratio));
        let sum = 0;
        let count = 0;
        for (let j = start; j < end; j++) {
          sum += channel[j];
          count++;
        }
        this.buffer.push(count > 0 ? sum / count : channel[start]);
      }
    }

    while (this.buffer.length >= this.chunkSamples) {
      const slice = this.buffer.splice(0, this.chunkSamples);
      const pcm = new Int16Array(slice.length);
      let sumSq = 0;
      for (let i = 0; i < slice.length; i++) {
        const s = Math.max(-1, Math.min(1, slice[i]));
        sumSq += s * s;
        pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      const rms = Math.min(1, Math.sqrt(sumSq / slice.length) * 3.2);
      this.port.postMessage({ pcm: pcm.buffer, level: rms }, [pcm.buffer]);
    }
    return true;
  }
}

registerProcessor("voicegate-pcm-processor", VoiceGatePcmProcessor);
`;
