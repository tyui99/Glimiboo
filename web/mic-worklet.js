/* Microphone worklet: 160 ms control frames at 16 kHz, each with a sequence number.
 *
 * 160 ms is the *transport/control* cadence. The model still consumes ~1 s of audio per
 * turn (the server aggregates six frames), so this changes responsiveness and auditing,
 * not the model window.
 *
 * The browser may refuse to open an AudioContext at 16 kHz, so the worklet
 * resamples whatever it gets (usually 48 kHz) down to 16 kHz itself. Each chunk is
 * posted as Int16 PCM plus the RMS level, which the page uses for barge-in.
 */
class MicChunk extends AudioWorkletProcessor {
  constructor() {
    super();
    this.target = 16000;
    this.chunk = 2560;            // 160 ms at 16 kHz
    this.seq = 0;
    this.buf = new Float32Array(this.chunk);
    this.fill = 0;
    this.ratio = sampleRate / this.target;
    this.pos = 0;                 // fractional read position into input
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const x = input[0];

    // Linear resample sampleRate -> 16000 by walking a fractional index.
    while (this.pos < x.length) {
      const i0 = Math.floor(this.pos);
      const frac = this.pos - i0;
      const s0 = x[i0];
      const s1 = i0 + 1 < x.length ? x[i0 + 1] : s0;
      this.buf[this.fill++] = s0 + (s1 - s0) * frac;
      if (this.fill === this.chunk) {
        let sum = 0;
        const pcm = new Int16Array(this.chunk);
        for (let i = 0; i < this.chunk; i++) {
          const v = Math.max(-1, Math.min(1, this.buf[i]));
          pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
          sum += v * v;
        }
        this.port.postMessage({ pcm, rms: Math.sqrt(sum / this.chunk), seq: this.seq++,
                                ts: currentTime * 1000 }, [pcm.buffer]);
        this.fill = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= x.length;
    return true;
  }
}

registerProcessor('mic-chunk', MicChunk);
