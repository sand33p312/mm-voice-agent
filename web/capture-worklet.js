// Microphone capture on the audio rendering thread.
// Converts whatever rate the AudioContext runs at to 16 kHz mono int16 and
// posts fixed 20 ms frames (320 samples) to the main thread.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.target = 16000;
    this.frameLen = 320;
    this.ratio = sampleRate / this.target;     // e.g. 1, 3 (48 kHz), 2.756 (44.1 kHz)
    this.frame = new Int16Array(this.frameLen);
    this.n = 0;
    this.pos = 0;          // fractional read position (resampler)
    this.lp = 0;           // one-pole low-pass state (anti-alias before decimation)
    this.alpha = this.ratio > 1 ? Math.min(1, 1 / this.ratio) : 1;
    this.prev = 0;
    this.port.onmessage = (e) => { if (e.data === "flush") this.n = 0; };
  }

  push(v) {
    const s = Math.max(-1, Math.min(1, v));
    this.frame[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    if (this.n === this.frameLen) {
      this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
      this.frame = new Int16Array(this.frameLen);
      this.n = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const ch = input[0];
    if (this.ratio === 1) {
      for (let i = 0; i < ch.length; i++) this.push(ch[i]);
      return true;
    }
    // Low-pass then linear-interpolate down to 16 kHz.
    for (let i = 0; i < ch.length; i++) {
      this.lp += this.alpha * (ch[i] - this.lp);
      const cur = this.lp;
      while (this.pos < 1) {
        this.push(this.prev + (cur - this.prev) * this.pos);
        this.pos += this.ratio;
      }
      this.pos -= 1;
      this.prev = cur;
    }
    return true;
  }
}
registerProcessor("capture-processor", CaptureProcessor);
