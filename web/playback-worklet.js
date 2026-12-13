// Agent voice playback on the audio rendering thread.
//  * plays int16 chunks of the CURRENT turn, resampling from the TTS rate to the device rate
//  * drops chunks of old turns (epoch / turn_id), flushes instantly on "stop" (barge-in)
//  * reports "start" when the first sample of a turn is actually rendered, "end" when it ran dry
//    after the last chunk, "flushed" when a stop emptied the buffer
//  * "duck" sets a gain ramp (Phase 4: instant volume dip on the first sign of user speech)
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];          // Float32Arrays at their source rate
    this.srcRate = 22050;
    this.turn = 0;
    this.cur = null; this.pos = 0;
    this.started = false;     // first sample of this.turn already rendered?
    this.lastReceived = false;
    this.stoppedTurn = -1;
    this.gain = 1; this.targetGain = 1;
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  onMessage(m) {
    if (m.type === "chunk") {
      if (m.turn <= this.stoppedTurn || m.turn < this.turn) return;      // stale turn: drop
      if (m.turn > this.turn) { this.flush(); this.turn = m.turn; this.started = false; this.lastReceived = false; this.targetGain = 1; }
      this.srcRate = m.sr;
      if (m.data.length) this.queue.push(m.data);
      if (m.last) this.lastReceived = true;
    } else if (m.type === "stop") {
      if (m.turn >= this.turn) {
        const had = this.queue.length > 0 || this.cur !== null;
        this.stoppedTurn = Math.max(this.stoppedTurn, m.turn);
        this.flush();
        this.started = false; this.lastReceived = false;
        this.port.postMessage({ event: "flushed", turn: m.turn, had, t: currentTime });
      }
    } else if (m.type === "duck") {
      this.targetGain = m.gain;
    }
  }

  flush() { this.queue = []; this.cur = null; this.pos = 0; }

  process(inputs, outputs) {
    const out = outputs[0][0];
    const ratio = this.srcRate / sampleRate;
    let wrote = false;
    for (let i = 0; i < out.length; i++) {
      if (!this.cur) {
        this.cur = this.queue.shift() || null;
        this.pos = 0;
        if (!this.cur) { out[i] = 0; continue; }
      }
      const k = Math.floor(this.pos), f = this.pos - k;
      const a = this.cur[k], b = k + 1 < this.cur.length ? this.cur[k + 1] : a;
      this.gain += (this.targetGain - this.gain) * 0.01;       // ~2 ms smoothing at 48 kHz
      out[i] = (a + (b - a) * f) * this.gain;
      wrote = true;
      this.pos += ratio;
      if (this.pos >= this.cur.length) this.cur = null;
    }
    if (wrote && !this.started) {
      this.started = true;
      this.port.postMessage({ event: "start", turn: this.turn, t: currentTime });
    }
    if (this.started && !wrote && !this.cur && this.queue.length === 0 && this.lastReceived) {
      this.started = false; this.lastReceived = false;
      this.port.postMessage({ event: "end", turn: this.turn, t: currentTime });
    }
    return true;
  }
}
registerProcessor("playback-processor", PlaybackProcessor);
