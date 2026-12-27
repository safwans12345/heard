// Hands microphone sound to the page in ~50 ms pieces.
class Mic extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(Math.round(sampleRate / 20)); this.n = 0; }
  process([input]) {
    for (const s of input[0] || []) {
      this.buf[this.n++] = s;
      if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice()); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("mic", Mic);
