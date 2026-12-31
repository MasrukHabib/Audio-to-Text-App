// Runs on the audio thread: turns microphone sound of any rate into 16 kHz pieces.

const TARGET = 16000;
const PIECE = 1600; // 0.1 seconds
const ZEROS = 12; // More zero crossings give a sharper filter.

class Microphone extends AudioWorkletProcessor {
  #ratio = sampleRate / TARGET;
  #reach = ZEROS * Math.max(1, this.#ratio);
  #cutoff = Math.min(1, 1 / this.#ratio) * 0.95;
  #input = new Float32Array(0);
  #position = this.#reach; // Where the next output sample lies in the input.
  #piece = new Float32Array(PIECE);
  #filled = 0;

  process([input]) {
    if (!input.length) return true;
    const block = new Float32Array(input[0].length);
    for (const channel of input) {
      for (let i = 0; i < block.length; i++) block[i] += channel[i] / input.length;
    }
    const joined = new Float32Array(this.#input.length + block.length);
    joined.set(this.#input);
    joined.set(block, this.#input.length);

    for (; this.#position + this.#reach < joined.length; this.#position += this.#ratio) {
      this.#piece[this.#filled++] = this.#sample(joined, this.#position);
      if (this.#filled === PIECE) {
        this.port.postMessage(this.#piece.slice());
        this.#filled = 0;
      }
    }
    const used = Math.max(0, Math.floor(this.#position - this.#reach));
    this.#input = joined.slice(used);
    this.#position -= used;
    return true;
  }

  /** A low-pass filter around one position, so that high tones do not fold into speech. */
  #sample(input, position) {
    let sum = 0;
    let weights = 0;
    const last = Math.floor(position + this.#reach);
    for (let i = Math.ceil(position - this.#reach); i <= last; i++) {
      const distance = i - position;
      const x = Math.PI * distance * this.#cutoff;
      const sinc = x === 0 ? 1 : Math.sin(x) / x;
      const weight = sinc * (0.5 + 0.5 * Math.cos((Math.PI * distance) / this.#reach));
      sum += input[i] * weight;
      weights += weight;
    }
    return sum / weights;
  }
}

registerProcessor("microphone", Microphone);
