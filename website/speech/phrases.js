// Cuts speech into phrases at the pauses. The same rules as speech_to_text/phrases.py.

const WINDOW = 512;
const SECONDS = WINDOW / 16000;
const PAUSE = 0.6;
const PADDING = Math.round(0.3 / SECONDS);
const MIN_SPEECH = 0.2;
const SOFT_LIMIT = 10; // From here on, a short pause is enough.
const HARD_LIMIT = 18;

export class PhraseSegmenter {
  #isSpeech;
  #rest = new Float32Array(0);
  #before = [];
  #windows = [];
  #speech = 0;
  #silence = 0;

  constructor(isSpeech) {
    this.#isSpeech = isSpeech;
  }

  /** The phrase that is still being spoken, or null. */
  get current() {
    return this.#windows.length ? join(this.#windows) : null;
  }

  /** Add samples of any length. Returns the phrases that are complete now. */
  async feed(samples) {
    const all = join([this.#rest, samples]);
    const phrases = [];
    let at = 0;
    for (; at + WINDOW <= all.length; at += WINDOW) {
      const phrase = await this.#step(all.slice(at, at + WINDOW));
      if (phrase) phrases.push(phrase);
    }
    this.#rest = all.slice(at);
    return phrases;
  }

  flush() {
    const phrase = this.#windows.length ? this.#cut() : null;
    return phrase ? [phrase] : [];
  }

  async #step(window) {
    const probability = await this.#isSpeech(window);
    if (!this.#windows.length) {
      if (probability < 0.5) {
        this.#before.push(window);
        if (this.#before.length > PADDING) this.#before.shift();
        return null;
      }
      this.#windows = [...this.#before, window];
      this.#before = [];
      this.#speech = 1;
      this.#silence = 0;
      return null;
    }
    this.#windows.push(window);
    if (probability >= 0.35) {
      this.#speech++;
      this.#silence = 0;
    } else {
      this.#silence++;
    }
    const length = this.#windows.length * SECONDS;
    const pause = length < SOFT_LIMIT ? PAUSE : PAUSE / 3;
    return this.#silence * SECONDS >= pause || length >= HARD_LIMIT ? this.#cut() : null;
  }

  #cut() {
    const windows = this.#windows;
    this.#windows = [];
    return this.#speech * SECONDS < MIN_SPEECH ? null : join(windows); // Skip clicks and coughs.
  }
}

function join(parts) {
  const all = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) {
    all.set(part, at);
    at += part.length;
  }
  return all;
}
