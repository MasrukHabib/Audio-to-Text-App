// Log-mel features, computed the way Kaldi does it. The Bengali model was trained on
// exactly these numbers, so every detail here matters.

const RATE = 16000;
const SHIFT = 160; // 10 ms
const SIZE = 400; // 25 ms
const FFT = 512;
export const BINS = 80;

const window_ = Float32Array.from({ length: SIZE }, (_, i) =>
  Math.pow(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (SIZE - 1)), 0.85),
);

const mel = (hertz) => 1127 * Math.log(1 + hertz / 700);

const filters = (() => {
  const low = mel(20);
  const step = (mel(RATE / 2 - 400) - low) / (BINS + 1);
  return Array.from({ length: BINS }, (_, bin) => {
    const left = low + bin * step;
    const weights = [];
    for (let i = 0; i < FFT / 2; i++) {
      const position = (mel((i * RATE) / FFT) - left) / step;
      if (position > 0 && position < 2) weights.push([i, position <= 1 ? position : 2 - position]);
    }
    return weights;
  });
})();

const cos = Float64Array.from({ length: FFT / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / FFT));
const sin = Float64Array.from({ length: FFT / 2 }, (_, i) => Math.sin((2 * Math.PI * i) / FFT));

function fft(re, im) {
  for (let i = 1, j = 0; i < FFT; i++) {
    let bit = FFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= FFT; size *= 2) {
    const half = size / 2;
    const step = FFT / size;
    for (let start = 0; start < FFT; start += size) {
      for (let k = 0; k < half; k++) {
        const a = start + k;
        const b = a + half;
        const wr = cos[k * step];
        const wi = -sin[k * step];
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

/** 16 kHz samples in [-1, 1] to { data, frames }, with BINS values for each frame. */
export function features(samples) {
  const count = samples.length;
  const frames = Math.floor((count + SHIFT / 2) / SHIFT);
  const data = new Float32Array(frames * BINS);
  const re = new Float64Array(FFT);
  const im = new Float64Array(FFT);
  for (let frame = 0; frame < frames; frame++) {
    const start = frame * SHIFT + SHIFT / 2 - SIZE / 2;
    re.fill(0);
    im.fill(0);
    let mean = 0;
    for (let i = 0; i < SIZE; i++) {
      let at = start + i;
      while (at < 0 || at >= count) at = at < 0 ? -at - 1 : 2 * count - 1 - at; // Mirror the edges.
      re[i] = samples[at];
      mean += samples[at] / SIZE;
    }
    for (let i = SIZE - 1; i >= 0; i--) {
      re[i] = (re[i] - mean - 0.97 * (re[Math.max(i - 1, 0)] - mean)) * window_[i];
    }
    fft(re, im);
    for (let bin = 0; bin < BINS; bin++) {
      let energy = 0;
      for (const [i, weight] of filters[bin]) energy += weight * (re[i] * re[i] + im[i] * im[i]);
      data[frame * BINS + bin] = Math.log(Math.max(energy, 1.1920929e-7));
    }
  }
  return { data, frames };
}
