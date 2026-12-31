// Downloads the models and runs them. Everything happens in the browser.

import { BINS, features } from "./features.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0";
const HUB = "https://huggingface.co";
const ZIPFORMER = `${HUB}/SayedShaun/bangla-zipformer-onnx/resolve/0cb53514d7f1e378457802f10ea805e80a75bfec`;
const SILERO = `${HUB}/onnx-community/silero-vad/resolve/e71cae966052b992a7eca6b17738916ce0eca4ec/onnx/model.onnx`;
const CACHE = "speech-models-v1";

let ort;

async function runtime() {
  if (!ort) {
    ort = await import(`${ORT}ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = ORT;
    ort.env.wasm.numThreads = 1; // More threads need special server headers.
  }
  return ort;
}

/** Download a file once. The browser keeps it for the next visit. */
async function download(url, onBytes) {
  // Private windows can refuse storage. The demo must still work there.
  const cache = await self.caches?.open(CACHE).catch(() => null);
  const saved = await cache?.match(url);
  if (saved) return new Uint8Array(await saved.arrayBuffer());

  const response = await fetch(url);
  if (!response.ok) throw new Error(`The model could not be downloaded (${response.status}).`);
  const chunks = [];
  let size = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    onBytes?.(size);
  }
  const data = new Uint8Array(size);
  let at = 0;
  for (const chunk of chunks) {
    data.set(chunk, at);
    at += chunk.length;
  }
  await cache?.put(url, new Response(data)).catch(() => {}); // The disk may be full.
  return data;
}

async function session(url, onBytes) {
  const { InferenceSession } = await runtime();
  return InferenceSession.create(await download(url, onBytes), { executionProviders: ["wasm"] });
}

/** Tells how likely it is that a window of 512 samples holds speech. */
export async function loadDetector() {
  const model = await session(SILERO);
  return () => {
    let state = new ort.Tensor("float32", new Float32Array(2 * 128), [2, 1, 128]);
    let context = new Float32Array(64);
    const sr = new ort.Tensor("int64", BigInt64Array.of(16000n), []);
    return async (window) => {
      const input = new Float32Array(576);
      input.set(context);
      input.set(window, 64);
      context = window.slice(-64);
      const result = await model.run({ input: new ort.Tensor("float32", input, [1, 576]), state, sr });
      state = result.stateN;
      return result.output.data[0];
    };
  };
}

export const LOADERS = { en: loadEnglish, bn: loadBengali };

async function loadEnglish(onProgress) {
  const { env, pipeline } = await import(TRANSFORMERS);
  env.allowLocalModels = false;
  const files = {};
  const whisper = await pipeline("automatic-speech-recognition", "onnx-community/whisper-tiny.en", {
    revision: "794207fec2761281fe63a23a94b7e9f53a4efbc1",
    dtype: "q8",
    device: "wasm",
    progress_callback: ({ status, file, loaded }) => {
      if (status !== "progress") return;
      files[file] = loaded;
      onProgress(Object.values(files).reduce((sum, size) => sum + size, 0), 44e6);
    },
  });
  return {
    live: false, // Too slow to run again and again while someone speaks.
    async transcribe(samples) {
      // The limit stops a model that repeats itself. Real speech stays far below it.
      const limit = Math.min(440, 24 + Math.ceil((samples.length / 16000) * 12));
      const { text } = await whisper(samples, { max_new_tokens: limit });
      return text.replace(/\[[A-Z_ ]+\]|\([a-z ]+\)/g, "").trim(); // Such as [BLANK_AUDIO].
    },
  };
}

async function loadBengali(onProgress) {
  const encoder = await session(`${ZIPFORMER}/int8/encoder.onnx`, (size) => onProgress(size, 73e6));
  const [decoder, joiner, list] = await Promise.all([
    session(`${ZIPFORMER}/int8/decoder.onnx`),
    session(`${ZIPFORMER}/int8/joiner.onnx`),
    download(`${ZIPFORMER}/tokens.txt`),
  ]);
  const tokens = new TextDecoder()
    .decode(list)
    .trim()
    .split("\n")
    .map((line) => line.slice(0, line.lastIndexOf(" ")));

  const decode = async (previous, last) => {
    const y = new ort.Tensor("int64", BigInt64Array.of(BigInt(previous), BigInt(last)), [1, 2]);
    return (await decoder.run({ y })).decoder_out;
  };

  return {
    live: true,
    async transcribe(samples) {
      const { data, frames } = features(samples);
      if (frames < 10) return "";
      const { encoder_out: encoded } = await encoder.run({
        x: new ort.Tensor("float32", data, [1, frames, BINS]),
        x_lens: new ort.Tensor("int64", BigInt64Array.of(BigInt(frames)), [1]),
      });
      const [, steps, width] = encoded.dims;
      const said = [-1, 0]; // The start: nothing, then a blank.
      let context = await decode(...said);
      for (let step = 0; step < steps; step++) {
        const frame = encoded.data.slice(step * width, (step + 1) * width);
        const { logit } = await joiner.run({
          encoder_out: new ort.Tensor("float32", frame, [1, width]),
          decoder_out: context,
        });
        const best = logit.data.indexOf(Math.max(...logit.data));
        if (best === 0 || best === 2) continue; // Blank or unknown.
        said.push(best);
        context = await decode(...said.slice(-2));
      }
      return said
        .slice(2)
        .map((token) => tokens[token])
        .join("")
        .replaceAll("▁", " ")
        .trim();
    },
  };
}
