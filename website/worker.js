// Runs the speech models away from the page, so the page stays responsive.
import {
  env,
  pipeline,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0";

env.allowLocalModels = false;

const MODELS = {
  en: {
    id: "onnx-community/whisper-tiny.en",
    revision: "794207fec2761281fe63a23a94b7e9f53a4efbc1",
    options: {},
  },
  bn: {
    id: "shamim1122/whisper-small-bangla-onnx",
    revision: "b8430ee6d3da6fc074d77c5396969bc412a17f10",
    options: { language: "bengali", task: "transcribe" },
  },
};

const loaded = {};
let queue = Promise.resolve();

function load(language) {
  const { id, revision } = MODELS[language];
  const files = {};
  loaded[language] ??= pipeline("automatic-speech-recognition", id, {
    revision,
    dtype: "q8",
    device: "wasm",
    progress_callback: ({ status, file, loaded: done, total }) => {
      if (status !== "progress" || !total) return;
      files[file] = { done, total };
      const sum = (key) => Object.values(files).reduce((all, one) => all + one[key], 0);
      postMessage({ type: "progress", language, done: sum("done"), total: sum("total") });
    },
  }).catch((error) => {
    delete loaded[language]; // So that the next try starts again.
    throw error;
  });
  return loaded[language];
}

self.onmessage = ({ data }) => {
  // One job at a time, in order: the text must appear in the order it was said.
  queue = queue.then(() => run(data));
};

async function run({ type, id, language, samples }) {
  try {
    const transcribe = await load(language);
    postMessage({ type: "ready", language });
    if (type !== "transcribe") return;
    const { text } = await transcribe(samples, {
      ...MODELS[language].options,
      // Stops a model that repeats itself. Real speech stays far below this.
      max_new_tokens: Math.min(440, 24 + Math.ceil((samples.length / 16000) * 20)),
    });
    postMessage({ type: "text", id, text: text.trim() });
  } catch (error) {
    postMessage({ type: "error", id, language, message: String(error?.message ?? error) });
  }
}
