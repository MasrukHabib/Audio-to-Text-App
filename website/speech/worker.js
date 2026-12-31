// Turns a stream of audio into text, away from the page so that the page stays smooth.
//
// In:  { type: "start", id, language }, { type: "audio", samples }, { type: "end" }
// Out: progress, ready, partial, final, done and error, each with the id of the recording.

import { loadDetector, LOADERS } from "./models.js";
import { PhraseSegmenter } from "./phrases.js";

const loaded = {};
let queue = Promise.resolve();
let current;

function load(name, loader) {
  loaded[name] ??= loader().catch((error) => {
    delete loaded[name]; // So that the next try starts again.
    throw error;
  });
  return loaded[name];
}

self.onmessage = ({ data }) => {
  if (data.type === "start") {
    const recording = { id: data.id, audio: [], ended: false, wake: null };
    current = recording;
    // One after the other, so that the text stays in the order it was said.
    queue = queue.then(() => run(recording, data.language));
    return;
  }
  if (data.type === "audio") current.audio.push(data.samples);
  if (data.type === "end") current.ended = true;
  current.wake?.();
};

async function run(recording, language) {
  const send = (type, values) => postMessage({ type, id: recording.id, ...values });
  try {
    const [model, newDetector] = await Promise.all([
      load(language, () => LOADERS[language]((done, total) => send("progress", { done, total }))),
      load("detector", loadDetector),
    ]);
    send("ready");
    const segmenter = new PhraseSegmenter(newDetector());
    let shown = "";
    let lookAgain = 0;
    const show = (text) => {
      if (text !== shown) send("partial", { text });
      shown = text;
    };
    const finish = async (phrases) => {
      for (const phrase of phrases) {
        const text = await model.transcribe(phrase);
        shown = "";
        send("final", { text });
      }
    };

    while (recording.audio.length || !recording.ended) {
      if (!recording.audio.length) {
        await new Promise((resolve) => (recording.wake = resolve));
        continue;
      }
      await finish(await segmenter.feed(recording.audio.shift()));
      if (recording.audio.length > 10) continue; // Behind: catch up before showing drafts.
      const speech = segmenter.current;
      if (!speech) show("");
      else if (!model.live) show("…");
      else if (performance.now() >= lookAgain) {
        const started = performance.now();
        show(await model.transcribe(speech));
        // Spend at most half of the time on drafts, also on slow computers.
        const now = performance.now();
        lookAgain = now + Math.max(500, now - started);
      }
    }
    await finish(segmenter.flush());
    send("done");
  } catch (error) {
    console.error(error);
    send("error", { message: String(error?.message ?? error) });
  }
}
