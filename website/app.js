const $ = (id) => document.getElementById(id);
const demo = document.querySelector(".demo");
const RATE = 16000;

const worker = new Worker(new URL("speech/worker.js", import.meta.url), { type: "module" });

let recording = null; // Set while sound is coming in or text is still being written.
let lastId = 0;
let ready = false;

const language = () => document.querySelector("[name=language]:checked").value;
const text = () => $("final").textContent.trim();

function status(message, { error = false } = {}) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

function refresh() {
  const busy = recording !== null;
  demo.classList.toggle("recording", Boolean(recording?.stop));
  $("record-label").textContent = recording?.stop ? "Stop" : "Start speaking";
  $("record").disabled = busy && !recording.stop;
  $("language").disabled = $("sample").disabled = $("file").disabled = busy;
  $("level").hidden = !(recording?.stop && recording.spoken);
  $("empty").hidden = Boolean(text() || $("partial").textContent);
  for (const id of ["copy", "save", "clear"]) $(id).disabled = busy || !text();
}

/** Begin a new transcription. `stop` ends the sound, and is null when it cannot be stopped. */
function begin({ stop = null, live = false, spoken = false }) {
  ready = false;
  recording = { id: ++lastId, stop, live, spoken };
  $("text").lang = language();
  worker.postMessage({ type: "start", id: lastId, language: language() });
  status("Getting the speech model ready…");
  refresh();
}

function end() {
  worker.postMessage({ type: "end" });
  if (!recording) return;
  recording.stop = null;
  recording.live = false;
  if (ready) status("Writing the last words…");
  refresh();
}

function over(message = "", options) {
  recording?.stop?.();
  recording = null;
  $("partial").textContent = "";
  $("progress").hidden = true;
  status(message, options);
  refresh();
}

worker.onmessage = ({ data }) => {
  if (data.id !== recording?.id) return;
  if (data.type === "progress") {
    const megabytes = (bytes) => Math.round(bytes / 1e6);
    $("progress").hidden = false;
    $("progress").value = Math.min(1, data.done / data.total);
    const amount = `${megabytes(data.done)} of ${megabytes(data.total)} MB`;
    const hint = recording.spoken ? "You can already speak." : "Only needed once.";
    status(`Downloading the speech model: ${amount}. ${hint}`);
  }
  if (data.type === "ready") {
    ready = true;
    $("progress").hidden = true;
    if (!recording.live) status("Writing…");
    else if (language() === "en") status("Listening. Text appears when you pause.");
    else status("Listening.");
  }
  if (data.type === "partial") $("partial").textContent = data.text;
  if (data.type === "final") {
    $("partial").textContent = "";
    if (data.text) $("final").textContent = `${text()} ${data.text}`.trim();
  }
  if (data.type === "partial" || data.type === "final") {
    $("text").parentElement.scrollTop = 1e6;
    refresh();
  }
  if (data.type === "done") over(text() ? "" : "No speech was found. Try again, closer to the microphone.");
  if (data.type === "error") {
    over(`The speech model did not work: ${data.message}`, { error: true });
  }
};
worker.onerror = () =>
  over("The speech model could not start. Please use a current version of your browser.", { error: true });

// Microphone

$("record").onclick = async () => {
  if (recording) return recording.stop?.();
  $("record").disabled = true;
  let stream;
  let context;
  try {
    if (!navigator.mediaDevices) throw new DOMException("", "NotSupportedError");
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    context = new AudioContext();
    await context.audioWorklet.addModule(new URL("speech/microphone.js", import.meta.url));
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    context?.close();
    const messages = {
      NotAllowedError: "The microphone is blocked. Allow it in the address bar, or play a sample.",
      NotFoundError: "No microphone was found. You can play a sample or open a file.",
      NotSupportedError: "This page needs https:// to use the microphone.",
    };
    return over(messages[error.name] ?? `The microphone did not start: ${error.message}`, { error: true });
  }
  const microphone = new AudioWorkletNode(context, "microphone");
  context.createMediaStreamSource(stream).connect(microphone);

  let running = true;
  const stop = () => {
    if (!running) return;
    running = false;
    stream.getTracks().forEach((track) => track.stop());
    context.close();
    end();
  };
  stream.getTracks()[0].onended = stop; // For example, the headset was unplugged.
  begin({ stop, live: true, spoken: true });
  microphone.port.onmessage = ({ data }) => {
    if (!running) return;
    const loudness = Math.sqrt(data.reduce((sum, value) => sum + value * value, 0) / data.length);
    $("level").value = Math.min(1, loudness * 6);
    worker.postMessage({ type: "audio", samples: data }, [data.buffer]);
  };
};

// Files and samples

async function decode(data) {
  const audio = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(data);
  const mono = new Float32Array(audio.length);
  for (let channel = 0; channel < audio.numberOfChannels; channel++) {
    audio.getChannelData(channel).forEach((value, i) => (mono[i] += value / audio.numberOfChannels));
  }
  return mono;
}

function send(samples) {
  for (let at = 0; at < samples.length; at += RATE) {
    worker.postMessage({ type: "audio", samples: samples.slice(at, at + RATE) });
  }
}

$("file").onclick = () => $("file-input").click();
$("file-input").onchange = async ({ target }) => {
  const [file] = target.files;
  target.value = ""; // So that the same file can be chosen again.
  if (!file || recording) return;
  status("Opening the file…");
  let samples;
  try {
    samples = await decode(await file.arrayBuffer());
  } catch {
    return over("This file could not be read as audio.", { error: true });
  }
  begin({});
  send(samples);
  end();
};

$("sample").onclick = async () => {
  $("sample").disabled = true;
  const url = new URL(`samples/${language()}.mp3`, import.meta.url);
  let samples;
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error();
    samples = await decode(await response.arrayBuffer());
  } catch {
    return over("The sample could not be loaded.", { error: true });
  }
  // Send it at the speed it plays, so that it looks just like speaking.
  const player = new Audio(url);
  let sent = 0;
  let running = true;
  const stop = () => {
    if (!running) return;
    running = false;
    clearInterval(timer);
    player.pause();
    end();
  };
  begin({ stop, live: true });
  const started = performance.now();
  const timer = setInterval(() => {
    const until = Math.min(samples.length, ((performance.now() - started) / 1000) * RATE);
    if (until > sent) worker.postMessage({ type: "audio", samples: samples.slice(sent, until) });
    sent = Math.floor(until);
    if (sent >= samples.length) stop();
  }, 100);
  player.play().catch(() => {}); // Without sound the text still works.
};

// Text

async function copy(button, content) {
  const label = button.textContent;
  try {
    await navigator.clipboard.writeText(content);
    button.textContent = "Copied";
  } catch {
    button.textContent = "Not allowed";
  }
  setTimeout(() => (button.textContent = label), 1500);
}

$("copy").onclick = () => copy($("copy"), text());
$("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([`${text()}\n`], { type: "text/plain" }));
  link.download = "transcript.txt";
  link.click();
  URL.revokeObjectURL(link.href);
};
$("clear").onclick = () => {
  $("final").textContent = "";
  over();
};

// Install

const CLONE = "git clone https://github.com/MasrukHabib/Audio-to-Text-App.git\ncd Audio-to-Text-App\n";
const COMMANDS = {
  "tab-windows": `${CLONE}py -3.12 -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
python download_models.py
streamlit run app.py`,
  "tab-unix": `${CLONE}python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python download_models.py
streamlit run app.py`,
  "tab-docker": `${CLONE}docker compose up`,
};
const tabs = [...document.querySelectorAll("[role=tab]")];

function choose(tab) {
  for (const one of tabs) {
    one.ariaSelected = String(one === tab);
    one.tabIndex = one === tab ? 0 : -1;
  }
  $("commands").textContent = COMMANDS[tab.id];
  $("commands").setAttribute("aria-labelledby", tab.id);
}
tabs.forEach((tab, i) => {
  tab.onclick = () => choose(tab);
  tab.onkeydown = ({ key }) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    choose(next);
    next.focus();
  };
});
choose(navigator.platform.startsWith("Win") ? tabs[0] : tabs[1]);
$("copy-commands").onclick = () => copy($("copy-commands"), $("commands").textContent);

refresh();
