const fileInput = document.querySelector("#file");
const fileLabel = document.querySelector("#file-label");
const drop = document.querySelector("#drop");
const analyzeButton = document.querySelector("#analyze");
const grokBox = document.querySelector("#use-grok");
const grokHint = document.querySelector("#grok-hint");
const statusLine = document.querySelector("#status");
const errorLine = document.querySelector("#error");
const results = document.querySelector("#results");
const film = document.querySelector("#film");
const overlay = document.querySelector("#overlay");
const notes = document.querySelector("#notes");
const meters = document.querySelector("#meters");
const banner = document.querySelector("#banner");
const summary = document.querySelector("#summary");
const cues = document.querySelector("#cues");
const resultsMeta = document.querySelector("#results-meta");

const choice = { hand: "right", view: "side" };
let videoUrl = null;
let busy = false;

document.querySelectorAll(".segment button").forEach((button) => {
  button.addEventListener("click", () => {
    const group = button.dataset.group;
    choice[group] = button.dataset.value;
    document.querySelectorAll(`[data-group="${group}"]`).forEach((peer) => {
      peer.setAttribute("aria-pressed", peer === button ? "true" : "false");
    });
  });
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  fileLabel.textContent = file ? file.name : "Drop a swing here, or click to choose a file.";
  analyzeButton.disabled = !file;
});

["dragover", "dragenter"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("hot");
  });
});
["dragleave", "drop"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("hot");
  });
});
drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  fileInput.dispatchEvent(new Event("change"));
});

analyzeButton.addEventListener("click", () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  body.append("handedness", choice.hand);
  body.append("view", choice.view);
  body.append("use_grok", grokBox.checked ? "true" : "false");
  submit("/api/analyze", body, "Reading the swing. A phone video can take a minute.");
});

document.querySelector("#demo-steady").addEventListener("click", () => runDemo("steady"));
document.querySelector("#demo-lunging").addEventListener("click", () => runDemo("lunging"));

function runDemo(pattern) {
  const body = new FormData();
  body.append("pattern", pattern);
  body.append("handedness", choice.hand);
  body.append("use_grok", grokBox.checked ? "true" : "false");
  const label = pattern === "lunging" ? "a swing that needs work" : "a solid swing";
  submit("/api/demo", body, `Drawing ${label} and measuring it.`);
}

async function submit(url, body, message) {
  if (busy) return;
  busy = true;
  setBusy(true);
  statusLine.textContent = message;
  errorLine.hidden = true;
  try {
    const response = await fetch(url, { method: "POST", body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(detailOf(data));
    }
    render(data);
    statusLine.textContent = "";
  } catch (error) {
    errorLine.hidden = false;
    errorLine.textContent = error.message || "Something went wrong reading that swing.";
    statusLine.textContent = "";
  } finally {
    busy = false;
    setBusy(false);
  }
}

function setBusy(on) {
  document.querySelectorAll("button").forEach((button) => {
    if (button.id === "analyze") {
      button.disabled = on || !(fileInput.files && fileInput.files[0]);
    } else {
      button.disabled = on;
    }
  });
}

function detailOf(data) {
  if (!data || data.detail == null) return "Something went wrong reading that swing.";
  if (typeof data.detail === "string") return data.detail;
  if (Array.isArray(data.detail)) {
    return data.detail.map((item) => item.msg || String(item)).join(" ");
  }
  return "Something went wrong reading that swing.";
}

function render(data) {
  const metrics = data.metrics;
  const report = data.report;
  const side = metrics.handedness === "right" ? "Right-handed" : "Left-handed";
  const camera = metrics.view === "side" ? "side view" : "front view";
  const source = data.pose_source === "synthetic" ? "synthetic demo" : "your video";
  resultsMeta.textContent = `${side} · ${camera} · ${source}`;

  const phases = metrics.phases;
  film.replaceChildren();
  ["load", "stride", "contact", "finish"].forEach((name) => {
    const figure = document.createElement("figure");
    const image = document.createElement("img");
    image.src = `data:image/jpeg;base64,${data.key_frames[name]}`;
    image.alt = `${name} frame with the skeleton drawn`;
    const caption = document.createElement("figcaption");
    const title = document.createElement("strong");
    title.textContent = name.charAt(0).toUpperCase() + name.slice(1);
    const time = document.createElement("span");
    time.textContent = `${phases[name].time_s.toFixed(2)}s`;
    caption.append(title, time);
    figure.append(image, caption);
    film.append(figure);
  });

  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = URL.createObjectURL(b64ToBlob(data.overlay_video_base64, "video/mp4"));
  overlay.src = videoUrl;

  notes.replaceChildren();
  (metrics.notes || []).forEach((note) => {
    const item = document.createElement("li");
    item.textContent = note;
    notes.append(item);
  });

  meters.replaceChildren();
  metrics.assessments.forEach((item) => meters.append(meter(item)));

  if (report.error) {
    banner.textContent = report.error;
  } else if (report.notice) {
    banner.textContent = report.notice;
  } else if (report.source === "grok") {
    banner.textContent = `Written by Grok${report.model ? ` (${report.model})` : ""}.`;
  } else {
    banner.textContent = "";
  }

  summary.textContent = report.summary || "";
  cues.replaceChildren();
  (report.cues || []).forEach((cue) => {
    const card = document.createElement("article");
    card.className = "cue";
    const number = document.createElement("div");
    number.className = "num";
    number.textContent = String(cue.priority);
    const body = document.createElement("div");
    const heading = document.createElement("h3");
    heading.textContent = cue.title;
    body.append(
      heading,
      line("What we saw", cue.what_we_saw),
      line("Cue", cue.cue),
      line("Drill", cue.drill),
    );
    card.append(number, body);
    cues.append(card);
  });

  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function line(label, text) {
  const paragraph = document.createElement("p");
  const name = document.createElement("span");
  name.textContent = `${label}. `;
  paragraph.append(name, document.createTextNode(text));
  return paragraph;
}

function meter(item) {
  const wrap = document.createElement("div");
  wrap.className = "meter";
  const top = document.createElement("div");
  top.className = "meter-top";
  const name = document.createElement("b");
  name.textContent = `${item.label} · ${item.display_value}`;
  const tag = document.createElement("span");
  tag.className = "tag";
  tag.dataset.status = item.status;
  tag.textContent = item.status_label;
  top.append(name, tag);
  const text = document.createElement("p");
  text.textContent = item.summary;
  const track = document.createElement("div");
  track.className = "track";
  if (item.value != null) {
    const span = item.display_max - item.display_min || 1;
    const band = document.createElement("div");
    band.className = "band";
    const low = item.low == null ? item.display_min : item.low;
    const high = item.high == null ? item.display_max : item.high;
    band.style.left = `${clamp((low - item.display_min) / span) * 100}%`;
    band.style.width = `${clamp((high - low) / span) * 100}%`;
    const mark = document.createElement("div");
    mark.className = "mark";
    mark.style.left = `${clamp((item.value - item.display_min) / span) * 100}%`;
    track.append(band, mark);
  }
  wrap.append(top, text, track);
  return wrap;
}

function clamp(value) {
  return Math.min(1, Math.max(0, value));
}

function b64ToBlob(b64, type) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new Blob([bytes], { type });
}

fetch("/api/health")
  .then((response) => response.json())
  .then((data) => {
    if (data.grok_configured) {
      grokBox.checked = true;
      grokHint.textContent = `A key is set (${data.model}). Four stills and the numbers will be sent to xAI. The video stays here.`;
    } else {
      grokBox.checked = false;
      grokHint.textContent = "No XAI_API_KEY yet. You'll get local notes from the measurements. The video still stays here.";
    }
  })
  .catch(() => {
    grokHint.textContent = "Could not check for an API key. Local notes will still work.";
  });
