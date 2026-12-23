const $ = (id) => document.getElementById(id);
const input = $("file"), drop = $("drop"), run = $("run");
const allowed = ["image/jpeg", "image/png", "image/webp"];
const limit = Number(document.body.dataset.maxMb);
const percent = (x) => (x > 0.999 && x < 1 ? ">99.9%" : x < 0.001 && x > 0 ? "<0.1%" : (x * 100).toFixed(1) + "%");
let file = null, previewUrl = null, resultId = null;

function show(state) {
  for (const name of ["empty", "loading", "error", "result"]) $("state-" + name).hidden = name !== state;
}

function fail(message) {
  $("error-text").textContent = message;
  show("error");
}

function reset() {
  file = null; resultId = null; input.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  $("preview").hidden = true; drop.hidden = false; run.disabled = true;
  show("empty");
}

function choose(chosen) {
  if (!chosen) return;
  if (!allowed.includes(chosen.type)) return fail("Choose a JPEG, PNG or WebP image.");
  if (chosen.size > limit * 1024 * 1024) return fail(`The file is too large. The limit is ${limit} MB.`);
  file = chosen;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  $("preview-image").src = previewUrl;
  $("preview-name").textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
  $("preview").hidden = false; drop.hidden = true;
  run.disabled = document.body.dataset.ready !== "true";
  show("empty");
}

input.addEventListener("change", () => choose(input.files[0]));
for (const type of ["dragover", "dragenter"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const type of ["dragleave", "drop"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove("over"); });
drop.addEventListener("drop", (e) => choose(e.dataTransfer.files[0]));
$("remove").addEventListener("click", reset);
$("again").addEventListener("click", () => { reset(); input.focus(); scrollTo({ top: 0 }); });

async function readError(response) {
  try { return (await response.json()).error; } catch { return "The server returned an unexpected response."; }
}

run.addEventListener("click", async () => {
  if (!file) return;
  run.disabled = true;
  show("loading");
  const form = new FormData();
  form.append("file", file);
  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    if (!response.ok) fail(await readError(response));
    else render(await response.json());
  } catch {
    fail("Could not reach the server. Check that it is running, then try again.");
  }
  run.disabled = !file;
});

function render(r) {
  resultId = r.id;
  const name = { NORMAL: "Normal", PNEUMONIA: "Pneumonia" }[r.label];
  $("label").textContent = r.uncertain ? "Uncertain" : name;
  $("sub").textContent = r.uncertain ? "The model gives no clear answer" : "Predicted class";
  // An uncertain result has no predicted class to be confident in; both probabilities are shown below.
  $("confidence").textContent = percent(r.confidence);
  $("confidence").parentElement.hidden = r.uncertain;
  $("uncertain").hidden = !r.uncertain;
  const [low, high] = r.uncertain_band;
  $("uncertain-text").textContent =
    `The pneumonia probability falls between ${percent(low)} and ${percent(high)}. In that range the model was not reliable enough on validation images, so do not read this as a result either way.`;
  for (const [key, value] of Object.entries(r.probabilities)) {
    $("fill-" + key).style.width = value * 100 + "%";
    $("value-" + key).textContent = percent(value);
  }
  $("threshold-mark").style.left = r.threshold * 100 + "%";
  $("threshold-text").textContent = `Dashed line: decision threshold, ${percent(r.threshold)}. It was set on validation images.`;
  $("original").src = r.original;
  $("overlay").src = r.overlay;
  $("explanation").textContent = r.explanation.summary;
  $("warnings").replaceChildren(...r.warnings.map((text) => {
    const box = document.createElement("div");
    box.className = "notice warn";
    const p = document.createElement("p");
    p.textContent = text;
    box.append(p);
    return box;
  }));
  $("meta").textContent = `${r.model}, ${(r.seconds * 1000).toFixed(0)} ms`;
  show("result");
  $("label").focus();
}

$("download").addEventListener("click", async () => {
  const button = $("download");
  button.disabled = true;
  $("report-error").textContent = "";
  try {
    const reference = $("reference").value;
    let response = await fetch("/api/report/" + resultId, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference }),
    });
    if (response.status === 404 && file) {
      // This server process does not hold the result, so send the image again.
      const form = new FormData();
      form.append("file", file);
      form.append("reference", reference);
      response = await fetch("/api/report", { method: "POST", body: form });
    }
    if (!response.ok) $("report-error").textContent = await readError(response);
    else {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(await response.blob());
      link.download = "pneumoscan-summary.pdf";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }
  } catch { $("report-error").textContent = "Could not reach the server."; }
  button.disabled = false;
});
