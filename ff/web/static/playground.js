// Playground (owner request 2026-12-03): free generation with any image model, prompt and images.
// Runs are saved on the server under playground/<run id>/ (inputs, outputs, run.json); nothing is reviewed.
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export function openPlayground({ onClose } = {}) {
  const root = document.createElement("div");
  root.className = "modal playground";
  root.innerHTML = `
    <div class="pg-wrap">
      <div class="pg-top"><h2>Playground</h2><span class="hint" data-root></span><span style="flex:1"></span>
        <button class="btn small" data-act="close">Close</button></div>
      <div class="pg-body">
        <form class="pg-form">
          <label>Model <select name="model" data-model></select></label>
          <label>Prompt <textarea name="prompt" rows="5" placeholder="Describe the image. With input images, say what to do with them, e.g. 'Edit image 1: make the jacket red', or 'the person from image 1 sitting on a bench in a park'."></textarea></label>
          <div class="pg-inputs-head"><span>Images <span class="muted">optional; references, or one pose skeleton</span></span>
            <label class="btn small">Add images<input type="file" accept="image/*" multiple hidden data-files></label></div>
          <div class="pg-inputs" data-inputs><div class="hint">No input images: text-to-image.</div></div>
          <div class="pg-row">
            <label>Size <select name="size" data-size>
              <option value="portrait">Portrait 896×1152</option><option value="square">Square 1024×1024</option>
              <option value="landscape">Landscape 1152×896</option><option value="match">Match the skeleton, else image 1 (~1 MP)</option>
              <option value="custom">Custom…</option></select></label>
            <label class="pg-custom hidden">W <input type="number" name="width" min="256" max="2048" step="32" value="1024"></label>
            <label class="pg-custom hidden">H <input type="number" name="height" min="256" max="2048" step="32" value="1024"></label>
          </div>
          <div class="pg-row">
            <label>Images <select name="count"><option>1</option><option>2</option><option>3</option><option>4</option></select></label>
            <label>Seed <input type="number" name="seed" min="0" placeholder="random"></label>
            <label>Steps <input type="number" name="steps" min="1" max="60" placeholder="model default"></label>
          </div>
          <div class="hint" data-model-hint></div>
          <div class="row end"><button class="btn primary" type="submit" data-go>Generate</button></div>
          <div class="error" data-err></div>
        </form>
        <div class="pg-history"><div class="pg-history-head"><h3>Runs</h3><span class="hint">newest first · tap a result to view it</span></div>
          <div data-runs class="pg-runs"><div class="hint">Loading…</div></div></div>
      </div>
    </div>`;
  document.body.appendChild(root);
  const $ = (s) => root.querySelector(s);
  const form = $(".pg-form"), err = $("[data-err]");
  let inputs = [];   // {file: File|Blob, name, role, url}
  let models = {}, timer = null, closed = false, lastKey = "";

  const HINT = {
    turbo: "Qwen-Image Turbo: references are edited/combined as 'image 1, image 2…'; a pose skeleton goes through the ControlNet.",
    base: "Qwen-Image base (40 steps): like Turbo, about 4× slower.",
    flux2: "FLUX.2 klein: references as 'image 1, image 2…'; with a pose skeleton the pose LoRA is used (the skeleton is image 1, so name your reference 'image 2'). No transparent output.",
  };
  const showHint = () => { $("[data-model-hint]").textContent = HINT[$("[data-model]").value] || ""; };
  $("[data-model]").onchange = () => { localStorage.setItem("ff.pgModel", $("[data-model]").value); showHint(); };
  $("[data-size]").onchange = () => root.querySelectorAll(".pg-custom").forEach((e) => e.classList.toggle("hidden", $("[data-size]").value !== "custom"));

  function drawInputs() {
    const box = $("[data-inputs]");
    if (!inputs.length) { box.innerHTML = `<div class="hint">No input images: text-to-image.</div>`; return; }
    box.innerHTML = inputs.map((x, i) => `<div class="pg-in">
        <img src="${x.url}" alt="">
        <div class="pg-in-meta"><b>image ${i + 1}</b>
          <select data-role="${i}"><option value="reference" ${x.role === "reference" ? "selected" : ""}>reference</option>
            <option value="pose" ${x.role === "pose" ? "selected" : ""}>pose skeleton</option></select>
          <button type="button" class="btn small" data-rm="${i}" aria-label="Remove">✕</button></div></div>`).join("");
    box.querySelectorAll("[data-role]").forEach((s) => s.onchange = () => {
      const i = +s.dataset.role;
      if (s.value === "pose") inputs.forEach((x, j) => { if (j !== i && x.role === "pose") x.role = "reference"; });   // one skeleton
      inputs[i].role = s.value; drawInputs();
    });
    box.querySelectorAll("[data-rm]").forEach((b) => b.onclick = () => { URL.revokeObjectURL(inputs[+b.dataset.rm].url); inputs.splice(+b.dataset.rm, 1); drawInputs(); });
  }
  const addInput = (blob, name, role = "reference") => {
    if (inputs.length >= 8) { err.textContent = "At most 8 input images."; return; }
    inputs.push({ file: blob, name, role, url: URL.createObjectURL(blob) }); drawInputs();
  };
  $("[data-files]").onchange = (e) => { for (const f of e.target.files) addInput(f, f.name); e.target.value = ""; };
  const addFromUrl = async (url, name, role) => { const b = await (await fetch(url)).blob(); addInput(b, name, role); };

  form.onsubmit = async (ev) => {
    ev.preventDefault(); err.textContent = "";
    const fd = new FormData(form);
    if (!String(fd.get("prompt") || "").trim()) { err.textContent = "Write a prompt."; return; }
    fd.delete("images");
    for (const x of inputs) fd.append("images", x.file, x.name || "image.png");
    fd.set("roles", JSON.stringify(inputs.map((x) => x.role)));
    const go = $("[data-go]"); go.disabled = true; go.textContent = "Starting…";
    try {
      const r = await fetch("/api/playground", { method: "POST", body: fd });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || j));
      await load();
    } catch (e) { err.textContent = e.message; }
    finally { go.disabled = false; go.textContent = "Generate"; }
  };

  function runCard(r) {
    const p = r.params || {}, busy = r.status === "queued" || r.status === "running";
    const outs = r.outputs.map((o) => `<button type="button" class="pg-out" data-view="${o.url}" title="seed ${o.seed}">
        <img src="${o.thumb}?w=360" alt="" loading="lazy"><span>seed ${o.seed}${o.gpu_seconds != null ? ` · ${Math.round(o.gpu_seconds)} s` : ""}</span></button>`).join("");
    const pending = busy ? Array.from({ length: Math.max(0, (p.count || 1) - r.outputs.length) }, () => `<div class="pg-out pending"><div class="spinner"></div></div>`).join("") : "";
    const ins = r.inputs.map((x, i) => `<img src="${x.thumb}?w=120" title="image ${i + 1}: ${esc(x.role)}" class="${x.role === "pose" ? "pose" : ""}" alt="">`).join("");
    return `<div class="pg-run ${esc(r.status)}">
      <div class="pg-run-head"><b>${esc(r.model_label || r.model)}</b><span class="badge ${busy ? "running" : r.status === "failed" ? "rejected" : "completed"}">${esc(r.status)}</span>
        <span class="muted">${esc((r.created_at || "").replace("T", " ").slice(0, 16))} · ${p.width}×${p.height}${p.steps ? ` · ${p.steps} steps` : ""}</span></div>
      <div class="pg-prompt">${esc(r.prompt)}</div>
      ${ins ? `<div class="pg-run-ins"><span class="muted">inputs</span>${ins}</div>` : ""}
      ${r.error ? `<div class="error">${esc(r.error)}</div>` : ""}
      <div class="pg-outs">${outs}${pending}</div>
      <div class="row"><button type="button" class="btn small" data-reuse="${r.id}">Use these settings</button>
        ${r.outputs.map((o, i) => `<button type="button" class="btn small" data-asinput="${o.url}" data-name="${r.id}_${o.file}">Use result ${r.outputs.length > 1 ? i + 1 + " " : ""}as input</button>`).join("")}
        <span class="muted pg-id">${esc(r.id)}</span></div></div>`;
  }

  let runs = [];
  async function load() {
    if (closed) return;
    clearTimeout(timer);
    try {
      const j = await (await fetch("/api/playground")).json();
      runs = j.runs;
      if (!Object.keys(models).length) {
        models = j.models;
        $("[data-model]").innerHTML = Object.entries(models).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
        const last = localStorage.getItem("ff.pgModel");
        $("[data-model]").value = last && models[last] ? last : j.default;
        showHint();
        $("[data-root]").textContent = `saved in ${j.root}`;
      }
      const key = JSON.stringify(runs);
      if (key !== lastKey) {
        lastKey = key;
        $("[data-runs]").innerHTML = runs.length ? runs.map(runCard).join("") : `<div class="hint">No runs yet.</div>`;
        bindRuns();
      }
      if (runs.some((r) => r.status === "queued" || r.status === "running")) timer = setTimeout(load, 2500);
    } catch (e) { $("[data-runs]").innerHTML = `<div class="error">${esc(e.message)}</div>`; timer = setTimeout(load, 8000); }
  }
  function bindRuns() {
    root.querySelectorAll("[data-view]").forEach((b) => b.onclick = () => (window.openLightbox ? window.openLightbox(b.dataset.view) : window.open(b.dataset.view)));
    root.querySelectorAll("[data-asinput]").forEach((b) => b.onclick = () => addFromUrl(b.dataset.asinput, b.dataset.name + ".png").then(() => form.scrollIntoView({ behavior: "smooth" })));
    root.querySelectorAll("[data-reuse]").forEach((b) => b.onclick = async () => {
      const r = runs.find((x) => x.id === b.dataset.reuse); if (!r) return;
      const p = r.params || {};
      form.model.value = r.model; showHint();
      form.prompt.value = r.prompt;
      form.size.value = p.size || "portrait"; $("[data-size]").onchange();
      if (p.size === "custom") { form.width.value = p.width; form.height.value = p.height; }
      form.count.value = String(p.count || 1);
      form.seed.value = p.seed ?? ""; form.steps.value = p.steps ?? "";
      inputs.forEach((x) => URL.revokeObjectURL(x.url)); inputs = [];
      for (const x of r.inputs) await addFromUrl(x.url, x.name || x.file, x.role);
      drawInputs(); form.scrollIntoView({ behavior: "smooth" });
    });
  }
  const close = () => { closed = true; clearTimeout(timer); inputs.forEach((x) => URL.revokeObjectURL(x.url)); root.remove(); onClose?.(); };
  $('[data-act="close"]').onclick = close;
  root.addEventListener("keydown", (e) => { if (e.key === "Escape" && !document.querySelector(".lightbox")) close(); });
  load();
}
