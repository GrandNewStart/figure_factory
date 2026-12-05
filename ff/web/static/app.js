// figure_factory review console. No build step; talks to ff/web/server.py.
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path, opts = {}) => {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body));
  return body;
};
const post = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

// phones: touch wording, one screen at a time (list or request), lighter images
const COARSE = matchMedia("(pointer: coarse)").matches, TAP = COARSE ? "Tap" : "Click";
const narrow = () => matchMedia("(max-width: 760px)").matches;
const state = { current: null, view: null, viewKey: null, selectedSeq: null, timer: null, matteBg: "checker", drafts: {}, filter: "" };
const CAT_LABEL = { identity: "Identity", pose: "Pose", generate: "Generate", refine: "Refine", matte: "Matte" };
const STEP_LABEL = { plan: "Plan", identity: "Identity", pose: "Pose", scene: "Scene", generate: "Generate", refine: "Refine", matte: "Matte", input: "Input",
  view_left: "Left view", view_back: "Back view", view_right: "Right view" };
const VIEW_STEPS = ["view_left", "view_back", "view_right"];
const staged = () => (state.view?.pipeline || []).includes("view_left");   // identity request: views one at a time
// the accepted turnaround of the current branch: front (the identity image) + every accepted view
function turnaroundSoFar(upToSeq) {
  const logs = state.view.logs, byStep = {};
  let seq = upToSeq;
  while (seq != null) {
    const e = logs.find((x) => x.seq === seq);
    if (!e) break;
    if (e.review?.decision === "accept" && !byStep[e.step]) byStep[e.step] = e;
    seq = e.parent_seq;
  }
  const out = [];
  const id = byStep.identity, main = id?.artifacts.find((a) => a.role === "identity_ref" && a.crop !== "face");
  if (main) out.push({ view: "front", a: main });
  for (const st of VIEW_STEPS) { const a = byStep[st]?.artifacts.find((x) => x.role === "identity_view"); if (a) out.push({ view: st.slice(5), a }); }
  return out;
}

// ---------- workstation health ----------
async function pollHealth() {
  try {
    const h = await api("/api/health");
    const el = $("#health");
    if (h.workstation !== "ok") { el.innerHTML = `<span class="dot bad"></span>workstation unreachable`; return; }
    const one = (label, x) => x.error ? `<span class="h-host"><span class="dot bad"></span>${esc(label)}<span class="h-more"> unreachable</span></span>`
      : `<span class="h-host"><span class="dot ok"></span>${esc(label)}${x.busy ? " · busy" : ""}<span class="h-more"> · VRAM ${x.vram_used_gb}/${x.vram_total_gb} GB · RAM ${x.ram_used_gb}/${x.ram_total_gb} GB` +
        (x.busy ? ` · ${esc(x.busy)}` : "") + (x.queue_depth ? ` · queue ${x.queue_depth}` : "") + `</span></span>`;
    el.innerHTML = Object.entries(h.hosts || { workstation: h }).map(([k, x]) => one(k, x)).join(`<span class="h-sep"> &nbsp;│&nbsp; </span>`);
  } catch { $("#health").innerHTML = `<span class="dot bad"></span>UI server error`; }
}

// ---------- request list ----------
async function loadList() {
  const list = (await api("/api/requests")).filter((r) => !state.filter || r.category === state.filter);
  $("#reqList").innerHTML = list.map((r) => `
    <div class="req-item ${r.id === state.current ? "active" : ""}" data-id="${esc(r.id)}">
      <div class="thumb" style="${r.thumb ? `background-image:url('${r.thumb}?w=120')` : ""}"></div>
      <div><div class="p"><span class="cat-tag">${esc(CAT_LABEL[r.category] || r.category)}</span> ${esc(r.prompt)}</div>
        <span class="badge ${esc(r.status)}">${esc(r.status.replace("_", " "))}${r.current_step && r.status !== "completed" ? " · " + esc(r.current_step) : ""}</span></div>
    </div>`).join("") || `<div class="muted" style="padding:8px">No requests yet.</div>`;
  for (const el of document.querySelectorAll(".req-item")) el.onclick = () => openRequest(el.dataset.id);
}
for (const b of document.querySelectorAll("[data-filter]")) b.onclick = () => {
  state.filter = b.dataset.filter;
  for (const x of document.querySelectorAll("[data-filter]")) x.classList.toggle("primary", x === b);
  loadList();
};

// ---------- library: saved identities and poses ----------
// mode "browse": look and delete · mode "pick": choose one (onPick(asset)); filter(asset) hides incompatible ones
// kinds: the tabs offered in pick mode (default: only `kind`); roles: also offer an identity's turnaround views
let lib = { kind: "identity", mode: "browse", onPick: null, filter: null, kinds: null, roles: false };
function openLibrary(opts = {}) {
  lib = { kind: "identity", mode: "browse", onPick: null, filter: null, kinds: null, roles: false, ...opts };
  $("#libModal").classList.remove("hidden");
  return loadLibrary();
}
async function loadLibrary() {
  for (const b of document.querySelectorAll("[data-libtab]")) {
    b.classList.toggle("primary", b.dataset.libtab === lib.kind);
    b.classList.toggle("hidden", lib.mode === "pick" && !(lib.kinds || [lib.kind]).includes(b.dataset.libtab));
  }
  $("#libHint").classList.remove("open");
  $("#libHint").textContent = lib.mode === "pick" ? `Choose a saved ${lib.kind}.`
    : "Accepted results are saved here automatically: identities (with their 4 views), poses, and images from Generate, Refine and Matte. Any request can use them. Deleting one does not change requests that already used it.";
  let items = [];
  try { items = await api(`/api/assets?kind=${lib.kind}`); } catch (e) { $("#libGrid").innerHTML = `<div class="error">${esc(e.message)}</div>`; return; }
  const shown = lib.filter ? items.filter(lib.filter) : items;
  $("#libGrid").innerHTML = shown.map((a) => `
    <div class="lib-card" data-asset="${esc(a.id)}">
      <img src="${narrow() ? a.thumb.replace("w=240", "w=480") : a.thumb}" loading="lazy" class="lib-main ${a.rgba ? "checker" : ""}" data-full="${a.files?.image || ""}">
      ${viewStrip(a)}
      <div class="lbl" title="${esc(a.label)}">${esc(a.label || "untitled")}</div>
      <div class="muted">${esc((a.created_at || "").slice(0, 16).replace("T", " "))}${a.pose_kind ? ` · ${a.pose_kind === "scene" ? "3D scene" : "2D skeleton"}` : ""}${a.step ? ` · ${esc(CAT_LABEL[a.step] || a.step)}${a.rgba ? " (transparent)" : ""}` : ""}</div>
      ${a.source?.request_id ? `<a href="#${esc(a.source.request_id)}" class="muted" data-libsrc>from request #${esc(a.source.seq)}</a>` : ""}
      <div class="row lib-actions">${lib.mode === "pick" ? `<button class="btn small primary" data-use="${esc(a.id)}">Use</button>${lib.roles && VIEW_ORDER.some((v) => a.files?.[`view_${v}`]) ? `<div class="lib-views">${VIEW_ORDER.filter((v) => a.files?.[`view_${v}`]).map((v) => `<button class="btn small" data-use="${esc(a.id)}" data-role="view_${v}">${v}</button>`).join("")}</div>` : ""}`
        : `<button class="btn small danger" data-del="${esc(a.id)}">Delete</button>`}</div>
    </div>`).join("") || `<div class="muted">Nothing saved yet${lib.filter && items.length ? " that fits here" : ""}.</div>`;
  for (const b of document.querySelectorAll("[data-use]")) b.onclick = () => {
    const a = shown.find((x) => x.id === b.dataset.use); closeLibrary(); lib.onPick?.({ ...a, kind: lib.kind, role: b.dataset.role || "image" });
  };
  for (const b of document.querySelectorAll("[data-libsrc]")) b.onclick = () => closeLibrary();
  for (const img of document.querySelectorAll("#libGrid img.lib-main")) if (img.dataset.full) img.onclick = () => openLightbox(img.dataset.full);
  for (const b of document.querySelectorAll("[data-del]")) b.onclick = async () => {
    if (!b.classList.contains("armed")) { b.classList.add("armed"); b.textContent = `${TAP} again to delete`; setTimeout(() => { b.classList.remove("armed"); b.textContent = "Delete"; }, 4000); return; }
    try { await api(`/api/assets/${lib.kind}/${b.dataset.del}`, { method: "DELETE" }); loadLibrary(); }
    catch (e) { $("#libHint").textContent = e.message; }
  };
}
const VIEW_ORDER = ["front", "left", "back", "right"];
function viewStrip(a) {
  const vs = VIEW_ORDER.filter((v) => a.files?.[`view_${v}`]);
  return vs.length ? `<div class="view-strip">${vs.map((v) => `<img src="${a.files[`view_${v}`]}?w=120" title="${v} view" loading="lazy">`).join("")}</div>` : "";
}
function closeLibrary() { $("#libModal").classList.add("hidden"); }
$("#libBtn").onclick = () => openLibrary();
$("#pgBtn").onclick = async () => { const { openPlayground } = await import("/playground.js"); openPlayground(); };
$("#menuBtn").onclick = (e) => { e.stopPropagation(); $(".top-actions").classList.toggle("open"); };
document.addEventListener("click", () => $(".top-actions").classList.remove("open"));
$("#libClose").onclick = closeLibrary;
$("#libHint").onclick = () => $("#libHint").classList.toggle("open");   // phones show the hint clamped to two lines
for (const b of document.querySelectorAll("[data-libtab]")) b.onclick = () => { lib.kind = b.dataset.libtab; loadLibrary(); };
// new-request form: choose / clear a saved identity or pose
const F = (name) => $(`#newForm input[name=${name}]`);
for (const b of document.querySelectorAll("[data-pick]")) b.onclick = () => {
  const slot = b.dataset.pick;
  const show = (a, extra = "") => {
    $(`[data-chosen=${slot}]`).innerHTML = `<img src="${a.role && a.role !== "image" && a.files?.[a.role] ? a.files[a.role] + "?w=120" : a.thumb}"> ${esc(a.label || a.id.slice(0, 8))}${extra}`;
    $(`[data-clear=${slot}]`).classList.remove("hidden");
  };
  if (slot === "image")   // REFINE / MATTE: any library image (an identity's views too)
    return openLibrary({ kind: "image", kinds: ["image", "identity", "pose"], roles: true, mode: "pick", onPick: (a) => {
      F("image_kind").value = a.kind; F("image_id").value = a.id; F("image_role").value = a.role;
      $('#newForm input[data-files="image"]').value = "";
      show(a, a.role !== "image" ? ` <span class="muted">(${esc(a.role.replace("view_", ""))} view)</span>` : "");
    } });
  openLibrary({ kind: slot, mode: "pick", filter: slot === "pose" ? (a) => a.pose_kind === "scene" : null, onPick: (a) => {
    F(`${slot}_asset`).value = a.id; show(a);
  } });
};
for (const b of document.querySelectorAll("[data-clear]")) b.onclick = () => clearSlot(b.dataset.clear);
function clearSlot(slot) {
  if (slot === "image") { F("image_kind").value = F("image_id").value = F("image_role").value = ""; }
  else F(`${slot}_asset`).value = "";
  $(`[data-chosen=${slot}]`).textContent = "none"; $(`[data-clear=${slot}]`).classList.add("hidden");
}
const CAT_FORM = {
  identity: { hint: "A new character: describe it, or build it from a reference photo (or a saved identity). You review the character (its front) first; each accept then generates the next view (left, back, right), so a wrong character costs one image. Accepting the right view saves the character with its 4 views to the library.",
    prompt: "Describe the character", placeholder: "e.g. a young woman with short silver hair, red bomber jacket, black jeans, white sneakers", identity: "Or start from a saved identity <span class=\"muted\">optional: its image is the reference</span>" },
  pose: { hint: "A new pose (3D body + camera): describe it, edit a saved pose with a prompt, or leave both empty and pose the body by hand with “Edit in 3D”. Saved to the pose library when you accept.",
    prompt: "Describe the pose <span class=\"muted\">optional</span>", placeholder: "e.g. sitting cross-legged, hands on the knees, seen from slightly above", pose: "Saved pose to edit <span class=\"muted\">optional</span>" },
  generate: { hint: "Put a saved identity into a saved pose. Both come from the library; the result is saved to the image library when you accept.",
    prompt: "Setting and style <span class=\"muted\">optional</span>", placeholder: "e.g. plain light-grey studio background, soft daylight, photorealistic", identity: "Identity <span class=\"muted\">required</span>", pose: "Pose <span class=\"muted\">required</span>" },
  refine: { hint: "Restore faces and hands of any image: from the library (identities, poses, images) or from your disk." },
  matte: { hint: "Remove the background of any image: from the library or from your disk. The result is a transparent PNG." },
};
function setCategory(cat) {
  const f = CAT_FORM[cat];
  F("category").value = cat;
  for (const b of document.querySelectorAll("[data-cat]")) b.classList.toggle("primary", b.dataset.cat === cat);
  for (const el of document.querySelectorAll("#newForm [data-for]")) {
    const on = el.dataset.for.split(" ").includes(cat);
    el.classList.toggle("hidden", !on);
    for (const i of el.querySelectorAll("input, textarea, select")) i.disabled = !on;   // hidden fields are not sent
  }
  $("[data-cathint]").textContent = f.hint;
  if (f.prompt) { $("[data-prompt-label]").innerHTML = f.prompt; $("#newForm textarea").placeholder = f.placeholder; }
  if (f.identity) $("[data-identity-label]").innerHTML = f.identity;
  if (f.pose) $("[data-pose-label]").innerHTML = f.pose;
  $("#newError").textContent = "";
}
for (const b of document.querySelectorAll("[data-cat]")) b.onclick = () => setCategory(b.dataset.cat);
$('#newForm input[data-files="image"]').onchange = (e) => { if (e.target.files.length) clearSlot("image"); };

// ---------- request view ----------
function closeRequest() {   // back to the list (phones)
  state.current = null; state.view = null; state.viewKey = null; clearTimeout(state.timer);
  document.body.classList.remove("req-open");
  $("#main").innerHTML = `<div class="empty">Select a request, or start a new one.</div>`;
  loadList();
}
function backToList() {
  if (history.state?.fromList) history.back();   // the phone's back gesture does the same
  else { history.pushState(null, "", location.pathname); closeRequest(); }
}
async function openRequest(id) {
  state.current = id; state.selectedSeq = null; state.viewKey = null;
  document.body.classList.add("req-open");
  if (location.hash.slice(1) !== id) { history.pushState({ fromList: true }, "", `#${id}`); }
  if (narrow()) window.scrollTo(0, 0);
  await refresh();
  loadList();
}

async function refresh() {
  if (!state.current) return;
  clearTimeout(state.timer);
  try {
    const v = await api(`/api/requests/${state.current}`);
    const key = JSON.stringify(v);
    state.view = v;
    if (key !== state.viewKey) { state.viewKey = key; render(); }  // idle polls must not rebuild the page
  } catch (e) { $("#main").innerHTML = `<div class="error">${esc(e.message)}</div>`; }
  const v = state.view;
  const busy = v && ((v.summary.status === "running" && !v.stalled) || v.job?.state === "running");
  state.timer = setTimeout(refresh, busy ? 2000 : 10000);
  if (!busy) loadList();
}

const fileUrl = (rid, art) => `/files/${art.request_id || rid}/${(art.file || "").split("/").pop()}`;
const scoreClass = (x) => (x >= 0.85 ? "good" : x >= 0.65 ? "mid" : "bad");

function draftKey() { return `${state.current}:${state.view?.summary.current_seq}`; }

function render() {
  // keep the feedback draft (text, cursor, focus) across re-renders
  const ta = $("#feedback");
  const hadFocus = ta && document.activeElement === ta;
  const sel = ta ? [ta.selectionStart, ta.selectionEnd] : null;
  const { summary: s, logs, pipeline, job, final_url, package_url } = state.view;
  const stalled = state.view.stalled && job?.state !== "running";
  const busy = (s.status === "running" && !stalled) || job?.state === "running";
  const current = s.current_seq ? logs.find((l) => l.seq === s.current_seq) : null;
  const accepted = new Set(s.accepted_chain);
  const chips = pipeline.map((step) => {
    const acc = logs.find((l) => accepted.has(l.seq) && l.step === step);
    let cls = acc ? "done" : "";
    if (s.current_step === step && s.status !== "completed") cls = busy ? "running" : stalled || current?.status === "failed" ? "failed" : "current";
    return `<span class="chip ${cls}">${step === "identity" && staged() ? "Front" : STEP_LABEL[step] || step}</span>`;
  }).join("");

  let body = sourcesCard(logs, s);
  if (job?.state === "error") body += `<div class="card"><div class="error">Last action (${esc(job.action)}) failed: ${esc(job.error)}</div></div>`;
  if (stalled) {
    body += `<div class="card"><h2>Stalled</h2>
      <div class="error">#${esc(s.current_seq)} ${esc(STEP_LABEL[s.current_step] || s.current_step)} stopped before it finished: the
        console or the workstation's services were stopped while it ran (e.g. a logout on the workstation), so nothing was produced.</div>
      <div class="row" style="margin-top:10px"><button class="btn primary" data-act="recover">Recover</button>
        <span class="hint">Marks the cut-off attempt as failed and puts the request back under review: then Redo, Adjust (your
        text is kept), Undo or go back to an earlier attempt.</span></div></div>`;
  } else if (busy) {
    body += `<div class="card"><div class="running-box"><div class="spinner"></div>Running <b>${esc(STEP_LABEL[s.current_step] || s.current_step || job.action)}</b> on the workstation… this page updates by itself.</div></div>`;
  } else if (s.status === "awaiting_review" && current) {
    body += reviewCard(current, true);
  } else if (s.status === "completed" && s.category && s.category !== "matte") {
    const done = logs.find((l) => l.seq === s.accepted_chain.at(-1));
    body += `<div class="card"><h2>Done ${package_url ? `<a class="btn small" href="${package_url}" download>Download all (4 views + sheet, ZIP)</a>` : final_url ? `<a class="btn small" href="${final_url}" download>Download PNG</a>` : ""}</h2>
      <div class="muted">Accepted #${esc(done?.seq)}; saved to the library${done?.review?.saved_as ? ` (${esc(done.review.saved_as.kind)} ${esc(done.review.saved_as.id.slice(0, 8))})` : ""}.</div>
      ${staged() ? `<div class="gallery turnaround" style="margin-top:10px">${turnaroundSoFar(done?.seq).map((t) => fig(t.a.url, `${t.view}`)).join("")}</div>` : ""}
      ${s.final_sheet ? `<div class="gallery" style="margin-top:10px">${fig(`/files/${s.request_id}/${s.final_sheet}`, "all four views in one image (in the ZIP too)")}</div>` : ""}</div>`;
    if (done && !staged()) body += reviewCard(done, false);
  } else if (s.status === "completed" && final_url) {
    body += `<div class="card"><h2>Final image <a class="btn small" href="${final_url}" download>Download PNG</a></h2>
      ${matteViewer(final_url)}</div>`;
  } else if (s.status === "rejected") {
    body += `<div class="card"><h2>Rejected</h2><div class="muted">The request was stopped at #${esc(s.rejected_at_seq)}. Everything stays archived below.</div></div>`;
  }
  body += historyCard(logs, s);

  $("#main").innerHTML = `
    <button class="btn small back-btn" data-back>‹ Requests</button>
    <div class="req-head"><h1>${esc(s.prompt)}</h1>
      <div class="meta">${esc(s.request_id)} · ${esc(s.status.replace("_", " "))} · GPU ${esc(s.gpu_seconds_total)}s</div></div>
    <div class="pipeline">${chips}</div>${body}`;
  bind();
  $("[data-back]").onclick = backToList;
  const nta = $("#feedback");
  if (nta) {
    const cut = state.view.logs.find((x) => x.seq === state.view.summary.current_seq)?.interrupted;   // recovered: keep the text
    nta.value = state.drafts[draftKey()] ?? (cut?.decision === "adjust" && cut.feedback ? cut.feedback : "");
    nta.oninput = () => { state.drafts[draftKey()] = nta.value; };
    if (hadFocus) { nta.focus(); if (sel) nta.setSelectionRange(sel[0], sel[1]); }
  }
}

// ---------- step renderers ----------
const display = (url) => narrow() && url.startsWith("/files/") ? url.replace("/files/", "/thumb/") + "?w=1024" : url;
function fig(url, cap, small = false, cls = "") {
  return `<div class="fig ${small ? "small" : ""}"><img class="${cls}" src="${display(url)}" data-full="${url}" loading="lazy">${cap ? `<div class="cap">${esc(cap)}</div>` : ""}</div>`;
}
const byRole = (l, role) => l.artifacts.filter((a) => a.role === role);

// turnaround views of the identity (front, left, back, right), in that order
function viewsRow(l) {
  const vs = byRole(l, "identity_view"), order = ["front", "left", "back", "right"];
  if (!vs.length) return l.advisory?.views_note ? `<div class="hint">${esc(l.advisory.views_note)}</div>` : "";
  vs.sort((a, b) => order.indexOf(a.view) - order.indexOf(b.view));
  return `<h3 style="margin:12px 0 4px">Turnaround</h3><div class="gallery turnaround">${vs.map((a) => fig(a.url, `${a.view} view`)).join("")}</div>`;
}

function areaEditBody(l, rid) {
  const ip = l.inputs.inpaint, role = l.step === "identity" ? "identity_ref" : VIEW_STEPS.includes(l.step) ? "identity_view" : "candidate";
  const res = l.artifacts.find((a) => a.role === role && a.crop !== "face"), ov = byRole(l, "inpaint_overlay")[0];
  let h = res && ip?.base ? compare(fileUrl(rid, ip.base), res.url, "edited") : "";
  h += `<div class="gallery" style="margin-top:10px">${ov ? fig(ov.thumb, "edited area (red outline)", true) : ""}${byRole(l, "identity_ref").filter((a) => a.crop === "face").map((a) => fig(a.thumb, "face crop (re-derived)", true)).join("")}${byRole(l, "pose_check").map((a) => fig(a.thumb, "pose check", true)).join("")}</div>`;
  h += `<div class="adv info">Area edit: “${esc(ip?.instruction)}” <span class="muted">(${esc(ip?.method || "edit")}; only the painted area changes)</span></div>`;
  return h;
}

function stepBody(l) {
  const rid = state.current, inp = l.inputs || {}, adv = l.advisory || {}, data = l.outputs?.data || {};
  let h = "";
  if (l.interrupted) {
    const c = l.interrupted, what = c.decision === "adjust" ? `Adjust “${esc(c.feedback || "")}”` : c.decision === "model" ? `a re-run (${esc(c.note || "other model")})`
      : c.decision === "inpaint" ? `an area edit “${esc(c.feedback || "")}”` : c.decision ? esc(c.decision) : "the first attempt";
    h += `<div class="adv warn">Interrupted while running ${what}. ${c.decision === "adjust" ? "Your text is back in the Adjust box: press Adjust &amp; retry to run it again." : "Redo runs it again."}${l.parent_seq ? ` Or go back to #${l.parent_seq} below.` : ""}</div>`;
  }
  if (inp.params?.model || inp.model || inp.inpaint?.model) {
    const gm = attemptModel(l);
    h += `<div class="adv info">Model: <b>${esc(state.view.generate_models?.[gm] || gm)}</b>${l.derivation === "model" ? ` (re-run of #${l.parent_seq} on this model, same inputs)` : ""}</div>`;
  }
  if (inp.mode === "inpaint" && inp.inpaint && !l.error) {
    h += areaEditBody(l, rid);
    if (l.step === "generate" && adv.pose_similarity != null) h += `<div class="adv info">Pose match <span class="score ${scoreClass(adv.pose_similarity)}">${adv.pose_similarity.toFixed(2)}</span></div>`;
    if (l.step === "identity" && inp.generation_prompt) h += `<div class="adv info">Generation prompt updated to match: ${esc(inp.generation_prompt)}</div>`;
    if (l.step === "identity") h += viewsRow(l);
    if (adv.note) h += `<div class="adv info">${esc(adv.note)}</div>`;
    h += `<details><summary>Details</summary><h3>Log #${l.seq}</h3><pre>${esc(JSON.stringify({ ...l, artifacts: undefined, traceback: l.traceback ? "(hidden)" : null }, null, 2))}</pre></details>`;
    return h;
  }
  switch (l.step) {
    case "input":
      h += `<div class="kv"><div class="k">prompt</div><div class="v">${esc(inp.prompt)}</div></div>`;
      if (l.artifacts.length) h += `<div class="gallery" style="margin-top:10px">${l.artifacts.map((a) => fig(a.thumb, a.role, true)).join("")}</div>`;
      break;
    case "plan": {
      const keys = [["title", "title"], ["style", "style"], ["identity_mode", "identity"], ["character_description", "character"],
        ["identity_prompt", "identity prompt"], ["pose_description", "pose"], ["generation_prompt", "generation prompt"], ["notes", "notes"]];
      h += `<div class="kv">${keys.filter(([k]) => data[k]).map(([k, lbl]) => `<div class="k">${lbl}</div><div class="v">${esc(data[k])}</div>`).join("")}</div>`;
      break;
    }
    case "identity":
      h += `<div class="gallery">${byRole(l, "identity_ref").map((a, i) => fig(a.url, a.crop === "face" ? "face crop" : a.crop === "original" ? "whole upload" : i === 0 ? (l.outputs?.data?.standardized ? "standard front image" : "identity reference") : "face crop")).join("")}${byRole(l, "identity_source").filter((a) => a.crop !== "face").map((a) => fig(a.thumb, "from your reference", true)).join("")}${byRole(l, "identity_pre_edit").filter((a) => a.crop !== "face" || inp.use === "face").map((a) => fig(a.thumb, "before this edit", true)).join("")}</div>`;
      if (inp.mode === "asset") h += `<div class="adv info">Saved identity from the library (${esc((inp.asset_id || "").slice(0, 8))}).</div>`;
      if (inp.mode === "views") h += `<div class="adv info">New turnaround views; the identity image is unchanged.</div>`;
      h += `<div class="hint" style="margin-top:6px">mode: ${esc(inp.mode)}${inp.select ? ` · person: ${esc(inp.select)} · using: ${esc(inp.use)}` : ""}</div>`;
      if (l.outputs?.data?.standardized) h += `<div class="adv info">Standard front image generated from your reference (full body, standing, plain background)${adv.front ? ` · seed ${esc(adv.front.seed)}` : ""}. Say "keep the photo as is" to use your upload directly instead.</div>`;
      if (inp.mode === "reference") h += inp.edits?.length
        ? `<div class="adv info">Edits applied to your reference, in order: ${inp.edits.map((e, i) => `${i + 1}. ${esc(e)}`).join(" ")}</div>`
        : `<div class="hint">Adjust with an appearance change (e.g. "make the suit navy, add glasses") to edit this reference, or with "left / right person", "face only", "whole image" to change the crop (a crop change starts again from your upload).</div>`;
      h += characterSheet(inp);
      h += viewsRow(l);
      if (staged() && !l.error) h += `<div class="hint" style="margin-top:6px">This is the character's front. Accepting it generates the left view next, then back and right, each reviewed on its own.</div>`;
      break;
    case "view_left": case "view_back": case "view_right": {
      const a = byRole(l, "identity_view")[0], v = l.step.slice(5), r = adv.view || {};
      const prior = turnaroundSoFar(l.parent_seq);
      h += `<div class="gallery turnaround">${a ? fig(a.url, `${v} view`) : ""}${prior.map((t) => fig(t.a.thumb, `${t.view} (accepted)`, true)).join("")}</div>`;
      if (r.facing) h += `<div class="adv ${r.facing_ok === false ? "warn" : "info"}">Faces ${esc(r.facing)} · seed ${esc(r.seed)}${r.tries > 1 ? ` · ${esc(r.tries)} tries` : ""}</div>`;
      if (inp.notes?.length) h += `<div class="adv info">Your notes, added to the prompt: ${inp.notes.map((n) => esc(n)).join("; ")}</div>`;
      if (inp.description) h += `<div class="hint" style="margin-top:6px">character: ${esc(inp.description)}</div>`;
      const next = { view_left: "back", view_back: "right" }[l.step];
      if (!l.error) h += `<div class="hint">${next ? `Accepting it generates the ${next} view next.` : "Accepting it finishes the request and saves the character with its 4 views to the library."}</div>`;
      break;
    }
    case "pose": {
      const ov = byRole(l, "pose_overlay")[0], sk = byRole(l, "control")[0], src = byRole(l, "pose_source")[0];
      const dp = byRole(l, "depth_control")[0];
      h += `<div class="gallery">${ov ? fig(ov.url, "skeleton on source") : ""}${sk ? fig(sk.thumb, "skeleton (sent to ControlNet)", true) : ""}${dp ? fig(dp.thumb, "depth map of the mannequin (sent too)", true) : ""}${src ? fig(src.thumb, inp.mode === "reference" ? "your pose photo" : "generated pose source", true) : ""}</div>`;
      if (adv.skeleton?.[0]) h += `<div class="adv info">${adv.people_detected} person(s) · body points ${adv.skeleton[0].body_points}/18 · hand points ${adv.skeleton[0].hand_points}/42</div>`;
      if (inp.mode === "asset") h += `<div class="adv info">Saved pose from the library: ${esc(inp.label || "")} (${esc((inp.asset_id || "").slice(0, 8))}).</div>`;
      if (inp.mode === "edited") h += `<div class="adv info">Edited in the 3D editor${inp.edited_from ? ` (from #${inp.edited_from})` : ""}. Hands, face and feet follow their joints.</div>`;
      break;
    }
    case "scene": {
      const ov = byRole(l, "pose_overlay")[0], rd = byRole(l, "scene_render")[0], sk = byRole(l, "control")[0];
      const maps = ["depth_map", "normal_map", "body_mask"].map((r) => byRole(l, r)[0]).filter(Boolean);
      h += `<div class="gallery">${ov ? fig(ov.url, "skeleton on the 3D render") : ""}${rd ? fig(rd.thumb, "3D render", true) : ""}${sk ? fig(sk.thumb, "skeleton (sent to ControlNet)", true) : ""}${maps.map((a) => fig(a.thumb, a.role.replace("_", " "), true)).join("")}</div>`;
      const how = { text: "posed from the plan's description", adjust: "your adjustment applied", asset: "saved 3D scene from the library", edited: `edited in 3D${inp.edited_from ? ` (from #${inp.edited_from})` : ""}` }[inp.mode] || inp.mode;
      const cam = adv.camera || {};
      h += `<div class="adv info">${esc(how)} · camera: ${esc(cam.type || "")}${cam.focal_mm ? ` ${esc(cam.focal_mm)} mm` : ""}${cam.frame && cam.frame !== "full" ? ` · ${esc(cam.frame)} framing` : ""}${adv.visibility ? ` · ${Object.entries(adv.visibility).map(([k, v]) => `${esc(k.replace("_", " "))} ${esc(v)}`).join(", ")}` : ""}</div>`;
      const rc = adv.render_check;
      if (rc) h += `<div class="adv ${rc.matches ? "info" : "warn"}">Render check (vision LLM): ${rc.matches ? "matches the request" : `differs: ${esc(rc.problems)}`}</div>`;
      if (adv.corrections?.length) {
        const rr = byRole(l, "scene_render_round");
        h += `<div class="adv info">Corrected automatically ${adv.corrections.length} time(s) after the render check:${adv.corrections.map((c) => ` <br>• ${esc(c.problems)}`).join("")}</div>`;
        if (rr.length) h += `<div class="gallery">${rr.map((a, i) => fig(a.thumb, `before correction ${i + 1}`, true)).join("")}</div>`;
      }
      if (adv.op_notes?.length) h += `<div class="adv warn">Not applied as asked: ${esc(adv.op_notes.join("; "))}</div>`;
      if (inp.ops?.length) h += `<details><summary>${inp.ops.length} pose operation(s)</summary><pre>${esc(inp.ops.map((o) => JSON.stringify(o)).join("\n"))}</pre></details>`;
      break;
    }
    case "generate": {
      const c = byRole(l, "candidate")[0], pc = byRole(l, "pose_check")[0];
      h += `<div class="gallery">${c ? fig(c.url, "result") : ""}${pc ? fig(pc.thumb, "pose check: skeleton found in the result", true) : ""}</div>`;
      const STRAT = { AN: "skeleton + soft normal map (default)", A: "skeleton only (most freedom for clothes and hair)",
        B: "the 3D render edited into the character (closest to the 3D body; may leave grey mannequin parts or skin-tight clothes)" };
      if (adv.model_note) h += `<div class="adv info">${esc(adv.model_note)}</div>`;
      if (inp.view) h += `<div class="adv info">View added to the prompt: ${esc(inp.view)}</div>`;
      if (inp.strategy_note) h += `<div class="adv info">Strategy switched automatically: ${esc(inp.strategy_note)}</div>`;
      if (inp.strategy) h += `<div class="adv info">From the 3D scene: ${esc(STRAT[inp.strategy] || inp.strategy)}. Adjust with "closer to the 3D body", "more freedom" (skeleton only) or "default strategy" to switch.</div>`;
      if (adv.pose_similarity != null) h += `<div class="adv info">Pose match <span class="score ${scoreClass(adv.pose_similarity)}">${adv.pose_similarity.toFixed(2)}</span> over ${adv.joints_compared} joints${adv.least_matching?.length ? ` · least matching: ${esc(adv.least_matching.join(", "))}` : ""}</div>`;
      break;
    }
    case "refine": {
      const r = byRole(l, "refined")[0], ov = byRole(l, "refine_overlay")[0];
      if (data.skipped) { h += `<div class="muted">Refinement skipped; the image passes through unchanged.</div>`; if (r) h += fig(r.url, "unchanged"); break; }
      if (inp.image && r) h += compare(fileUrl(rid, inp.image), r.url);
      if (ov) h += `<div class="gallery" style="margin-top:10px">${fig(ov.thumb, "refined regions (red: face, blue: hands, grey: skipped)", true)}</div>`;
      if (adv.scene_hint) h += `<div class="adv info">${esc(adv.scene_hint[0].toUpperCase() + adv.scene_hint.slice(1))}${adv.verify ? ` · check: ${esc(adv.verify)}` : ""}${adv.wall_seconds ? ` · ${esc(adv.wall_seconds)} s` : ""}</div>`;
      if (adv.skipped?.length) h += `<div class="adv info">Skipped: ${adv.skipped.map((g) => `${esc(g.part.replace("_", " "))} (${esc(g.reason)})`).join(" · ")}${adv.verify === "confidence_fallback" ? " · visibility check failed, used strict confidence instead" : ""}. Say "refine hands anyway" to force it.</div>`;
      break;
    }
    case "matte": {
      const f = l.artifacts.find((a) => a.role === "final_candidate");
      if (f) h += matteViewer(f.url);
      if (adv.silhouette_iou != null) h += `<div class="adv info">Cutout vs. the 3D body's silhouette: ${Math.round(adv.silhouette_iou * 100)}% overlap (clothes and hair change the outline; only a large gap matters)</div>`;
      if (adv.alpha) h += `<div class="adv info">method: ${esc(data.method)} · transparent ${adv.alpha.transparent_pct}% · opaque ${adv.alpha.opaque_pct}% · partial ${adv.alpha.partial_pct}%</div>`;
      break;
    }
    default:
      h += `<div class="gallery">${l.artifacts.filter((a) => a.kind === "image").map((a) => fig(a.thumb, a.role, true)).join("")}</div>`;
  }
  if (l.review?.saved_as) h += `<div class="adv info">Saved to the library as ${esc(l.review.saved_as.kind)} ${esc(l.review.saved_as.id.slice(0, 8))}.</div>`;
  if (adv.warning) h += `<div class="adv warn">⚠ ${esc(adv.warning)}</div>`;
  if (adv.note) h += `<div class="adv info">${esc(adv.note)}</div>`;
  if (l.error) h += `<div class="adv warn">This attempt failed: ${esc(l.error)}</div>`;
  const rev = inp.agent_revision;
  if (rev?.rationale) h += `<div class="adv info">Agent change: ${esc(rev.rationale)} <span class="muted">(${esc(rev.engine)})</span></div>`;
  const p = inp.params || {}, meta = l.service?.meta || {};
  const bits = [p.seed != null && `seed ${p.seed}`, p.model, p.width && `${p.width}×${p.height}`, meta.gpu_seconds != null && `GPU ${meta.gpu_seconds}s`,
    meta.vram_mode && `VRAM ${meta.vram_mode} ${meta.vram_peak_gb} GB`, inp.references?.length && `${inp.references.length} ref(s)`].filter(Boolean);
  h += `<details><summary>Details${bits.length ? ": " + esc(bits.join(" · ")) : ""}</summary>
    ${inp.prompt ? `<h3>Prompt sent</h3><pre>${esc(inp.prompt)}</pre>` : ""}
    <h3>Log #${l.seq}</h3><pre>${esc(JSON.stringify({ ...l, artifacts: undefined, traceback: l.traceback ? "(hidden)" : null }, null, 2))}</pre></details>`;
  return h;
}

function compare(beforeUrl, afterUrl, what = "refined") {
  return `<div class="compare" data-compare><img src="${display(beforeUrl)}" class="before"><div class="after" style="width:50%"><img src="${display(afterUrl)}"></div>
    <input type="range" min="0" max="100" value="50"><div class="hint">Left of the line: ${what} · right: before. Drag to compare.</div></div>`;
}

function matteViewer(url) {
  const bg = state.matteBg;
  return `<div class="row" style="margin-bottom:8px">
      ${["checker", "dark", "white"].map((b) => `<button class="btn small ${b === bg ? "primary" : ""}" data-matte-bg="${b}">${b}</button>`).join("")}</div>
    <div class="gallery"><div class="fig"><img src="${url}" data-full="${url}" class="${bg === "checker" ? "checker" : "bg-" + bg}"></div></div>`;
}

// ---------- going back to an earlier attempt ----------
const resultThumb = (l) => l.artifacts.find((a) => a.kind === "image" && a.crop !== "face" &&
  ["candidate", "refined", "final_candidate", "identity_view", "identity_ref", "scene_render", "pose_overlay"].includes(a.role));
function canRevisit(l) {
  const s = state.view.summary;
  return !["rejected", "running"].includes(s.status) && state.view.job?.state !== "running" &&
    state.view.pipeline.includes(l.step) && l.derivation !== "source" && l.status !== "failed" &&
    !(s.status === "awaiting_review" && l.seq === s.current_seq);
}
function earlierAttempts(l) {   // the other results of this step, newest first, one click to go back
  const same = state.view.logs.filter((x) => x.step === l.step && x.seq !== l.seq && canRevisit(x) && x.derivation !== "revisit");
  if (!same.length) return "";
  return `<div class="earlier"><div class="hint">Earlier attempts of this step: ${COARSE ? "tap" : "click"} one to go back to it (no re-run; this attempt stays in the history)</div>
    <div class="gallery">${same.reverse().map((x) => { const t = resultThumb(x);
      return `<button class="earlier-item" data-revisit="${x.seq}" title="Go back to #${x.seq}">${t ? `<img src="${t.thumb}?w=160">` : ""}
        <span>#${x.seq} ${esc(x.derivation === "fresh" ? "first" : x.derivation === "model" ? `on ${attemptModel(x)}` : x.derivation)}${x.review?.feedback ? ": " + esc(x.review.feedback.slice(0, 30)) : ""}</span></button>`; }).join("")}</div></div>`;
}

// The image model an attempt used (area edits: the model of the edit itself).
// The identity's JSON character sheet (the identity image's prompt), rebuilt from the whole history by the local LLM.
function characterSheet(inp) {
  const sh = inp.character_sheet;
  if (!sh) return "";
  let h = `<h3 style="margin-top:12px">Character sheet <span class="muted" style="font-weight:normal">sent to the image model as JSON; later entries in the history win</span></h3>`;
  h += `<div class="kv">${Object.entries(sh).map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${esc(v)}</div>`).join("")}</div>`;
  const hist = inp.character_history || [];
  if (hist.length) h += `<details><summary>History (${hist.length})</summary><ol>${hist.map((x) => `<li><span class="muted">${esc(x.source)}</span> ${esc(x.text)}</li>`).join("")}</ol></details>`;
  return h;
}

function attemptModel(l) {
  const i = l.inputs || {};
  return (i.mode === "inpaint" && i.inpaint?.model) || i.params?.model || i.model || state.view.summary.image_model || "turbo";
}
const modelOptions = (cur) => Object.entries(state.view.generate_models || {}).map(([k, v]) =>
  `<option value="${k}" ${k === cur ? "selected" : ""}>${esc(v)}</option>`).join("");

// Live card: re-run this attempt on another image model (every step that generates; owner request 2026-12-03).
function modelRow(l) {
  if (l.model_block === undefined || !state.view.generate_models) return "";
  if (l.model_block) return `<div class="row model-row"><span class="hint">Model: ${esc(l.model_block)}</span></div>`;
  const what = l.inputs?.mode === "inpaint" ? "the same area edit" : "the same inputs and seed";
  return `<div class="row model-row"><label class="hint" for="genModel">Model</label>
    <select id="genModel" class="btn small">${modelOptions(attemptModel(l))}</select>
    <button class="btn" data-act="model">Run on this model</button>
    <span class="hint">Runs ${what} on the chosen model as a new attempt, to compare with this one.</span></div>`;
}

function reviewCard(l, live) {
  const failed = l.status === "failed";
  const acc = state.view.summary.accepted_chain;
  let actions = "";
  if (live) {
    actions = `<div class="actions">
      <div class="row">
        <button class="btn primary" data-act="accept" ${failed ? "disabled" : ""}>Accept</button>
        <button class="btn" data-act="redo">Redo (same inputs)</button>
        ${l.step === "pose" && !failed ? `<button class="btn" data-act="pose3d">Edit in 3D</button>` : ""}
        ${l.step === "scene" && !failed ? `<button class="btn" data-act="scene3d">Edit in 3D</button>` : ""}
        ${["identity", "generate", ...VIEW_STEPS].includes(l.step) && !failed ? `<button class="btn" data-act="areaedit">Edit an area</button>` : ""}
        ${l.step === "identity" && !failed && !staged() ? `<button class="btn" data-act="views" title="Generate the front / left / back / right views again with other seeds; the identity image stays">New views</button>` : ""}
        ${VIEW_STEPS.includes(l.step) ? `<button class="btn" data-act="views" title="The same view with another seed">Try another seed</button>` : ""}
        ${l.step === "scene" ? `<button class="btn" data-act="useasset">Use a saved pose</button>` : ""}
        <button class="btn danger" data-act="reject">Reject request</button>
        <span style="flex:1"></span>
        <select id="undoTo" class="btn small">${acc.map((q) => { const e = state.view.logs.find((x) => x.seq === q);
          return `<option value="${q}">#${q} ${esc(STEP_LABEL[e?.step] || e?.step)}</option>`; }).join("")}</select>
        <button class="btn small" data-act="undo">Undo to here</button>
      </div>
      ${modelRow(l)}
      ${l.adjustable === false ? `<div class="hint">This step can't be adjusted in its current mode. Accept, redo, reject, or undo.</div>` : `
      <textarea id="feedback" rows="2" placeholder="${VIEW_STEPS.includes(l.step) ? "Adjust: describe what is wrong, e.g. 'the hood is down at the back', 'the backpack is missing' (same seed, your note goes into the prompt)" : l.step === "scene" ? "Adjust: describe the change, e.g. 'raise the left arm higher, make a fist', 'view from the left, 85 mm', 'now sitting cross-legged'" : "Adjust: describe what to change, e.g. 'make the jacket green', 'only fix the face', 'use the person on the left'"}"></textarea>
      <div class="row"><button class="btn" data-act="adjust">Adjust &amp; retry</button>
        <span class="hint">A new attempt of this step runs with your feedback; nothing is overwritten.</span></div>`}
    </div>`;
  }
  const sm = state.view.summary;
  if (!live && acc.includes(l.seq) && sm.status !== "rejected" && sm.status !== "running" &&
      !(l.step === state.view.pipeline.at(-1))) {
    actions = `<div class="actions"><div class="row"><button class="btn" data-branch="${l.seq}">Branch from here</button>
      <span class="hint">Re-runs the step after #${l.seq} as a new branch. Everything already made stays archived.</span></div></div>`;
  }
  if (!live && canRevisit(l)) {
    actions += `<div class="actions"><div class="row"><button class="btn primary" data-revisit="${l.seq}">Go back to this attempt</button>
      <span class="hint">#${l.seq} is under review again (no re-run): accept it, adjust it or edit an area from here.${state.view.summary.status === "awaiting_review" ? ` The attempt now under review (#${state.view.summary.current_seq}) stays in the history.` : ""}</span></div></div>`;
  }
  const how = l.derivation === "revisit" ? ` · back to #${l.revisit_of}` : l.derivation !== "fresh" ? ` · ${l.derivation} of #${l.parent_seq}` : "";
  const head = `#${l.seq} ${STEP_LABEL[l.step] || l.step} <span class="muted">attempt ${l.attempt}${how}</span>`;
  return `<div class="card"><h2>${live ? "Review: " : ""}${head}</h2>${stepBody(l)}${actions}${live ? earlierAttempts(l) : ""}</div>`;
}

// ---------- history / branch tree ----------
// category requests: what the step works on (saved identity / pose, the input image), recorded as source logs
function sourcesCard(logs, s) {
  if (!s.category) return "";
  const figs = [];
  for (const l of logs.filter((x) => x.derivation === "source")) {
    if (l.step === "identity") {
      const main = l.artifacts.find((a) => a.role === "identity_ref" && a.crop !== "face");
      if (main) figs.push(fig(main.thumb, `identity ${esc((l.inputs.asset_id || "").slice(0, 8))}`, true));
      for (const v of VIEW_ORDER) { const a = l.artifacts.find((x) => x.role === "identity_view" && x.view === v); if (a) figs.push(fig(a.thumb, `${v} view`, true)); }
    } else if (l.step === "scene" || l.step === "pose") {
      const a = l.artifacts.find((x) => ["scene_render", "pose_overlay", "pose_preview", "control"].includes(x.role));
      if (a) figs.push(fig(a.thumb, `pose: ${l.inputs.label || (l.inputs.asset_id || "").slice(0, 8)}`, true));
    } else if (l.step === "generate") {
      const a = l.artifacts.find((x) => x.role === "candidate");
      if (a) figs.push(fig(a.thumb, "input image", true));
    }
  }
  const inp = logs.find((l) => l.step === "input")?.inputs || {};
  if (s.category === "identity") for (const a of inp.identity_uploads || []) figs.push(fig(fileUrl(s.request_id, a), "reference", true));
  if (s.category === "pose" && inp.pose_asset) figs.push(fig(fileUrl(s.request_id, inp.pose_asset.artifacts.image), `saved pose: ${inp.pose_asset.label || ""}`, true));
  if (!figs.length) return "";
  return `<div class="card sources"><h3 style="margin:0 0 6px">${esc(CAT_LABEL[s.category])} · sources</h3><div class="gallery">${figs.join("")}</div></div>`;
}

function historyCard(logs, s) {
  const kids = {};
  for (const l of logs) (kids[l.parent_seq ?? "root"] ||= []).push(l);
  const chain = new Set(s.accepted_chain);
  const thumbOf = resultThumb;
  const node = (l) => {
    const d = l.review?.decision || (l.status === "failed" ? "failed" : "awaiting");
    const t = thumbOf(l);
    const cls = [chain.has(l.seq) ? "on-chain" : "", l.seq === s.current_seq ? "current" : "", l.seq === state.selectedSeq ? "sel" : ""].join(" ");
    return `<li><div class="node ${cls}" data-seq="${l.seq}">${t ? `<img src="${t.thumb}?w=80">` : ""}
      <span class="lbl">#${l.seq} ${esc(STEP_LABEL[l.step] || l.step)}${l.derivation === "revisit" ? ` <span class="muted">↩ #${l.revisit_of}</span>` : ""}</span><span class="dec">${esc(d)}${l.review?.feedback ? ": " + esc(l.review.feedback.slice(0, 40)) : ""}</span></div>
      ${kids[l.seq] ? `<ul>${kids[l.seq].map(node).join("")}</ul>` : ""}</li>`;
  };
  const sel = state.selectedSeq ? logs.find((l) => l.seq === state.selectedSeq) : null;
  return `<div class="card"><h2>History <span class="muted">every attempt, as a tree of branches · green = accepted chain</span></h2>
    <div class="split"><div class="tree"><ul>${(kids.root || []).map(node).join("")}</ul></div>
    <div>${sel ? reviewCard(sel, false) : `<div class="muted">${TAP} an attempt to inspect it, or to go back to it.</div>`}</div></div></div>`;
}

// ---------- events ----------
function bind() {
  for (const n of document.querySelectorAll(".node")) n.onclick = () => {
    state.selectedSeq = +n.dataset.seq; render();
    if (narrow()) $(".split > div:last-child")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  for (const b of document.querySelectorAll("[data-matte-bg]")) b.onclick = () => { state.matteBg = b.dataset.matteBg; render(); };
  for (const img of document.querySelectorAll(".fig img")) img.onclick = () => openLightbox(img.dataset.full);
  for (const c of document.querySelectorAll("[data-compare]")) {
    const range = $("input", c), after = $(".after", c), before = $(".before", c);
    const sync = () => { after.style.width = range.value + "%"; $("img", after).style.width = before.clientWidth + "px"; };
    range.oninput = sync; before.complete ? sync() : (before.onload = sync);
  }
  for (const b of document.querySelectorAll("[data-act]")) b.onclick = () => act(b.dataset.act, b);
  for (const b of document.querySelectorAll("[data-revisit]")) b.onclick = async () => {
    b.disabled = true;
    try { await post(`/api/requests/${state.current}/revisit`, { seq: +b.dataset.revisit }); state.selectedSeq = null; window.scrollTo({ top: 0, behavior: "smooth" }); setTimeout(refresh, 100); }
    catch (e) { b.disabled = false; alertInline(e.message); }
  };
  for (const b of document.querySelectorAll("[data-branch]")) b.onclick = async () => {
    try { await post(`/api/requests/${state.current}/undo`, { to: +b.dataset.branch }); state.selectedSeq = null; setTimeout(refresh, 300); }
    catch (e) { alertInline(e.message); }
  };
}

async function act(kind, btn) {
  const rid = state.current;
  try {
    if (kind === "reject" && !btn.classList.contains("armed")) {  // two-step confirm, no browser dialog
      btn.classList.add("armed"); btn.textContent = `${TAP} again to reject`; setTimeout(() => render(), 4000); return;
    }
    if (kind === "accept" || kind === "reject") await post(`/api/requests/${rid}/decision`, { decision: kind });
    else if (kind === "adjust") {
      const fb = $("#feedback").value.trim();
      if (!fb) { $("#feedback").focus(); return; }
      await post(`/api/requests/${rid}/decision`, { decision: "adjust", feedback: fb });
      delete state.drafts[draftKey()];
    } else if (kind === "redo") await post(`/api/requests/${rid}/redo`, {});
    else if (kind === "model") await post(`/api/requests/${rid}/model`, { model: $("#genModel").value });
    else if (kind === "recover") {
      if (!btn.classList.contains("armed")) { btn.classList.add("armed"); btn.textContent = `${TAP} again to recover`; setTimeout(() => render(), 4000); return; }
      await post(`/api/requests/${rid}/recover`, {});
    }
    else if (kind === "views") await post(`/api/requests/${rid}/views`, { from_seq: state.view.summary.current_seq });
    else if (kind === "undo") await post(`/api/requests/${rid}/undo`, { to: +$("#undoTo").value });
    else if (kind === "pose3d") return openEditor();
    else if (kind === "scene3d") return openSceneEditorFor();
    else if (kind === "areaedit") {
      const l = state.view.logs.find((x) => x.seq === state.view.summary.current_seq);
      const img = l.step === "identity"
        ? (l.artifacts.find((a) => a.role === "identity_ref" && a.crop !== "face") || l.artifacts.find((a) => a.role === "identity_ref"))
        : l.artifacts.find((a) => a.role === "candidate" || a.role === "identity_view");
      if (!img) return alertInline("No image to edit in this attempt.");
      const { openAreaEditor } = await import("/inpaint.js");
      clearTimeout(state.timer);
      return openAreaEditor({ imageUrl: img.url, title: `Edit an area of #${l.seq} ${STEP_LABEL[l.step]}`,
        models: state.view.generate_models, model: attemptModel(l),
        onSubmit: async (m) => { await post(`/api/requests/${rid}/inpaint`, { from_seq: l.seq, ...m }); },
        onClose: () => setTimeout(refresh, 300) });
    }
    else if (kind === "useasset") {
      const l = state.view.logs.find((x) => x.seq === state.view.summary.current_seq), akind = l.step === "identity" ? "identity" : "pose";
      return openLibrary({ kind: akind, mode: "pick", filter: l.step === "scene" ? (a) => a.pose_kind === "scene" : null,
        onPick: async (a) => { try { await post(`/api/requests/${rid}/use_asset`, { kind: akind, id: a.id, from_seq: l.seq }); setTimeout(refresh, 300); } catch (e) { alertInline(e.message); } } });
    }
    setTimeout(refresh, 300);
  } catch (e) { alertInline(e.message); }
}
async function openEditor() {
  const rid = state.current, l = state.view.logs.find((x) => x.seq === state.view.summary.current_seq);
  const poseArt = l.artifacts.find((a) => a.role === "pose"), p3Art = l.artifacts.find((a) => a.role === "pose3d");
  const poseJson = (await api(`${poseArt.url}/json`)).pose;
  const pose3d = p3Art ? (await api(`${p3Art.url}/json`)).pose3d : null;
  const { openPoseEditor } = await import("/pose3d.js");
  clearTimeout(state.timer);  // no polling under the editor
  openPoseEditor({
    pose: poseJson, pose3d, title: `Edit pose #${l.seq} in 3D`,
    onSave: async (out) => { await post(`/api/requests/${rid}/pose_edit`, { pose: out.pose, pose3d: out.pose3d, from_seq: l.seq,
                                                                        depth_png_b64: out.depth_png_b64 }); },
    onClose: () => setTimeout(refresh, 300),
  });
}

async function openSceneEditorFor() {
  const rid = state.current, l = state.view.logs.find((x) => x.seq === state.view.summary.current_seq);
  const sc = l.artifacts.find((a) => a.role === "scene");
  const scene = (await api(`${sc.url}/json`)).scene;
  const { openSceneEditor } = await import("/body3d.js");
  clearTimeout(state.timer);
  openSceneEditor({
    width: l.inputs.width || 896, height: l.inputs.height || 1152, scene, title: `Edit scene #${l.seq} in 3D`,
    onSave: async (out) => { await post(`/api/requests/${rid}/scene_edit`, { scene: out.scene, from_seq: l.seq }); },
    onClose: () => setTimeout(refresh, 300),
  });
}

// ---------- 3D scene render jobs ----------
// The scene step renders in this page (ff/scene_jobs.py): poll for jobs, render with a hidden editor, post back.
let sceneJobBusy = false;
async function pollSceneJobs() {
  if (sceneJobBusy) return;
  sceneJobBusy = true;
  try {
    const r = await fetch("/api/scene/jobs/next");
    if (r.status !== 200) return;
    const { id, spec } = await r.json();
    let body;
    try {
      const { renderSceneJob } = await import("/body3d.js");
      body = { result: await renderSceneJob(spec) };
    } catch (e) { body = { error: e.message || String(e) }; }
    await post(`/api/scene/jobs/${id}`, body).catch(() => {});
  } catch { /* server restarting: try again next tick */ }
  finally { sceneJobBusy = false; }
}
setInterval(pollSceneJobs, 1500);

function openLightbox(url) {
  const lb = document.createElement("div"); lb.className = "lightbox"; lb.innerHTML = `<img src="${url}"><button class="btn small lb-close">✕</button>`;
  lb.onclick = (e) => { if (!COARSE || e.target !== $("img", lb)) lb.remove(); };   // phones: tapping the image (to zoom) keeps it open
  document.body.appendChild(lb);
}

function alertInline(msg) {
  const d = document.createElement("div"); d.className = "card error"; d.textContent = msg;
  $("#main").prepend(d); setTimeout(() => d.remove(), 8000);
}

// ---------- new request ----------
// image model for the whole request (the last choice is remembered on this device)
async function fillModels() {
  const sel = $("#newModel");
  if (!sel.options.length) {
    try {
      const m = await api("/api/models");
      sel.innerHTML = Object.entries(m.models).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
      sel.value = m.default;
    } catch { return; }
  }
  const last = localStorage.getItem("ff.imageModel");
  if (last && [...sel.options].some((o) => o.value === last)) sel.value = last;
}
$("#newModel").onchange = (e) => localStorage.setItem("ff.imageModel", e.target.value);
$("#newBtn").onclick = async () => { setCategory(state.filter || F("category").value || "identity"); $("#newModal").classList.remove("hidden"); await fillModels(); };
$("#newCancel").onclick = () => $("#newModal").classList.add("hidden");
$("#newForm").onsubmit = async (ev) => {
  ev.preventDefault();
  $("#newError").textContent = "";
  const fd = new FormData(ev.target);
  try {
    const r = await api("/api/requests", { method: "POST", body: fd });
    const cat = F("category").value;
    ev.target.reset(); ["identity", "pose", "image"].forEach(clearSlot); setCategory(cat); fillModels();
    $("#newModal").classList.add("hidden");
    await openRequest(r.id);
  } catch (e) { $("#newError").textContent = e.message; }
};

pollHealth(); setInterval(pollHealth, 10000);
loadList().then(() => { const id = location.hash.slice(1); if (id) openRequest(id); });
// back/forward and pasted links: the hash names the request
window.addEventListener("hashchange", () => { const id = location.hash.slice(1); if (id && id !== state.current) openRequest(id); else if (!id && state.current) closeRequest(); });
window.addEventListener("popstate", () => { if (!location.hash.slice(1) && state.current) closeRequest(); });
