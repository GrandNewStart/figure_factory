// Area editor: paint (or box) the part of an image to change, describe the change. The mask is exported at the
// image's own size (white = change) and sent with the instruction; the step changes only that area (inpainting).
export function openAreaEditor({ imageUrl, title = "Edit an area", onSubmit, onClose, models = null, model = "turbo" }) {
  const root = document.createElement("div");
  root.className = "modal area-edit";
  root.innerHTML = `
    <div class="area-wrap">
      <div class="area-view"><canvas></canvas><div class="area-loading">Loading image…</div></div>
      <div class="area-panel">
        <h2>${title}</h2>
        <div class="hint">Paint over the part to change (red). Only that area is changed; everything else stays exactly
          as it is. Paint a little beyond the edges of the thing you want to change.
          <span class="touch-only">Pinch with two fingers to zoom in and move around; one finger paints.</span></div>
        <div class="row">
          <button class="btn small primary" data-tool="brush">Brush</button>
          <button class="btn small" data-tool="erase">Eraser</button>
          <button class="btn small" data-tool="rect">Rectangle</button>
        </div>
        <label class="slider"><span>brush size</span><input type="range" min="4" max="240" value="48" data-size><output></output></label>
        <div class="row"><button class="btn small" data-act="undo">Undo</button><button class="btn small" data-act="clear">Clear</button><button class="btn small" data-act="fit">Fit view</button></div>
        <label>What should it become?
          <textarea data-instr rows="3" placeholder="e.g. 'make the jacket dark green', 'replace the sneakers with black boots', 'a natural hand with five fingers'"></textarea>
        </label>
        <label class="hint"><input type="checkbox" data-regen> Regenerate the area from scratch: better when the shape
          changes (e.g. sneakers → boots); the default edit blends small changes and additions better.</label>
        ${models ? `<label class="slider area-model"><span>model</span><select data-model>${Object.entries(models).map(([k, v]) =>
          `<option value="${k}" ${k === model ? "selected" : ""}>${v.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</option>`).join("")}</select></label>
        <div class="hint" data-model-note></div>` : ""}
        <div class="row end" style="margin-top:auto">
          <button class="btn" data-act="cancel">Cancel</button>
          <button class="btn primary" data-act="submit">Edit this area</button>
        </div>
        <div class="error" data-err></div>
      </div>
    </div>`;
  document.body.appendChild(root);
  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const view = $("canvas"), ctx = view.getContext("2d"), err = $("[data-err]");
  const img = new Image();
  const mask = document.createElement("canvas"), mctx = mask.getContext("2d");   // image size, white strokes
  // the canvas holds the image at its own size (sharp when zoomed); CSS shows it at `scale`, times the pinch `zoom`
  let tool = "brush", size = 48, drawing = false, last = null, rectStart = null, scale = 1;
  let zoom = 1, tx = 0, ty = 0, gesture = null;
  const pointers = new Map();
  const undo = [];

  const sizeIn = $("[data-size]");
  const syncSize = () => { size = +sizeIn.value; sizeIn.nextElementSibling.textContent = `${size} px`; };
  sizeIn.oninput = syncSize; syncSize();
  $$("[data-tool]").forEach((b) => b.onclick = () => {
    tool = b.dataset.tool; $$("[data-tool]").forEach((x) => x.classList.toggle("primary", x === b));
  });

  function redraw(preview = null) {
    ctx.clearRect(0, 0, view.width, view.height);
    ctx.drawImage(img, 0, 0);
    const tint = document.createElement("canvas"); tint.width = mask.width; tint.height = mask.height;
    const t = tint.getContext("2d");
    t.drawImage(mask, 0, 0); t.globalCompositeOperation = "source-in"; t.fillStyle = "rgba(230,40,40,0.5)";
    t.fillRect(0, 0, tint.width, tint.height);
    ctx.drawImage(tint, 0, 0);
    if (preview) { ctx.strokeStyle = "#ff5050"; ctx.lineWidth = 2 / (scale * zoom); ctx.strokeRect(...preview); }
  }
  const toImg = (e) => {   // screen -> image pixels (the bounding box already includes the zoom/pan transform)
    const r = view.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width * view.width, (e.clientY - r.top) / r.height * view.height];
  };
  const applyView = () => {
    const W = view.clientWidth, H = view.clientHeight;   // keep the image covering the frame
    tx = Math.min(0, Math.max(W - W * zoom, tx)); ty = Math.min(0, Math.max(H - H * zoom, ty));
    view.style.transform = `translate(${tx}px, ${ty}px) scale(${zoom})`;
  };
  function stroke(a, b) {
    mctx.globalCompositeOperation = tool === "erase" ? "destination-out" : "source-over";
    mctx.strokeStyle = "#fff"; mctx.lineCap = "round"; mctx.lineJoin = "round"; mctx.lineWidth = size / zoom;   // same size on screen at any zoom
    mctx.beginPath(); mctx.moveTo(...a); mctx.lineTo(...b); mctx.stroke();
  }
  const pushUndo = () => { undo.push(mctx.getImageData(0, 0, mask.width, mask.height)); if (undo.length > 25) undo.shift(); };

  const frame = $(".area-view");
  const startGesture = () => {   // two fingers: pinch-zoom and pan; a stroke the first finger began is undone
    if (drawing) { drawing = false; rectStart = null; const snap = undo.pop(); if (snap) mctx.putImageData(snap, 0, 0); redraw(); }
    const [a, b] = [...pointers.values()], fr = frame.getBoundingClientRect();
    const mx = (a.x + b.x) / 2 - fr.left, my = (a.y + b.y) / 2 - fr.top;
    gesture = { d0: Math.hypot(a.x - b.x, a.y - b.y) || 1, z0: zoom, cx: (mx - tx) / zoom, cy: (my - ty) / zoom };
  };
  view.addEventListener("pointerdown", (e) => {
    view.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 2) return startGesture();
    if (pointers.size > 2 || gesture) return;
    pushUndo(); drawing = true;
    const p = toImg(e);
    if (tool === "rect") rectStart = p; else { last = p; stroke(p, p); redraw(); }
  });
  view.addEventListener("pointermove", (e) => {
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (gesture && pointers.size >= 2) {
      const [a, b] = [...pointers.values()], fr = frame.getBoundingClientRect();
      const mx = (a.x + b.x) / 2 - fr.left, my = (a.y + b.y) / 2 - fr.top;
      zoom = Math.min(8, Math.max(1, gesture.z0 * Math.hypot(a.x - b.x, a.y - b.y) / gesture.d0));
      tx = mx - gesture.cx * zoom; ty = my - gesture.cy * zoom; applyView();
      return;
    }
    if (!drawing) return;
    const p = toImg(e);
    if (tool === "rect") { redraw([Math.min(rectStart[0], p[0]), Math.min(rectStart[1], p[1]), Math.abs(p[0] - rectStart[0]), Math.abs(p[1] - rectStart[1])]); return; }
    stroke(last, p); last = p; redraw();
  });
  const lift = (e) => {
    pointers.delete(e.pointerId);
    if (gesture) { if (!pointers.size) gesture = null; return true; }
    return false;
  };
  view.addEventListener("pointercancel", (e) => { lift(e); if (drawing) { drawing = false; rectStart = null; redraw(); } });
  // a wheel / trackpad pinch zooms on desktop too
  view.addEventListener("wheel", (e) => {
    e.preventDefault();
    const fr = frame.getBoundingClientRect(), mx = e.clientX - fr.left, my = e.clientY - fr.top;
    const cx = (mx - tx) / zoom, cy = (my - ty) / zoom;
    zoom = Math.min(8, Math.max(1, zoom * Math.exp(-e.deltaY * 0.002)));
    tx = mx - cx * zoom; ty = my - cy * zoom; applyView();
  }, { passive: false });
  view.addEventListener("pointerup", (e) => {
    if (lift(e)) return;
    if (!drawing) return; drawing = false;
    if (tool === "rect" && rectStart) {
      const p = toImg(e);
      mctx.globalCompositeOperation = "source-over"; mctx.fillStyle = "#fff";
      mctx.fillRect(Math.min(rectStart[0], p[0]), Math.min(rectStart[1], p[1]), Math.abs(p[0] - rectStart[0]), Math.abs(p[1] - rectStart[1]));
      rectStart = null;
    }
    redraw();
  });
  $('[data-act="undo"]').onclick = () => { const s = undo.pop(); if (s) { mctx.putImageData(s, 0, 0); redraw(); } };
  $('[data-act="fit"]').onclick = () => { zoom = 1; tx = ty = 0; applyView(); };
  $('[data-act="clear"]').onclick = () => { pushUndo(); mctx.clearRect(0, 0, mask.width, mask.height); redraw(); };

  function exportMask() {
    const out = document.createElement("canvas"); out.width = mask.width; out.height = mask.height;
    const o = out.getContext("2d"); o.fillStyle = "#000"; o.fillRect(0, 0, out.width, out.height); o.drawImage(mask, 0, 0);
    const data = mctx.getImageData(0, 0, mask.width, mask.height).data;
    let painted = 0; for (let i = 3; i < data.length; i += 4 * 16) if (data[i] > 0) painted++;
    return { png: out.toDataURL("image/png").split(",")[1], painted };
  }
  const close = () => { root.remove(); onClose?.(); };
  $('[data-act="cancel"]').onclick = close;
  $('[data-act="submit"]').onclick = async () => {
    const instruction = $("[data-instr]").value.trim();
    const m = exportMask();
    if (!m.painted) { err.textContent = "Paint the area to change first."; return; }
    if (!instruction) { err.textContent = "Describe what the area should become."; $("[data-instr]").focus(); return; }
    const btn = $('[data-act="submit"]');
    const method = $("[data-regen]").checked ? "inpaint" : "edit", chosen = $("[data-model]")?.value;
    if (chosen === "flux2" && method === "inpaint") {
      err.textContent = "FLUX.2 can't regenerate an area from scratch (that uses Qwen-Image's ControlNet). Untick the box or pick a Qwen model.";
      return;
    }
    btn.disabled = true; btn.textContent = "Sending…";
    try { await onSubmit({ mask_png_b64: m.png, instruction, method, ...(chosen ? { model: chosen } : {}) }); close(); }
    catch (e) { err.textContent = e.message; btn.disabled = false; btn.textContent = "Edit this area"; }
  };

  img.onload = () => {
    mask.width = img.naturalWidth; mask.height = img.naturalHeight;
    const narrow = window.innerWidth <= 760;   // phone: the panel goes under the image
    const maxW = narrow ? window.innerWidth - 24 : window.innerWidth - 440, maxH = window.innerHeight * (narrow ? 0.6 : 0.88);
    scale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1.5);
    view.width = img.naturalWidth; view.height = img.naturalHeight;
    const cw = Math.round(img.naturalWidth * scale), ch = Math.round(img.naturalHeight * scale);
    view.style.width = `${cw}px`; view.style.height = `${ch}px`;
    frame.style.width = `${cw}px`; frame.style.height = `${ch}px`;
    $(".area-loading").remove(); redraw();
  };
  img.onerror = () => { $(".area-loading").textContent = "Could not load the image."; };
  img.src = imageUrl;
  return { close, exportMask, get mask() { return mask; } };
}
