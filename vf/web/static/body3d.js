// 3D scene editor (three.js): pose a realistic SMPL-X body (fingers included), set its shape, frame it with a
// camera, and export exact conditioning for generation: an OpenPose-format skeleton (body, hands, face, feet)
// projected from the mesh, depth / normal / silhouette maps, a shaded render, per-part visibility from ray
// casts against the posed mesh, and a scene JSON that re-creates everything.
//
// Body: the skinned SMPL-X glTF from /api/body/model (built on the workstation from the owner's licensed
// files). The rest pose is a T-pose with identity joint rotations, so a joint's local quaternion IS its
// SMPL-X axis-angle rotation. Shape: the 10 betas are morph targets; joint positions follow the shape through
// the per-beta joint offsets in /api/body/meta, and the bind matrices are updated to match.
//
// Interaction (same patterns as pose3d.js): hover shows the part; drag an arm/leg part to swing it, drag a
// hand or foot to pull it (two-bone IK, the elbow/knee bends); click a part for rotation rings on its joint.
import * as THREE from "three";
import { OrbitControls } from "/vendor/three/controls/OrbitControls.js";
import { TransformControls } from "/vendor/three/controls/TransformControls.js";
import { GLTFLoader } from "/vendor/three/loaders/GLTFLoader.js";

const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const SIDES = ["left", "right"];
// OpenPose-18 body keypoints from SMPL-X: joints, surface vertices (nose/eyes/ears) or the shoulder midpoint
// (OpenPose's neck). Hips: COCO hip points sit higher and wider than SMPL-X hip joints, see HIP_SHIFT.
const OP_BODY = [{ v: "nose" }, { mid: ["right_shoulder", "left_shoulder"] }, { j: "right_shoulder" }, { j: "right_elbow" },
  { j: "right_wrist" }, { j: "left_shoulder" }, { j: "left_elbow" }, { j: "left_wrist" }, { j: "right_hip", hip: 1 },
  { j: "right_knee" }, { j: "right_ankle" }, { j: "left_hip", hip: 1 }, { j: "left_knee" }, { j: "left_ankle" },
  { v: "reye" }, { v: "leye" }, { v: "rear" }, { v: "lear" }];
const HIP_SHIFT = { up: 0.05, out: 0.045 };   // metres in the pelvis frame (calibrated against DWPose, see docs)
const FACE_POINTS = new Set([0, 14, 15, 16, 17]);
// COCO-WholeBody feet order: left big toe, small toe, heel, then right
const OP_FEET = ["LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel"];
const LIMBS = [[1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13],
  [1, 0], [0, 14], [14, 16], [0, 15], [15, 17]];
const LIMB_RGB = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0],
  [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255],
  [255, 0, 255], [255, 0, 170]];
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]];

// Hands: per-finger curl (0 flat .. 1 fully bent) and one spread value. Angles (degrees) at curl 1 for the
// three joints of each finger, and per-finger spread at spread 1 (positive = toward the thumb side).
const CURL_DEG = { thumb: [25, 40, 55], index: [80, 95, 65], middle: [80, 95, 65], ring: [80, 95, 65], pinky: [80, 95, 65] };
const SPREAD_DEG = { thumb: 25, index: 10, middle: 1, ring: -8, pinky: -18 };
const HAND_PRESETS = {
  open: { curl: [0, 0, 0, 0, 0], spread: 0.6 },
  relaxed: { curl: [0.15, 0.2, 0.28, 0.33, 0.38], spread: 0.15 },
  fist: { curl: [0.9, 1, 1, 1, 1], spread: 0 },
  point: { curl: [0.8, 0, 1, 1, 1], spread: 0 },
  grip: { curl: [0.5, 0.55, 0.6, 0.62, 0.65], spread: 0 },
  pinch: { curl: [0.6, 0.55, 0.3, 0.3, 0.3], spread: 0.1 },
  "thumbs up": { curl: [0, 1, 1, 1, 1], spread: 0 },
};
const SKIN = new THREE.Color(0xd2a487), RIGHT_TINT = new THREE.Color(0xe8743a), LEFT_TINT = new THREE.Color(0x5f8ee0),
  HOVER = new THREE.Color(0xffffff), SELECT = new THREE.Color(0x4f8cff);
const RENDER_BG = 0xc5c8cd;   // shaded render background: plain mid grey

const PART = { pelvis: "hips", left_hip: "thigh", right_hip: "thigh", left_knee: "shin", right_knee: "shin",
  left_ankle: "foot", right_ankle: "foot", left_foot: "toes", right_foot: "toes", spine1: "lower back", spine2: "mid back",
  spine3: "chest", neck: "neck", head: "head", jaw: "jaw", left_collar: "collarbone", right_collar: "collarbone",
  left_shoulder: "upper arm", right_shoulder: "upper arm", left_elbow: "forearm", right_elbow: "forearm",
  left_wrist: "hand", right_wrist: "hand", left_eye_smplhf: "eye", right_eye_smplhf: "eye" };
const RING_DOES = { pelvis: "turns or tilts the whole body", hip: "moves the thigh", knee: "bends the knee",
  ankle: "turns the foot", foot: "bends the toes", spine1: "bends the lower back", spine2: "bends the mid back",
  spine3: "bends the chest", neck: "tilts the neck", head: "turns the head", jaw: "opens the jaw",
  collar: "raises or drops the shoulder", shoulder: "moves the upper arm", elbow: "bends the elbow",
  wrist: "turns the hand", finger: "bends this finger joint", eye: "turns the eye" };
const NO_DRAG = new Set(["pelvis", "spine1", "spine2", "spine3", "left_collar", "right_collar", "jaw",
  "left_eye_smplhf", "right_eye_smplhf"]);
const IK = { left_wrist: ["left_shoulder", "left_elbow", "left_wrist"], right_wrist: ["right_shoulder", "right_elbow", "right_wrist"],
  left_ankle: ["left_hip", "left_knee", "left_ankle"], right_ankle: ["right_hip", "right_knee", "right_ankle"],
  left_foot: ["left_hip", "left_knee", "left_ankle"], right_foot: ["right_hip", "right_knee", "right_ankle"] };
const NEXT = { left_shoulder: "left_elbow", right_shoulder: "right_elbow", left_elbow: "left_wrist", right_elbow: "right_wrist",
  left_hip: "left_knee", right_hip: "right_knee", left_knee: "left_ankle", right_knee: "right_ankle", neck: "head" };
for (const s of SIDES) for (const f of FINGERS) {
  NEXT[`${s}_${f}1`] = `${s}_${f}2`; NEXT[`${s}_${f}2`] = `${s}_${f}3`;
  for (const k of [1, 2, 3]) IK[`${s}_${f}${k}`] = IK[`${s}_wrist`];   // fingers are too small to aim: dragging one pulls the hand
}

// ---- pose-edit operations (from the local LLM, the editor's text box, or a script) -------------------------
// Axes are for the person's LEFT side in the rest frame (+x = the person's left, +y up, +z forward); a right-side
// joint uses the mirrored axis (x, -y, -z). A motion rotates the joint about the axis fixed in its parent's
// frame, so "raise_front" always means forward relative to the torso. Hinges (elbow, knee, jaw) keep only their
// hinge rotation and are clamped to their range.
const TRUNK = { bend_forward: [1, 0, 0], bend_side: [0, 0, -1], turn: [0, 1, 0] };
const MOTIONS = {
  body: { joints: ["pelvis"], turn: [0, 1, 0], lean_forward: [1, 0, 0], lean_side: [0, 0, -1] },
  spine: { joints: ["spine1", "spine2"], ...TRUNK },
  chest: { joints: ["spine3"], ...TRUNK },
  neck: { joints: ["neck"], nod: [1, 0, 0], tilt: [0, 0, -1], turn: [0, 1, 0] },
  head: { joints: ["head"], nod: [1, 0, 0], tilt: [0, 0, -1], turn: [0, 1, 0] },
  jaw: { joints: ["jaw"], open: { axis: [1, 0, 0], hinge: [0, 30] } },
  collar: { joints: ["{s}_collar"], shrug: [0, 0, 1] },
  shoulder: { joints: ["{s}_shoulder"], raise_side: [0, 0, 1], raise_front: [-1, 0, 0], twist: { axis: [1, 0, 0], local: true } },
  elbow: { joints: ["{s}_elbow"], bend: { axis: [0, -1, 0], hinge: [0, 150] } },
  wrist: { joints: ["{s}_wrist"], bend: [0, 0, -1], side: [0, -1, 0], twist: { axis: [1, 0, 0], local: true } },
  hip: { joints: ["{s}_hip"], raise_front: [-1, 0, 0], raise_side: [0, 0, 1], twist: [0, 1, 0] },
  knee: { joints: ["{s}_knee"], bend: { axis: [1, 0, 0], hinge: [0, 150] } },
  ankle: { joints: ["{s}_ankle"], point: [1, 0, 0], turn: [0, 1, 0] },
};
// what a joint is reset to by "set" (everything else: no rotation). Shoulders: the arm hanging, slightly out.
const NEUTRAL_DEG = { left_shoulder: [[0, 0, 1], -80], right_shoulder: [[0, 0, 1], 80] };
const JOINT_ALIASES = { pelvis: "body", hips: "body", whole_body: "body", torso: "spine", waist: "spine", back: "spine",
  lower_back: "spine", upper_body: "chest", upper_back: "chest", arm: "shoulder", upper_arm: "shoulder", forearm: "elbow",
  hand: "wrist", leg: "hip", thigh: "hip", shin: "knee", lower_leg: "knee", foot: "ankle", mouth: "jaw", shoulder_blade: "collar" };
const MOTION_ALIASES = { raise: "raise_side", abduct: "raise_side", lift_side: "raise_side", forward: "raise_front",
  flex: "bend", lift: "raise_front", raise_forward: "raise_front", rotate: "turn", lean: "lean_forward",
  bend_forward: "bend_forward", tilt_side: "tilt", shrug_up: "shrug" };

// Limb aiming ("arm" / "leg" operations): each segment points in a direction given in words, relative to the
// torso (arms) or the hips (legs). The shoulder/hip turns the upper segment onto its direction AND twists so
// the elbow/knee hinge bends the lower segment onto its direction (elbows bend forward from the rest pose,
// knees backward), so the joint never bends sideways.
const LIMBS_AIM = {
  arm: { root: "shoulder", mid: "elbow", end: "wrist", frame: "spine3", hinge: [0, -1, 0], max: 150 },
  leg: { root: "hip", mid: "knee", end: "ankle", frame: "pelvis", hinge: [1, 0, 0], max: 150 },
};
const DIR_WORDS = { up: [0, 1, 0], upward: [0, 1, 0], down: [0, -1, 0], downward: [0, -1, 0], forward: [0, 0, 1],
  front: [0, 0, 1], ahead: [0, 0, 1], back: [0, 0, -1], backward: [0, 0, -1], behind: [0, 0, -1],
  out: "out", outward: "out", side: "out", sideways: "out", in: "in", inward: "in", across: "in",
  left: [1, 0, 0], right: [-1, 0, 0] };
function dirFromWords(words, side) {
  if (Array.isArray(words) && words.length === 3) return new THREE.Vector3(...words.map(Number)).normalize();
  const v = new THREE.Vector3();
  for (const w of String(words || "").toLowerCase().split(/[^a-z]+/)) {
    const d = DIR_WORDS[w];
    if (d === "out") v.x += side === "left" ? 1 : -1;
    else if (d === "in") v.x += side === "left" ? -1 : 1;
    else if (d) v.add(new THREE.Vector3(...d));
  }
  return v.lengthSq() > 1e-6 ? v.normalize() : null;
}

const ringKey = (n) => n.startsWith("left_") || n.startsWith("right_")
  ? (FINGERS.some((f) => n.includes(f)) ? "finger" : n.replace(/^(left|right)_/, "").replace("_smplhf", ""))
  : n;
const sideOf = (n) => n.startsWith("left_") ? "left" : n.startsWith("right_") ? "right" : null;
function partName(n) {
  const s = sideOf(n);
  const f = FINGERS.find((x) => n.includes(x));
  if (f) return `${s} ${f} ${f === "thumb" ? "" : "finger "}(${["base", "middle", "tip"][+n.slice(-1) - 1]})`;
  return `${s ? s + " " : ""}${PART[n] || n}`;
}
const deg = (d) => (d * Math.PI) / 180;
const V3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);

// ---- assets ---------------------------------------------------------------------------------------------------
const assetCache = {};
function fetchBody(gender) {
  assetCache[gender] ??= (async () => {
    const get = async (kind) => {
      const r = await fetch(`/api/body/${kind}?gender=${gender}`);
      if (!r.ok) throw new Error(`body ${kind}: ${(await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`}`);
      return kind === "model" ? r.arrayBuffer() : r.json();
    };
    const [glb, meta] = await Promise.all([get("model"), get("meta")]);
    return { glb, meta };
  })().catch((e) => { delete assetCache[gender]; throw e; });
  return assetCache[gender];
}

/** One loaded SMPL-X body: mesh, bones, shape, and a CPU copy of the posed vertices (picking, visibility). */
class Body {
  constructor(gltf, meta) {
    this.meta = meta;
    this.root = gltf.scene;
    this.root.traverse((o) => { if (o.isSkinnedMesh) this.mesh = o; });
    const m = this.mesh, g = m.geometry;
    m.frustumCulled = false;
    this.bones = m.skeleton.bones;
    this.idx = Object.fromEntries(meta.joint_names.map((n, i) => [n, i]));
    this.bone = (n) => this.bones[this.idx[n]];
    this.V = g.attributes.position.count;
    this.base = g.attributes.position.array;
    this.morphs = g.morphAttributes.position.map((a) => a.array);
    this.relative = g.morphTargetsRelative;
    this.si = g.attributes.skinIndex.array; this.sw = g.attributes.skinWeight.array;
    this.dom = new Uint8Array(this.V);
    for (let i = 0; i < this.V; i++) {
      let best = 0;
      for (let k = 1; k < 4; k++) if (this.sw[i * 4 + k] > this.sw[i * 4 + best]) best = k;
      this.dom[i] = this.si[i * 4 + best];
    }
    this.colors = new Float32Array(this.V * 3);
    g.setAttribute("color", new THREE.BufferAttribute(this.colors, 3));
    this.shaped = new Float32Array(this.base.length);
    this.posed = new Float32Array(this.base.length);
    this.pickGeo = new THREE.BufferGeometry();
    this.pickGeo.setAttribute("position", new THREE.BufferAttribute(this.posed, 3));
    this.pickGeo.setIndex(g.index);
    this.pick = new THREE.Mesh(this.pickGeo, new THREE.MeshBasicMaterial());
    this.tris = g.index.array;
    this.betas = new Array(meta.num_betas).fill(0);
    this.transl = [0, 0, 0];
    this.J = meta.joints_rest.map((p) => p.slice());
    let top = 0, bot = 0;
    for (let i = 0; i < this.V; i++) {
      if (this.base[i * 3 + 1] > this.base[top * 3 + 1]) top = i;
      if (this.base[i * 3 + 1] < this.base[bot * 3 + 1]) bot = i;
    }
    this.topV = top; this.botV = bot;
    this.handAxes = this.computeHandAxes();
    this.setBetas(this.betas);
  }
  restPoint(i) { return new THREE.Vector3(this.shaped[i * 3], this.shaped[i * 3 + 1], this.shaped[i * 3 + 2]); }
  setBetas(betas) {
    this.betas = betas.slice();
    const B = this.betas, n = this.base.length;
    this.shaped.set(this.base);
    B.forEach((b, k) => {
      if (!b) return;
      const d = this.morphs[k];
      for (let i = 0; i < n; i++) this.shaped[i] += b * d[i];
    });
    this.mesh.morphTargetInfluences.splice(0, B.length, ...B);
    const sd = this.meta.joint_shapedirs, par = this.meta.parents;
    this.J = this.meta.joints_rest.map((p, j) => p.map((x, c) => x + B.reduce((s, b, k) => s + b * sd[j][c][k], 0)));
    this.bones.forEach((bn, j) => {
      const p = this.J[j], q = par[j] >= 0 ? this.J[par[j]] : [-this.transl[0], -this.transl[1], -this.transl[2]];
      bn.position.set(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
      this.mesh.skeleton.boneInverses[j].makeTranslation(-p[0], -p[1], -p[2]);
    });
    this.dirty = true;
  }
  setTransl(t) { this.transl = t.slice(); const p = this.J[0]; this.bones[0].position.set(p[0] + t[0], p[1] + t[1], p[2] + t[2]); this.dirty = true; }
  syncTranslFromRoot() { const p = this.bones[0].position, j = this.J[0]; this.transl = [p.x - j[0], p.y - j[1], p.z - j[2]]; }
  stature() { return this.shaped[this.topV * 3 + 1] - this.shaped[this.botV * 3 + 1]; }
  /** CPU skinning into this.posed (world space); also refreshes the picking mesh. */
  update() {
    if (!this.dirty) return;
    this.root.updateMatrixWorld(true);
    const m = this.mesh, nb = this.bones.length, M = new Float32Array(nb * 16), t = new THREE.Matrix4();
    const pre = new THREE.Matrix4().multiplyMatrices(m.matrixWorld, m.bindMatrixInverse);
    for (let b = 0; b < nb; b++) {
      t.multiplyMatrices(this.bones[b].matrixWorld, m.skeleton.boneInverses[b]).premultiply(pre).multiply(m.bindMatrix);
      M.set(t.elements, b * 16);
    }
    const S = this.shaped, P = this.posed, si = this.si, sw = this.sw;
    for (let i = 0; i < this.V; i++) {
      const x = S[i * 3], y = S[i * 3 + 1], z = S[i * 3 + 2];
      let ox = 0, oy = 0, oz = 0;
      for (let k = 0; k < 4; k++) {
        const w = sw[i * 4 + k]; if (!w) continue;
        const e = si[i * 4 + k] * 16;
        ox += w * (M[e] * x + M[e + 4] * y + M[e + 8] * z + M[e + 12]);
        oy += w * (M[e + 1] * x + M[e + 5] * y + M[e + 9] * z + M[e + 13]);
        oz += w * (M[e + 2] * x + M[e + 6] * y + M[e + 10] * z + M[e + 14]);
      }
      P[i * 3] = ox; P[i * 3 + 1] = oy; P[i * 3 + 2] = oz;
    }
    this.pickGeo.attributes.position.needsUpdate = true;
    this.pickGeo.computeBoundingSphere();
    this.pickGeo.computeBoundingBox();
    this.dirty = false;
  }
  vertex(i) { this.update(); return new THREE.Vector3(this.posed[i * 3], this.posed[i * 3 + 1], this.posed[i * 3 + 2]); }
  kv(name) { return this.vertex(this.meta.keypoint_vertices[name]); }
  joint(n) { this.update(); return this.bone(n).getWorldPosition(new THREE.Vector3()); }
  faceLandmarks() {
    this.update();
    const { faces_idx, bary } = this.meta.face_landmarks;
    return faces_idx.map((f, k) => {
      const p = new THREE.Vector3();
      for (let c = 0; c < 3; c++) p.addScaledVector(this.vertex(this.tris[f * 3 + c]), bary[k][c]);
      return p;
    });
  }
  /** Rest-pose finger geometry -> curl and spread axes (in the rest frame = every joint's local frame). */
  computeHandAxes() {
    const J = (n) => V3(this.meta.joints_rest[this.idx[n]]);
    const tipV = (s, f) => V3(Array.from(this.base.slice(this.meta.keypoint_vertices[s[0] + f] * 3, this.meta.keypoint_vertices[s[0] + f] * 3 + 3)));
    const out = {};
    for (const s of SIDES) {
      const n = new THREE.Vector3(0, -1, 0);                                     // palm normal: T-pose palms face down
      const toThumb = J(`${s}_index1`).sub(J(`${s}_middle1`)).normalize();
      const palmTarget = J(`${s}_middle2`).add(n.clone().multiplyScalar(0.02)); // where the thumb tip curls to
      out[s] = {};
      for (const f of FINGERS) {
        const pts = [J(`${s}_${f}1`), J(`${s}_${f}2`), J(`${s}_${f}3`), tipV(s, f)];
        const curl = [0, 1, 2].map((k) => {
          const d = pts[k + 1].clone().sub(pts[k]).normalize();
          const toward = f === "thumb" ? palmTarget.clone().sub(pts[k]) : n;
          return d.clone().cross(toward).normalize();
        });
        const d0 = pts[1].clone().sub(pts[0]).normalize();
        const spread = n.clone();
        if (new THREE.Vector3().crossVectors(spread, d0).dot(toThumb) < 0) spread.negate();
        out[s][f] = { curl, spread };
      }
    }
    return out;
  }
  dispose() { this.pickGeo.dispose(); this.mesh.geometry.dispose(); }
}

const q2aa = (q) => {
  const w = Math.min(1, Math.max(-1, q.w)), a = 2 * Math.acos(w), s = Math.sqrt(1 - w * w);
  return s < 1e-8 ? [0, 0, 0] : [(q.x / s) * a, (q.y / s) * a, (q.z / s) * a];
};

// ---- editor ---------------------------------------------------------------------------------------------------
export async function openSceneEditor({ width = 896, height = 1152, scene: saved = null, title = "3D scene",
  saveLabel = "Use this scene", onSave, onClose, hidden = false } = {}) {
  const W = width, H = height, aspect = W / H;
  const root = document.createElement("div");
  root.className = "modal pose3d body3d";
  if (hidden) root.style.display = "none";   // render jobs: same code, no visible editor
  const slider = (label, attrs, val = "") => `<label class="slider"><span>${label}</span><input type="range" ${attrs}><output>${val}</output></label>`;
  root.innerHTML = `
    <div class="pose3d-wrap">
      <div class="pose3d-view"><canvas class="gl"></canvas><canvas class="ov"></canvas>
        <div class="pose3d-frame-label">camera frame = output image (${W}×${H})</div>
        <div class="touch-tools">
          <button class="btn small" data-tool="view" title="One finger orbits, two fingers zoom and pan">✋ View</button>
          <button class="btn small" data-tool="pose" title="Drag an arm or leg to swing it, a hand or foot to pull it">☝ Drag</button>
          <button class="btn small" data-tool="turn" title="Turn the selected joint: one finger tilts, two fingers twist">⟳ Rotate</button>
          <button class="btn small" data-act="undo2" title="Undo">↶</button>
        </div>
        <div class="touch-tip" data-tip></div>
        <div class="body3d-loading">Loading body…</div></div>
      <div class="pose3d-panel">
        <h2>${title}</h2>
        <div class="hint"><b>Drag an arm or leg</b> to swing it; <b>drag a hand, finger or foot</b> to pull it (the elbow or knee
          bends). <b>Click a part</b> for rotation rings on its joint: the hips turn the whole body, the chest bends the
          upper body, a finger bends that joint. Drag empty space to orbit, scroll to zoom, right-drag to pan.
          The view is the camera used for the image.</div>
        <div class="hint"><span class="swatch" style="background:#e8743a"></span> the person's right side
          <span class="swatch" style="background:#5f8ee0;margin-left:10px"></span> left side</div>
        <div class="sel">Selected: <b data-sel>none</b> <span class="hint" data-hover></span></div>
        <label class="slider joint-pick"><span>joint</span><select data-joint><option value="">tap a body part, or choose…</option></select></label>
        <div class="rot-pad off" data-rotpad>
          <div class="rot-title">Rotate the selected joint <span class="hint">(hold a button to keep turning)</span></div>
          <div class="rot-row"><span>twist</span><button class="btn small" data-rot="twist" data-dir="-1">⟲</button><button class="btn small" data-rot="twist" data-dir="1">⟳</button></div>
          <div class="rot-row"><span>turn</span><button class="btn small" data-rot="yaw" data-dir="-1">←</button><button class="btn small" data-rot="yaw" data-dir="1">→</button></div>
          <div class="rot-row"><span>tilt</span><button class="btn small" data-rot="pitch" data-dir="-1">↑</button><button class="btn small" data-rot="pitch" data-dir="1">↓</button></div>
          <div class="rot-row"><span>step</span><select data-rotstep><option value="2">2°</option><option value="5" selected>5°</option><option value="15">15°</option></select></div>
        </div>
        <div class="body3d-ask">
          <textarea data-ask rows="2" placeholder="Describe a change, e.g. 'raise the left arm higher, make a fist', 'sit cross-legged', 'view from the left, 85 mm'"></textarea>
          <div class="row"><button class="btn small" data-act="ask">Apply</button><button class="btn small primary" data-act="ask-use" ${hidden ? "" : `title="Apply the change, then use the scene (closes the editor)"`}>Apply &amp; use</button><span class="hint" data-ask-out></span></div>
          <div class="hint">“Apply” changes the body here so you can keep adjusting; nothing is sent until “${saveLabel}”. “Apply &amp; use” does both.</div>
        </div>
        <div class="row">
          <button class="btn small" data-mode="rotate">Rotate joint</button>
          <button class="btn small" data-mode="body">Move whole body</button>
          <button class="btn small" data-act="undo">Undo</button>
        </div>
        <div class="row">
          <button class="btn small" data-act="reset-joint">Reset joint</button>
          <button class="btn small" data-act="mirror">Copy to other side</button>
          <button class="btn small" data-act="reset-pose">Reset pose</button>
        </div>
        <details open><summary>Hands</summary>
          <div class="row"><select data-hand><option value="right">Right hand</option><option value="left">Left hand</option>
            <option value="both">Both hands</option></select></div>
          <div class="row">${Object.keys(HAND_PRESETS).map((p) => `<button class="btn small" data-preset="${p}">${p}</button>`).join("")}</div>
          ${FINGERS.map((f, i) => slider(f, `min="0" max="1" step="0.01" data-curl="${i}"`)).join("")}
          ${slider("spread", `min="-0.5" max="1" step="0.01" data-spread`)}
          <div class="hint">Sliders set the whole hand; to bend one finger joint, click it for rings.</div>
        </details>
        <details><summary>Body shape</summary>
          <div class="row"><select data-gender><option value="neutral">Neutral body</option><option value="female">Female body</option>
            <option value="male">Male body</option></select> <span class="hint" data-stature></span></div>
          ${slider("size", `min="-3" max="3" step="0.05" data-beta="0"`)}
          ${slider("weight", `min="-3" max="3" step="0.05" data-beta="1"`)}
          <details><summary class="hint">More shape values</summary>
            ${[2, 3, 4, 5, 6, 7, 8, 9].map((b) => slider(`shape ${b + 1}`, `min="-3" max="3" step="0.05" data-beta="${b}"`)).join("")}
          </details>
          <div class="row"><button class="btn small" data-act="floor">Put feet on the floor</button></div>
        </details>
        <details open><summary>Camera</summary>
          <div class="row">${["front", "left", "back", "right", "3/4", "top"].map((v) => `<button class="btn small" data-view="${v}">${v}</button>`).join("")}</div>
          <label class="hint"><input type="checkbox" data-ortho> Orthographic (no perspective)</label>
          ${slider("focal length", `min="24" max="135" step="1" data-focal`)}
          ${slider("camera height", `min="-0.5" max="3" step="0.01" data-camh`)}
          ${slider("roll", `min="-30" max="30" step="0.5" data-roll`)}
          <div class="row"><button class="btn small" data-act="frame">Frame the body</button><span class="hint" data-camtxt></span></div>
        </details>
        <label class="hint"><input type="checkbox" data-opt="sides" checked> Colour left / right sides</label>
        <label class="hint"><input type="checkbox" data-opt="skeleton"> Show the skeleton the image model receives</label>
        <div class="row end" style="margin-top:auto">
          <button class="btn" data-act="cancel">Cancel</button>
          <button class="btn primary" data-act="save">${saveLabel}</button>
        </div>
        <div class="error" data-err></div>
      </div>
    </div>`;
  document.body.appendChild(root);
  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const err = $("[data-err]");

  const canvas = $("canvas.gl"), ov = $("canvas.ov"), view = $(".pose3d-view");
  const narrow = window.innerWidth <= 760;   // phone: the panel goes under the view
  const maxH = narrow ? window.innerHeight * 0.6 : Math.min(window.innerHeight * 0.88, 1050), maxW = narrow ? window.innerWidth - 24 : window.innerWidth - 440;
  let ch = maxH, cw = ch * aspect;
  if (cw > maxW) { cw = maxW; ch = cw / aspect; }
  view.style.width = `${cw}px`; view.style.height = `${ch}px`;
  const dpr = window.devicePixelRatio || 1;
  ov.width = Math.round(cw * dpr); ov.height = Math.round(ch * dpr);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(dpr);
  renderer.setSize(cw, ch);
  const scene = new THREE.Scene();
  const EDITOR_BG = new THREE.Color(0x272c35);
  scene.background = EDITOR_BG;
  const persp = new THREE.PerspectiveCamera(30, aspect, 0.05, 100);
  const ortho = new THREE.OrthographicCamera(-aspect, aspect, 1, -1, 0.05, 100);
  for (const c of [persp, ortho]) { c.layers.enable(3); c.position.set(0, 1, 4); }
  let camera = persp, roll = 0;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x50505a, 1.1));
  const lights = new THREE.Group(); scene.add(lights);       // follows the camera: the body is always lit from the front
  const addLight = (int, x, y, z) => {
    const l = new THREE.DirectionalLight(0xffffff, int); l.position.set(x, y, z);
    l.target.position.set(0, 0, -3); lights.add(l, l.target);
  };
  addLight(1.6, -1.5, 2, 1); addLight(0.5, 2, 0.5, 0.5); addLight(0.6, 0.5, 2.5, -4);
  const grid = new THREE.GridHelper(6, 24, 0x5a6578, 0x3a414d);
  grid.layers.set(3); scene.add(grid);
  const skinMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0 });

  const orbit = new OrbitControls(camera, canvas);
  orbit.enableDamping = false;
  const gizmo = new TransformControls(camera, canvas);
  // touch screens (or a narrow window): a View / Drag / Rotate toolbar on the view, bigger rings
  const touchUI = !hidden && (matchMedia("(pointer: coarse)").matches || window.innerWidth <= 760);
  gizmo.setSpace("local"); gizmo.setSize(touchUI ? 1.1 : 0.7);
  const gizmoHelper = gizmo.getHelper(); scene.add(gizmoHelper);

  // ---- state ----
  let body = null, gender = saved?.model?.gender || "neutral";
  const hands = saved?.hands ? structuredClone(saved.hands) : { left: structuredClone(HAND_PRESETS.relaxed), right: structuredClone(HAND_PRESETS.relaxed) };
  let selected = null, hover = null, mode = "rotate", poseVersion = 0;
  const changed = () => { if (body) body.dirty = true; poseVersion++; };

  function applyHand(side) {
    const h = hands[side], ax = body.handAxes[side];
    FINGERS.forEach((f, i) => {
      const c = h.curl[i];
      for (let k = 0; k < 3; k++) {
        const q = new THREE.Quaternion().setFromAxisAngle(ax[f].curl[k], deg(CURL_DEG[f][k]) * c);
        if (k === 0) q.premultiply(new THREE.Quaternion().setFromAxisAngle(ax[f].spread, deg(SPREAD_DEG[f]) * h.spread));
        body.bone(`${side}_${f}${k + 1}`).quaternion.copy(q);
      }
    });
    changed();
  }
  function aPose() {
    body.bones.forEach((b) => b.quaternion.identity());
    const set = (n, axis, a) => body.bone(n).quaternion.setFromAxisAngle(new THREE.Vector3(...axis).normalize(), a);
    set("left_shoulder", [0, 0, 1], -1.2); set("right_shoulder", [0, 0, 1], 1.2);
    set("left_elbow", [0, 1, 0], -0.25); set("right_elbow", [0, 1, 0], 0.25);
    for (const s of SIDES) applyHand(s);
    changed();
  }
  function standOnFloor() {
    body.update();
    let minY = Infinity;
    for (let i = 1; i < body.posed.length; i += 3) minY = Math.min(minY, body.posed[i]);
    const t = body.transl.slice(); t[1] -= minY; body.setTransl(t); changed();
  }
  const snapshot = () => ({ q: body.bones.map((b) => b.quaternion.toArray()), transl: body.transl.slice(),
    betas: body.betas.slice(), hands: structuredClone(hands) });
  function restore(s) {
    s.q.forEach((q, i) => body.bones[i].quaternion.fromArray(q));
    body.setBetas(s.betas); body.setTransl(s.transl);
    Object.assign(hands, structuredClone(s.hands));
    syncShapeUI(); syncHandUI(); changed();
  }
  const undoStack = [];
  const pushUndo = () => { if (!body) return; undoStack.push(snapshot()); if (undoStack.length > 60) undoStack.shift(); };

  async function loadGender(g, keep) {
    const { glb, meta } = await fetchBody(g);
    const gltf = await new GLTFLoader().parseAsync(glb.slice(0), "");
    const b = new Body(gltf, meta);
    b.mesh.material = skinMat;
    if (body) { gizmo.detach(); scene.remove(body.root); body.dispose(); }
    body = b; gender = g; scene.add(b.root);
    if (keep) restore(keep);
    else { aPose(); standOnFloor(); }
    paint();
    fillJointPicker();
  }
  function fillJointPicker() {   // every joint by name, for picking one precisely on a small screen
    const jp = root.querySelector("[data-joint]");
    jp.innerHTML = `<option value="">tap a body part, or choose…</option>` +
      body.meta.joint_names.filter((n) => !/eye|jaw/.test(n)).map((n) => `<option value="${n}">${partName(n)}</option>`).join("");
    jp.value = selected || "";
    jp.onchange = () => { if (jp.value) { if (mode === "body") root.querySelector('[data-mode="rotate"]').click(); select(jp.value); } };
  }

  // ---- colours: side tint, hover, selection (vertex colours; exports use plain skin) ----
  const showSides = $('[data-opt="sides"]');
  function paint(plain = false) {
    if (!body) return;
    const c = body.colors, names = body.meta.joint_names, tmp = new THREE.Color();
    const hj = hover != null ? hover : -1, sj = selected != null ? body.idx[selected] : -1;
    const side = names.map((n) => sideOf(n));
    for (let i = 0; i < body.V; i++) {
      const j = body.dom[i];
      tmp.copy(SKIN);
      if (!plain) {
        if (showSides.checked && side[j]) tmp.lerp(side[j] === "right" ? RIGHT_TINT : LEFT_TINT, 0.45);
        if (j === sj) tmp.lerp(SELECT, 0.5); else if (j === hj) tmp.lerp(HOVER, 0.35);
      }
      c[i * 3] = tmp.r; c[i * 3 + 1] = tmp.g; c[i * 3 + 2] = tmp.b;
    }
    body.mesh.geometry.attributes.color.needsUpdate = true;
  }
  showSides.onchange = () => paint();

  // ---- camera ----
  function syncCamera(c = camera) {
    orbit.update();
    c.rotateZ(deg(roll));
    c.updateMatrixWorld(true);
    lights.position.copy(c.position); lights.quaternion.copy(c.quaternion);
    lights.updateMatrixWorld(true);
  }
  function bodyPoints(step = 4) {
    body.update();
    const out = [];
    for (let i = 0; i < body.V; i += step) out.push(new THREE.Vector3(body.posed[i * 3], body.posed[i * 3 + 1], body.posed[i * 3 + 2]));
    return out;
  }
  const LEG = /hip|knee|ankle|foot/, HEAD = /^(head|neck|jaw|spine3)$|eye|collar/;
  function frameBody(dir = null, margin = 0.06, part = "full") {
    let pts = bodyPoints();
    if (part !== "full") {   // upper body: everything but the legs; portrait: head and shoulders
      const names = body.meta.joint_names, keep = (j) => part === "upper" ? !LEG.test(names[j]) || /^pelvis$/.test(names[j]) : HEAD.test(names[j]);
      pts = pts.filter((_, k) => keep(body.dom[k * 4]));
    }
    const box = new THREE.Box3().setFromPoints(pts), center = box.getCenter(new THREE.Vector3());
    const fwd = dir ? dir.clone().normalize() : orbit.target.clone().sub(camera.position).normalize();
    let right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0));
    if (right.lengthSq() < 1e-6) right = new THREE.Vector3(1, 0, 0);
    right.normalize();
    const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
    const k = 1 - margin;
    if (camera.isPerspectiveCamera) {
      const tv = Math.tan(deg(camera.fov) / 2), th = tv * aspect;
      let dist = 0.3;
      for (const p of pts) {
        const d = p.clone().sub(center), x = d.dot(right), y = d.dot(up), z = d.dot(fwd);
        dist = Math.max(dist, Math.abs(x) / (th * k) - z, Math.abs(y) / (tv * k) - z);
      }
      camera.position.copy(center).addScaledVector(fwd, -dist);
    } else {
      let hh = 0.1;
      for (const p of pts) { const d = p.clone().sub(center); hh = Math.max(hh, Math.abs(d.dot(up)), Math.abs(d.dot(right)) / aspect); }
      hh /= k;
      Object.assign(ortho, { top: hh, bottom: -hh, left: -hh * aspect, right: hh * aspect, zoom: 1 });
      ortho.updateProjectionMatrix();
      camera.position.copy(center).addScaledVector(fwd, -6);
    }
    orbit.target.copy(center);
    camera.up.set(0, 1, 0);
    syncCamera(); syncCameraUI();
  }
  const VIEWS = { front: [0, 0, -1], back: [0, 0, 1], left: [-1, 0, 0], right: [1, 0, 0], "3/4": [-0.7, 0, -0.7], top: [0, -1, -0.001] };
  // "left" = looking at the person's left side (their left is +x, they face +z)
  $$("[data-view]").forEach((b) => b.onclick = () => frameBody(new THREE.Vector3(...VIEWS[b.dataset.view])));
  const focal = $("[data-focal]"), camh = $("[data-camh]"), rollIn = $("[data-roll]"), orthoBox = $("[data-ortho]");
  function setFocal(mm) {
    // keep the subject the same size: move the camera with the focal length (a dolly-zoom)
    const old = Math.tan(deg(persp.fov) / 2);
    persp.setFocalLength(mm); persp.updateProjectionMatrix();
    const k = old / Math.tan(deg(persp.fov) / 2);
    const off = persp.position.clone().sub(orbit.target).multiplyScalar(k);
    persp.position.copy(orbit.target).add(off);
    syncCamera(); syncCameraUI();
  }
  focal.oninput = () => setFocal(+focal.value);
  camh.oninput = () => { camera.position.y = +camh.value; syncCamera(); syncCameraUI(); };
  rollIn.oninput = () => { roll = +rollIn.value; syncCamera(); syncCameraUI(); };
  orthoBox.onchange = () => {
    const from = camera, to = orthoBox.checked ? ortho : persp;
    if (from === to) return;
    to.position.copy(from.position); to.quaternion.copy(from.quaternion); to.up.copy(from.up);
    camera = to; orbit.object = to; gizmo.camera = to;
    frameBody(orbit.target.clone().sub(from.position));
  };
  function syncCameraUI() {
    focal.disabled = camera.isOrthographicCamera;
    focal.value = Math.round(persp.getFocalLength()); focal.nextElementSibling.textContent = `${focal.value} mm`;
    camh.value = camera.position.y; camh.nextElementSibling.textContent = `${camera.position.y.toFixed(2)} m`;
    rollIn.value = roll; rollIn.nextElementSibling.textContent = `${roll}°`;
    const dist = camera.position.distanceTo(orbit.target);
    $("[data-camtxt]").textContent = camera.isOrthographicCamera ? "orthographic" : `${dist.toFixed(2)} m from the body`;
  }
  orbit.addEventListener("change", () => { syncCameraUI(); poseVersion++; });
  $('[data-act="frame"]').onclick = () => frameBody();

  // ---- selection, picking, dragging ----
  const selLabel = $("[data-sel]"), hoverLabel = $("[data-hover]");
  gizmo.addEventListener("dragging-changed", (e) => { orbit.enabled = !e.value; if (e.value) pushUndo(); });
  gizmo.addEventListener("objectChange", () => { if (mode === "body") body.syncTranslFromRoot(); changed(); });
  function select(n) {
    selected = n; paint();
    const jp = $("[data-joint]"); if (jp) jp.value = n && body?.idx[n] != null ? n : "";
    $("[data-rotpad]").classList.toggle("off", n == null);
    showTip();
    if (n == null) { gizmo.detach(); selLabel.textContent = "none"; return; }
    if (mode === "body") { gizmo.setMode("translate"); gizmo.attach(body.bones[0]); selLabel.textContent = "whole body"; return; }
    gizmo.setMode("rotate"); gizmo.attach(body.bone(n));
    selLabel.textContent = `${partName(n)} — the rings ${RING_DOES[ringKey(n)] || "rotate it"}`;
  }
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const setRay = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
  };
  function hitBody() {
    if (!body) return null;
    body.update();
    const h = ray.intersectObject(body.pick, false)[0];
    if (!h) return null;
    let best = h.face.a, bd = Infinity;
    for (const v of [h.face.a, h.face.b, h.face.c]) { const d = body.vertex(v).distanceToSquared(h.point); if (d < bd) { bd = d; best = v; } }
    return { name: body.meta.joint_names[body.dom[best]], j: body.dom[best], point: h.point };
  }
  function setHover(h) {
    const j = h ? h.j : null;
    if (j === hover) return;
    hover = j; paint();
    canvas.style.cursor = !h ? "" : NO_DRAG.has(h.name) ? "pointer" : "grab";
    hoverLabel.textContent = !h ? "" : `${partName(h.name)}: ${NO_DRAG.has(h.name) ? "" : IK[h.name] ? "drag to pull, " : "drag to swing, "}click for rings`;
  }
  const wpos = (b) => b.getWorldPosition(new THREE.Vector3());
  function rotateWorld(bone, from, to) {      // turn `bone` about its joint so world direction `from` becomes `to`
    if (from.lengthSq() < 1e-12 || to.lengthSq() < 1e-12) return;
    const dq = new THREE.Quaternion().setFromUnitVectors(from.clone().normalize(), to.clone().normalize());
    const bq = bone.getWorldQuaternion(new THREE.Quaternion());
    const pq = bone.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
    bone.quaternion.copy(pq.multiply(dq.multiply(bq))).normalize();
    bone.updateMatrixWorld(true);
  }
  function solveIK(names, target, poleDir = null) {      // poleDir: world direction the elbow/knee should point
    const [A, B, C] = names.map((n) => body.bone(n));
    const a = wpos(A), b = wpos(B), c = wpos(C);
    const l1 = a.distanceTo(b), l2 = b.distanceTo(c);
    const d = target.clone().sub(a);
    const D = Math.min(Math.max(d.length(), Math.abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3);
    d.normalize();
    let pole = (poleDir ? poleDir.clone() : b.clone().sub(a)); pole.addScaledVector(d, -pole.dot(d));
    if (poleDir && pole.lengthSq() < 1e-6) { pole = b.clone().sub(a); pole.addScaledVector(d, -pole.dot(d)); }
    if (pole.lengthSq() < 1e-8) pole = new THREE.Vector3().crossVectors(d, camera.getWorldDirection(new THREE.Vector3()));
    pole.normalize();
    const x = (l1 * l1 - l2 * l2 + D * D) / (2 * D), h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
    const b2 = a.clone().addScaledVector(d, x).addScaledVector(pole, h);
    rotateWorld(A, b.clone().sub(a), b2.clone().sub(a));
    const b3 = wpos(B), c3 = wpos(C);
    rotateWorld(B, c3.clone().sub(b3), a.clone().addScaledVector(d, D).sub(b3));
  }
  // ---- touch tools: View (orbit / pinch / pan only), Drag (the default mouse behaviour), Rotate (the selected
  // joint follows one finger: horizontal = turn about the screen's vertical axis, vertical = about its horizontal
  // axis; two fingers twisting turn it about the viewing axis). A tap selects a part in every tool.
  let tool = touchUI ? "view" : "pose";
  const touches = new Map();
  let turn = null;
  const tip = $("[data-tip]");
  function showTip() {
    if (!touchUI) return;
    tip.textContent = tool === "view" ? "One finger: orbit · two fingers: zoom and pan · tap a part to select it"
      : tool === "pose" ? "Drag an arm or leg to swing it, a hand or foot to pull it · tap to select"
      : selected || mode === "body" ? `Rotating ${mode === "body" ? "the whole body" : partName(selected)}: one finger tilts, two fingers twist`
      : "Tap the body part to rotate first (or use the joint list below)";
  }
  function setTool(t) {
    tool = t;
    $$("[data-tool]").forEach((b) => b.classList.toggle("primary", b.dataset.tool === t));
    orbit.enabled = t !== "turn";
    gizmo.enabled = t === "pose";
    showTip();
  }
  if (touchUI) { root.classList.add("touch-ui"); $$("[data-tool]").forEach((b) => b.onclick = () => setTool(b.dataset.tool)); setTool(tool); }
  $('[data-act="undo2"]').onclick = () => $('[data-act="undo"]').click();
  const turnBone = () => mode === "body" ? body.bones[0] : selected ? body.bone(selected) : null;
  function turnWorld(bone, axis, angle) {     // rotate `bone` about a world axis through its joint
    if (!angle || axis.lengthSq() < 1e-12) return;
    const dq = new THREE.Quaternion().setFromAxisAngle(axis.normalize(), angle);
    const bq = bone.getWorldQuaternion(new THREE.Quaternion());
    const pq = bone.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
    bone.quaternion.copy(pq.multiply(dq.multiply(bq))).normalize();
    bone.updateMatrixWorld(true);
    changed();
  }
  // ---- rotation pad: twist about the bone's own axis (toward its child joint); turn / tilt about the screen's
  // vertical / horizontal axis. One press = one step and one undo entry; holding repeats.
  function boneAxis(bone) {
    const j = body.bones.indexOf(bone), child = body.meta.parents.findIndex((p) => p === j);
    if (child < 0) return camera.getWorldDirection(new THREE.Vector3());
    const local = body.bones[child].position.clone();
    if (local.lengthSq() < 1e-12) return camera.getWorldDirection(new THREE.Vector3());
    return local.applyQuaternion(bone.getWorldQuaternion(new THREE.Quaternion())).normalize();
  }
  function rotStep(kind, dir) {
    const bone = body && turnBone();
    if (!bone) { err.textContent = "Select a joint first: tap / click a body part, or choose it in the joint list."; return false; }
    err.textContent = "";
    const a = deg(+$("[data-rotstep]").value) * dir;
    const axis = kind === "twist" ? boneAxis(bone)
      : kind === "yaw" ? new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion)
      : new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
    turnWorld(bone, axis, a);
    return true;
  }
  let rotTimer = null;
  const rotStop = () => { clearTimeout(rotTimer); rotTimer = null; };
  $$("[data-rot]").forEach((b) => {
    b.addEventListener("pointerdown", (e) => {
      e.preventDefault(); rotStop();
      if (!body || !turnBone()) { rotStep(b.dataset.rot, +b.dataset.dir); return; }
      pushUndo();
      const go = (first) => { if (rotStep(b.dataset.rot, +b.dataset.dir)) rotTimer = setTimeout(() => go(false), first ? 400 : 70); };
      go(true);
    });
    for (const t of ["pointerup", "pointerleave", "pointercancel"]) b.addEventListener(t, rotStop);
    b.addEventListener("contextmenu", (e) => e.preventDefault());   // long-press on a phone must not open a menu
  });
  const twoAngle = () => { const [a, b] = [...touches.values()]; return Math.atan2(b.y - a.y, b.x - a.x); };
  canvas.addEventListener("pointerdown", (e) => {
    if (tool === "pose") return;
    touches.set(e.pointerId, { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY });
    if (tool !== "turn") return;
    const bone = body && turnBone();
    if (!bone) { turn = null; return; }
    if (!turn) { turn = { bone, last: { x: e.clientX, y: e.clientY }, pushed: false }; }
    if (touches.size === 2) turn.angle = twoAngle();
  }, true);
  canvas.addEventListener("pointermove", (e) => {
    if (tool === "pose" || !touches.has(e.pointerId)) return;
    const t = touches.get(e.pointerId); t.x = e.clientX; t.y = e.clientY;
    if (tool !== "turn" || !turn) return;
    if (!turn.pushed && Math.hypot(t.x - t.x0, t.y - t.y0) >= 6) { pushUndo(); turn.pushed = true; }
    if (!turn.pushed) return;
    if (touches.size >= 2) {        // twist about the viewing direction
      const a = twoAngle(), d = Math.atan2(Math.sin(a - turn.angle), Math.cos(a - turn.angle));
      turn.angle = a;
      turnWorld(turn.bone, camera.getWorldDirection(new THREE.Vector3()), d);
      return;
    }
    const dx = e.clientX - turn.last.x, dy = e.clientY - turn.last.y;
    turn.last = { x: e.clientX, y: e.clientY };
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion), right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
    turnWorld(turn.bone, up.multiplyScalar(dx).add(right.multiplyScalar(dy)), Math.hypot(dx, dy) * 0.008);
  }, true);
  const touchUp = (e) => {
    if (tool === "pose" || !touches.has(e.pointerId)) return;
    const t = touches.get(e.pointerId), single = touches.size === 1;
    touches.delete(e.pointerId);
    if (tool === "turn" && turn) {
      if (touches.size === 1) { const o = [...touches.values()][0]; turn.last = { x: o.x, y: o.y }; turn.angle = undefined; }
      if (!touches.size) turn = null;
    }
    // a tap (one finger, no movement) selects the part under it; on empty space the selection stays
    if (single && e.type === "pointerup" && body && Math.hypot(t.x - t.x0, t.y - t.y0) < 6) {
      setRay(e); const h = hitBody();
      if (h) select(mode === "body" ? "pelvis" : h.name);
    }
  };
  canvas.addEventListener("pointerup", touchUp, true);
  canvas.addEventListener("pointercancel", touchUp, true);

  let downAt = null, aim = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (tool !== "pose") return;   // View / Rotate (touch tools) are handled above
    downAt = [e.clientX, e.clientY];
    if (e.button !== 0 || !body) return;
    if (gizmo.object && gizmo.axis !== null) return;            // on the selected joint's rings: the gizmo's
    setRay(e);
    const h = hitBody();
    if (!h) return;                                             // empty space: orbit
    gizmo.enabled = false;
    aim = { h, moved: false };
    if (mode === "body" || NO_DRAG.has(h.name)) return;
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), h.point.clone());
    if (IK[h.name]) {
      const end = body.bone(IK[h.name][2]);
      aim.drag = { ik: IK[h.name], plane, offset: h.point.clone().sub(wpos(end)) };
    } else {
      const bone = body.bone(h.name);
      let grab = bone.worldToLocal(h.point.clone());
      if (NEXT[h.name]) {
        const dir = body.bone(NEXT[h.name]).position.clone(), L = dir.length();
        dir.normalize();
        grab = dir.multiplyScalar(Math.max(grab.dot(dir), 0.5 * L));
      }
      aim.drag = { bone, plane, grab };
    }
    orbit.enabled = false; canvas.style.cursor = "grabbing";
    pushUndo();
  }, true);
  let hoverPending = null;
  canvas.addEventListener("pointermove", (e) => {
    setRay(e);
    if (aim?.drag) {
      const t = ray.ray.intersectPlane(aim.drag.plane, new THREE.Vector3());
      if (!t) return;
      aim.moved = true;
      if (aim.drag.ik) solveIK(aim.drag.ik, t.sub(aim.drag.offset));
      else {
        const { bone, grab } = aim.drag, jw = wpos(bone);
        rotateWorld(bone, bone.localToWorld(grab.clone()).sub(jw), t.sub(jw));
      }
      changed();
      return;
    }
    if (e.buttons === 0 && !hoverPending) {
      hoverPending = requestAnimationFrame(() => { hoverPending = null; setHover(hitBody()); });
    }
  });
  canvas.addEventListener("pointerleave", () => { if (!aim) setHover(null); });
  canvas.addEventListener("pointerup", (e) => {
    if (tool !== "pose") return;
    const moved = downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4;
    const gizmoWasOff = !gizmo.enabled;
    gizmo.enabled = true;
    if (aim) {
      const a = aim; aim = null; orbit.enabled = true; canvas.style.cursor = "grab";
      if (a.drag && !a.moved) undoStack.pop();
      if (!moved || a.drag) select(mode === "body" ? "pelvis" : moved && a.drag?.ik ? a.drag.ik[2] : a.h.name);   // after a pull: the wrist/ankle
      return;
    }
    if (!downAt || moved || (gizmo.dragging && !gizmoWasOff)) return;
    if (gizmo.axis === null) select(mode === "body" ? "pelvis" : null);   // click on empty space deselects
  });

  // ---- panel: modes, joints ----
  $$("[data-mode]").forEach((b) => b.onclick = () => {
    mode = b.dataset.mode;
    $$("[data-mode]").forEach((x) => x.classList.toggle("primary", x === b));
    select(mode === "body" ? "pelvis" : selected === "pelvis" ? null : selected);
  });
  $('[data-mode="rotate"]').classList.add("primary");
  $('[data-act="undo"]').onclick = () => { const s = undoStack.pop(); if (s) restore(s); };
  $('[data-act="reset-joint"]').onclick = () => {
    if (selected == null || mode === "body") { err.textContent = "Click a body part first."; return; }
    err.textContent = ""; pushUndo(); body.bone(selected).quaternion.identity(); changed();
  };
  $('[data-act="reset-pose"]').onclick = () => { pushUndo(); aPose(); standOnFloor(); };
  $('[data-act="floor"]').onclick = () => { pushUndo(); standOnFloor(); };
  $('[data-act="mirror"]').onclick = () => {
    const s = selected && sideOf(selected);
    if (!s) { err.textContent = "Select an arm, leg, hand or finger part on one side first."; return; }
    err.textContent = ""; pushUndo();
    const other = s === "left" ? "right" : "left", par = body.meta.parents, names = body.meta.joint_names;
    const chain = (j) => [j, ...par.flatMap((p, c) => p === j ? chain(c) : [])];
    for (const j of chain(body.idx[selected])) {
      const t = body.idx[names[j].replace(s, other)];
      if (t == null) continue;
      const q = body.bones[j].quaternion; body.bones[t].quaternion.set(q.x, -q.y, -q.z, q.w);   // mirror across x = 0
    }
    if (/wrist|elbow|shoulder|collar/.test(selected)) hands[other] = structuredClone(hands[s]);
    syncHandUI(); changed();
  };

  // ---- panel: hands ----
  const handSel = $("[data-hand]");
  const handSides = () => handSel.value === "both" ? SIDES : [handSel.value];
  function syncHandUI() {
    const h = hands[handSides()[0]];
    $$("[data-curl]").forEach((el) => { el.value = h.curl[+el.dataset.curl]; el.nextElementSibling.textContent = (+el.value).toFixed(2); });
    const sp = $("[data-spread]"); sp.value = h.spread; sp.nextElementSibling.textContent = h.spread.toFixed(2);
  }
  handSel.onchange = syncHandUI;
  $$("[data-preset]").forEach((b) => b.onclick = () => {
    pushUndo();
    for (const s of handSides()) { hands[s] = structuredClone(HAND_PRESETS[b.dataset.preset]); applyHand(s); }
    syncHandUI();
  });
  const sliderUndo = (el) => el.addEventListener("pointerdown", pushUndo);
  $$("[data-curl]").forEach((el) => {
    sliderUndo(el);
    el.oninput = () => { for (const s of handSides()) { hands[s].curl[+el.dataset.curl] = +el.value; applyHand(s); } syncHandUI(); };
  });
  const spreadIn = $("[data-spread]");
  sliderUndo(spreadIn);
  spreadIn.oninput = () => { for (const s of handSides()) { hands[s].spread = +spreadIn.value; applyHand(s); } syncHandUI(); };

  // ---- panel: shape ----
  const genderSel = $("[data-gender]");
  function syncShapeUI() {
    genderSel.value = gender;
    $$("[data-beta]").forEach((el) => { el.value = body.betas[+el.dataset.beta]; el.nextElementSibling.textContent = (+el.value).toFixed(2); });
    $("[data-stature]").textContent = `about ${body.stature().toFixed(2)} m tall`;
  }
  $$("[data-beta]").forEach((el) => {
    sliderUndo(el);
    el.oninput = () => {
      const b = body.betas.slice(); b[+el.dataset.beta] = +el.value;
      body.setBetas(b); standOnFloor(); syncShapeUI();
    };
  });
  genderSel.onchange = async () => {
    const keep = snapshot();
    try { err.textContent = ""; await loadGender(genderSel.value, keep); syncShapeUI(); standOnFloor(); }
    catch (e) { err.textContent = e.message; genderSel.value = gender; }
  };

  // ---- keypoints, visibility, exports ----
  const visRay = new THREE.Raycaster();
  /** Is world point p visible from the camera? Occluded only if the mesh is hit more than `tol` metres before p. */
  function visible(p, cam, tol) {
    const fwd = cam.getWorldDirection(new THREE.Vector3());
    let origin, dir;
    if (cam.isPerspectiveCamera) { origin = cam.getWorldPosition(new THREE.Vector3()); dir = p.clone().sub(origin); }
    else { const camPos = cam.getWorldPosition(new THREE.Vector3()); origin = p.clone().addScaledVector(fwd, -p.clone().sub(camPos).dot(fwd)); dir = fwd.clone(); }
    const dist = p.distanceTo(origin);
    visRay.set(origin, dir.normalize()); visRay.near = 0; visRay.far = dist;
    const h = visRay.intersectObject(body.pick, false)[0];
    return !h || h.distance >= dist - tol;
  }
  function project(p, cam) { const v = p.clone().project(cam); return [(v.x + 1) / 2, (1 - v.y) / 2]; }
  const inFrame = (xy) => xy[0] >= 0 && xy[0] <= 1 && xy[1] >= 0 && xy[1] <= 1;
  function bodyPoint(spec) {
    if (spec.v) return body.kv(spec.v);
    if (spec.mid) return body.joint(spec.mid[0]).add(body.joint(spec.mid[1])).multiplyScalar(0.5);
    const p = body.joint(spec.j);
    if (spec.hip && (HIP_SHIFT.up || HIP_SHIFT.out)) {
      // in the pelvis frame: "up" along the pelvis' own up axis, "out" away from the pelvis centre
      const up = new THREE.Vector3(0, 1, 0).applyQuaternion(body.bones[0].getWorldQuaternion(new THREE.Quaternion()));
      const out = body.joint(spec.j).sub(body.joint("pelvis"));
      out.addScaledVector(up, -out.dot(up)).normalize();
      p.addScaledVector(up, HIP_SHIFT.up).addScaledVector(out, HIP_SHIFT.out);
    }
    return p;
  }
  function handPoints(s) {
    const pts = [body.joint(`${s}_wrist`)];
    for (const f of FINGERS) pts.push(body.joint(`${s}_${f}1`), body.joint(`${s}_${f}2`), body.joint(`${s}_${f}3`), body.kv(s[0] + f));
    return pts;
  }
  const handSkinIdx = {};
  function handSkin(side) {
    if (!handSkinIdx[side] || handSkinIdx[side].body !== body) {
      const names = body.meta.joint_names, own = new Set(names.map((n, j) => (n === `${side}_wrist` || (n.startsWith(`${side}_`) && FINGERS.some((f) => n.includes(f)))) ? j : -1).filter((j) => j >= 0));
      const all = []; for (let i = 0; i < body.V; i++) if (own.has(body.dom[i])) all.push(i);
      const step = Math.max(1, Math.floor(all.length / 80));
      handSkinIdx[side] = { body, idx: all.filter((_, k) => k % step === 0) };
    }
    return handSkinIdx[side].idx.map((i) => body.vertex(i));
  }
  /** All keypoints in OpenPose / DWPose format (normalised x, y, confidence) plus per-part visibility. */
  function keypoints(cam, withVis = true) {
    body.update();
    const boxOf = (xys) => {
      const v = xys.filter((p) => p[2] > 0);
      if (!v.length) return null;
      const xs = v.map((p) => p[0]), ys = v.map((p) => p[1]);
      return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)].map((x) => +x.toFixed(4));
    };
    const fmt = (xy, c) => [+xy[0].toFixed(5), +xy[1].toFixed(5), inFrame(xy) ? c : 0];
    const bodyKp = OP_BODY.map((spec, i) => {
      const p = bodyPoint(spec), xy = project(p, cam);
      const c = FACE_POINTS.has(i) && withVis ? (visible(p, cam, 0.02) ? 1 : 0) : 1;
      return fmt(xy, c);
    });
    const vis = {};
    // samples: surface points that decide the visible fraction (default: the keypoints themselves)
    const part = (key, pts, tolNear, tolDeep, minFrac, samples = null) => {
      const near = withVis ? pts.map((p) => visible(p, cam, tolNear)) : pts.map(() => true);
      const sv = samples && withVis ? samples.map((p) => visible(p, cam, tolNear)) : near;
      const frac = sv.filter(Boolean).length / sv.length;
      const state = frac >= 0.6 ? "visible" : frac >= minFrac ? "partial" : "hidden";
      const xy = pts.map((p) => project(p, cam));
      const kp = xy.map((q, k) => fmt(q, state === "hidden" ? 0 : near[k] || !withVis || visible(pts[k], cam, tolDeep) ? 1 : 0));
      vis[key] = { state, visible_fraction: +frac.toFixed(3), in_frame: xy.filter(inFrame).length / xy.length, box: boxOf(kp) };
      return kp;
    };
    const face = part("face", body.faceLandmarks(), 0.01, 0.02, 0.35);
    // Hands: the visible fraction comes from points on the hand's skin, with 5 cm tolerance: the body has no
    // collision, so fingers resting on a hip or a cheek sink a little into it and still count as visible; a hand
    // behind the body (20 cm and more) does not. Keypoints hidden by more than 8 cm are dropped.
    const left = part("left_hand", handPoints("left"), 0.05, 0.08, 0.2, handSkin("left"));
    const right = part("right_hand", handPoints("right"), 0.05, 0.08, 0.2, handSkin("right"));
    const feet = OP_FEET.map((n) => { const p = body.kv(n); return fmt(project(p, cam), !withVis || visible(p, cam, 0.06) ? 1 : 0); });
    const xs = bodyKp.filter((b) => b[2] > 0);
    const box = boxOf(xs) || [0, 0, 1, 1];
    return { pose: { width: W, height: H, people: [{ body: bodyKp, face, left_hand: left, right_hand: right, feet, score: 1, box }] }, visibility: vis };
  }

  // offscreen renderer at the output size, for every exported image
  let ex = null;
  const plainBasic = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const normalMat = new THREE.MeshNormalMaterial(), depthMat = new THREE.MeshDepthMaterial();
  function renderImage(kind) {
    if (!ex) { ex = new THREE.WebGLRenderer({ canvas: document.createElement("canvas"), antialias: true, preserveDrawingBuffer: true }); ex.setPixelRatio(1); }
    ex.setSize(W, H, false);
    syncCamera();
    const cam = camera.clone();
    cam.layers.set(0);
    const gizmoWasVisible = gizmoHelper.visible;
    gizmoHelper.visible = false;
    const bg = scene.background;
    if (kind === "render") { paint(true); scene.background = new THREE.Color(RENDER_BG); ex.outputColorSpace = THREE.SRGBColorSpace; }
    else {
      ex.outputColorSpace = THREE.LinearSRGBColorSpace;
      scene.background = kind === "normal" ? new THREE.Color().setRGB(0.5, 0.5, 1, THREE.LinearSRGBColorSpace) : new THREE.Color(0x000000);
      scene.overrideMaterial = kind === "normal" ? normalMat : kind === "mask" ? plainBasic : depthMat;
      if (kind === "depth") {   // near = white, far = dark; near/far hug the body so the whole grey range is used
        const inv = cam.matrixWorldInverse, d = bodyPoints(3).map((p) => -p.applyMatrix4(inv).z);
        const dmin = Math.min(...d), dmax = Math.max(...d);
        cam.near = Math.max(0.01, dmin - 0.01); cam.far = dmax + (dmax - dmin) * 0.4;
        cam.updateProjectionMatrix();
      }
    }
    ex.render(scene, cam);
    const url = ex.domElement.toDataURL("image/png");
    scene.overrideMaterial = null; scene.background = bg; gizmoHelper.visible = gizmoWasVisible;
    if (kind === "render") paint();
    return url.split(",")[1];
  }
  function sceneJson() {
    syncCamera();
    const B = body.bones, names = body.meta.joint_names;
    const aa = (n) => q2aa(body.bone(n).quaternion);
    const flat = (list) => list.flatMap(aa);
    // SMPL-X hand_pose order: index, middle, pinky, ring, thumb (the model's joint order)
    const smplxHand = (s) => names.filter((n) => n.startsWith(`${s}_`) && /(index|middle|pinky|ring|thumb)\d$/.test(n));
    const c = camera, K = c.isPerspectiveCamera ? (H / 2) / Math.tan(deg(c.fov) / 2) : null;
    return {
      version: 1,
      model: { name: "SMPL-X", gender, version: body.meta.version, source_sha256: body.meta.source_sha256 },
      betas: body.betas.map((b) => +b.toFixed(4)),
      transl: body.transl.map((x) => +x.toFixed(5)),
      joints: Object.fromEntries(B.map((b, i) => [names[i], b.quaternion.toArray().map((x) => +x.toFixed(6))])),
      smplx: { global_orient: aa("pelvis"), body_pose: flat(names.slice(1, 22)), jaw_pose: aa("jaw"),
        leye_pose: aa("left_eye_smplhf"), reye_pose: aa("right_eye_smplhf"),
        left_hand_pose: flat(smplxHand("left")), right_hand_pose: flat(smplxHand("right")), flat_hand_mean: true },
      hands: structuredClone(hands),
      history: structuredClone(history),   // text changes asked in the editor, with their operations
      camera: {
        type: c.isPerspectiveCamera ? "perspective" : "orthographic",
        focal_mm: c.isPerspectiveCamera ? +persp.getFocalLength().toFixed(2) : null,
        fov_deg: c.isPerspectiveCamera ? +c.fov.toFixed(4) : null,
        ortho: c.isOrthographicCamera ? { top: c.top, bottom: c.bottom, left: c.left, right: c.right, zoom: c.zoom } : null,
        position: c.position.toArray(), quaternion: c.quaternion.toArray(), target: orbit.target.toArray(), roll_deg: roll,
        frame: framePart,
        near: c.near, far: c.far, width: W, height: H,
        K: K ? [[K, 0, W / 2], [0, K, H / 2], [0, 0, 1]] : null,
        view_matrix: c.matrixWorldInverse.elements.slice(),   // three.js / OpenGL convention, column-major
      },
    };
  }
  function exportScene() {
    if (!body) throw new Error("the body is still loading");
    syncCamera();
    const kp = keypoints(camera, true);
    const images = Object.fromEntries(["render", "depth", "normal", "mask"].map((k) => [k, renderImage(k)]));
    const bodyIn = kp.pose.people[0].body.filter((b) => b[2] > 0).length;
    return { ...kp, scene: sceneJson(), images, body_keypoints_in_frame: bodyIn };
  }
  function restoreCamera(c) {
    if (!c) return false;
    orthoBox.checked = c.type === "orthographic";
    camera = orthoBox.checked ? ortho : persp; orbit.object = camera; gizmo.camera = camera;
    if (c.ortho) Object.assign(ortho, c.ortho);
    if (c.focal_mm) persp.setFocalLength(c.focal_mm);
    camera.updateProjectionMatrix();
    camera.position.fromArray(c.position); orbit.target.fromArray(c.target); roll = c.roll_deg || 0;
    syncCamera(); syncCameraUI();
    return true;
  }

  // ---- pose-edit operations ----
  let framePart = saved?.camera?.frame || "full";
  const Y = new THREE.Vector3(0, 1, 0);
  function rotateOp(op, absolute, notes) {
    let jn = String(op.joint || "").toLowerCase().trim().replace(/[\s-]+/g, "_"), side = null;
    const m = jn.match(/^(left|right)_(.+)$/);
    if (m) { side = m[1]; jn = m[2]; }
    jn = JOINT_ALIASES[jn] || jn;
    const spec = MOTIONS[jn];
    if (!spec) { notes.push(`unknown joint "${op.joint}"`); return false; }
    let mo = String(op.motion || "").toLowerCase().trim().replace(/[\s-]+/g, "_");
    if (!spec[mo] || mo === "joints") mo = MOTION_ALIASES[mo] || mo;
    const ms = mo !== "joints" && spec[mo];
    if (!ms) { notes.push(`"${op.motion}" is not a motion of ${jn} (${Object.keys(spec).filter((k) => k !== "joints").join(", ")})`); return false; }
    const d = Math.max(-360, Math.min(360, Number(op.degrees)));
    if (!Number.isFinite(d)) { notes.push(`no degrees for ${op.joint}`); return false; }
    const sided = spec.joints[0].includes("{s}");
    for (const sd of sided ? (side ? [side] : SIDES) : [null]) {
      const names = spec.joints.map((n) => n.replace("{s}", sd));
      const a = V3(ms.axis || ms).normalize(), axis = sd === "right" ? new THREE.Vector3(a.x, -a.y, -a.z) : a;
      for (const n of names) {
        const b = body.bone(n), share = d / names.length;
        if (absolute) { const nd = NEUTRAL_DEG[n]; nd ? b.quaternion.setFromAxisAngle(V3(nd[0]).normalize(), deg(nd[1])) : b.quaternion.identity(); }
        if (ms.hinge) {
          const q = b.quaternion, cur = absolute ? 0 : (2 * Math.atan2(q.x * axis.x + q.y * axis.y + q.z * axis.z, q.w) * 180) / Math.PI;
          const want = cur + share, t = Math.max(ms.hinge[0], Math.min(ms.hinge[1], want));
          if (Math.abs(t - want) > 0.5) notes.push(`${partName(n)} kept within ${ms.hinge[0]}–${ms.hinge[1]}°`);
          b.quaternion.setFromAxisAngle(axis, deg(t));
        } else {
          const q = new THREE.Quaternion().setFromAxisAngle(axis, deg(share));
          ms.local ? b.quaternion.multiply(q) : b.quaternion.premultiply(q);
        }
      }
    }
    return true;
  }
  function cameraOp(op, notes) {
    syncCamera();
    const facing = new THREE.Vector3(0, 0, 1).applyQuaternion(body.bones[0].getWorldQuaternion(new THREE.Quaternion()));
    facing.y = 0;
    const yaw = facing.lengthSq() > 1e-6 ? Math.atan2(facing.x, facing.z) : 0;   // views are relative to where the body faces
    let dir = orbit.target.clone().sub(camera.position).normalize(), reframe = false;
    if (op.view != null) {
      if (VIEWS[op.view]) { dir = new THREE.Vector3(...VIEWS[op.view]).normalize().applyAxisAngle(Y, yaw); reframe = true; }
      else notes.push(`unknown view "${op.view}"`);
    }
    if (op.orbit_deg) { dir.applyAxisAngle(Y, deg(+op.orbit_deg)); reframe = true; }
    if (op.tilt_deg) {        // + = camera higher, looking down
      const right = new THREE.Vector3().crossVectors(dir, Y).normalize();
      const elev = Math.asin(Math.max(-1, Math.min(1, -dir.y))) * 180 / Math.PI;
      const t = Math.max(-80, Math.min(80, elev + +op.tilt_deg)) - elev;
      dir.applyAxisAngle(right, deg(-t)); reframe = true;
    }
    if (op.frame) { if (["full", "upper", "portrait"].includes(op.frame)) { framePart = op.frame; reframe = true; } else notes.push(`unknown framing "${op.frame}"`); }
    if (op.focal_mm && camera.isPerspectiveCamera) { persp.setFocalLength(Math.max(24, Math.min(135, +op.focal_mm))); persp.updateProjectionMatrix(); reframe = true; }
    if (reframe) frameBody(dir, 0.06, framePart);
    if (op.zoom && +op.zoom > 0) {
      if (camera.isPerspectiveCamera) camera.position.sub(orbit.target).divideScalar(+op.zoom).add(orbit.target);
      else { camera.zoom *= +op.zoom; camera.updateProjectionMatrix(); }
    }
    if (op.roll_deg != null) roll = Math.max(-30, Math.min(30, +op.roll_deg));
    syncCamera(); syncCameraUI();
  }
  function aimLimb(op, kind, notes) {
    const L = LIMBS_AIM[kind], [upKey, lowKey] = kind === "arm" ? ["upper", "forearm"] : ["thigh", "shin"];
    const sides = op.side === "left" || op.side === "right" ? [op.side] : SIDES;
    for (const sd of sides) {
      const u = dirFromWords(op[upKey], sd);
      if (!u) { notes.push(`${kind}: no direction for the ${upKey} ("${op[upKey] ?? ""}")`); continue; }
      const f = op[lowKey] != null ? dirFromWords(op[lowKey], sd) : u.clone();
      if (!f) { notes.push(`${kind}: no direction for the ${lowKey} ("${op[lowKey]}")`); continue; }
      const root = body.bone(`${sd}_${L.root}`), mid = body.bone(`${sd}_${L.mid}`);
      const J = (n) => V3(body.J[body.idx[`${sd}_${n}`]]);
      // rest frame of the limb, in the root joint's local frame (= rest world axes)
      const a = J(L.mid).sub(J(L.root)).normalize();
      const h0 = V3(L.hinge); const hinge = sd === "right" ? new THREE.Vector3(h0.x, -h0.y, -h0.z) : h0;
      const flex = new THREE.Vector3().crossVectors(hinge, a).normalize();          // where the hinge bends the lower segment
      // wanted directions, from the torso/hips frame to the root's parent frame
      const qF = body.bone(L.frame).getWorldQuaternion(new THREE.Quaternion());
      const qP = root.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
      const toP = (v) => v.clone().applyQuaternion(qF).applyQuaternion(qP).normalize();
      const uP = toP(u), fP = toP(f);
      let fPerp = fP.clone().addScaledVector(uP, -fP.dot(uP));
      if (fPerp.lengthSq() < 0.02) {          // (nearly) straight limb: keep the current bend plane
        fPerp = flex.clone().applyQuaternion(root.quaternion);
        fPerp.addScaledVector(uP, -fPerp.dot(uP));
        if (fPerp.lengthSq() < 1e-6) fPerp = new THREE.Vector3(0, 0, 1).addScaledVector(uP, -uP.z);
      }
      fPerp.normalize();
      const basis = (x, y) => new THREE.Matrix4().makeBasis(x, y, new THREE.Vector3().crossVectors(x, y));
      const R = basis(uP, fPerp).multiply(basis(a, flex).transpose());
      root.quaternion.setFromRotationMatrix(R);
      let ang = Math.acos(Math.max(-1, Math.min(1, uP.dot(fP)))) * 180 / Math.PI;
      if (ang > L.max) { notes.push(`${partName(`${sd}_${L.mid}`)} kept within 0–${L.max}°`); ang = L.max; }
      mid.quaternion.setFromAxisAngle(hinge, deg(ang));
    }
  }
  // "reach": put a hand on a point of the body. Each target is the body-surface vertex nearest to a rest joint
  // plus an offset (metres, rest frame; x is mirrored for the right hand: + = the hand's own side), with the
  // elbow direction that looks natural for it.
  const REACH = {
    hip: { joint: "{s}_hip", off: [0.11, 0.1, 0], elbow: "out-back" }, waist: { joint: "spine1", off: [0.09, 0, 0.12], elbow: "out" },
    belly: { joint: "spine1", off: [0, 0, 0.16], elbow: "out-down" }, chest: { joint: "spine3", off: [0.05, 0, 0.13], elbow: "down" },
    heart: { joint: "spine3", off: [-0.05, 0, 0.13], elbow: "down" }, other_shoulder: { joint: "{o}_shoulder", off: [0, 0.07, 0], elbow: "down-forward" },
    head: { joint: "head", off: [0, 0.16, 0], elbow: "out" }, back_of_head: { joint: "head", off: [0, 0.08, -0.11], elbow: "out" },
    forehead: { joint: "head", off: [0, 0.09, 0.1], elbow: "down-out" }, cheek: { joint: "head", off: [0.07, 0.02, 0.07], elbow: "down" },
    chin: { joint: "head", off: [0, -0.06, 0.09], elbow: "down", normal: [0, -1, 0.3] },   // palm up, under the chin mouth: { joint: "head", off: [0, -0.02, 0.11], elbow: "down" },
    neck: { joint: "neck", off: [0, 0.02, 0.07], elbow: "down" }, thigh: { joint: "{s}_knee", off: [0, 0.22, 0.07], elbow: "out-back" },
    knee: { joint: "{s}_knee", off: [0, 0.06, 0.07], elbow: "out" }, other_knee: { joint: "{o}_knee", off: [0, 0.06, 0.07], elbow: "out" },
    lower_back: { joint: "spine1", off: [0, 0, -0.14], elbow: "out-back" }, other_hand: { hand: true, elbow: "down-out" },
  };
  const REACH_ALIASES = { hips: "hip", side: "hip", stomach: "belly", tummy: "belly", breast: "chest", face: "cheek",
    jaw: "chin", lips: "mouth", top_of_head: "head", hair: "head", back: "lower_back", leg: "thigh", lap: "thigh" };
  const ARM_JOINT = /shoulder|elbow|wrist|thumb|index|middle|ring|pinky/;
  function reachTarget(spec, sd) {
    const sign = sd === "left" ? 1 : -1, other = sd === "left" ? "right" : "left";
    const jn = spec.joint.replace("{s}", sd).replace("{o}", other);
    const j = V3(body.J[body.idx[jn]]).add(new THREE.Vector3(spec.off[0] * sign, spec.off[1], spec.off[2]));
    const names = body.meta.joint_names;
    let best = -1, bd = Infinity;
    for (let i = 0; i < body.V; i++) {
      if (ARM_JOINT.test(names[body.dom[i]])) continue;
      const d = body.restPoint(i).distanceToSquared(j);
      if (d < bd) { bd = d; best = i; }
    }
    const surf = body.vertex(best), anchor = body.joint(jn);
    return { point: surf, normal: surf.clone().sub(anchor).normalize() };
  }
  function reachOp(op, notes) {
    const key = String(op.target || "").toLowerCase().trim().replace(/[\s-]+/g, "_");
    const spec = REACH[key] || REACH[REACH_ALIASES[key]];
    if (!spec) { notes.push(`unknown reach target "${op.target}" (${Object.keys(REACH).join(", ")})`); return false; }
    const sides = op.side === "left" || op.side === "right" ? [op.side] : SIDES;
    for (const sd of sides) {
      const chain = [`${sd}_shoulder`, `${sd}_elbow`, `${sd}_wrist`], wrist = body.bone(chain[2]);
      const qT = body.bone("spine3").getWorldQuaternion(new THREE.Quaternion());
      const pole = (dirFromWords(op.elbow || spec.elbow, sd) || new THREE.Vector3(0, -1, 0)).applyQuaternion(qT);
      for (let it = 0; it < 4; it++) {      // the palm centre goes onto the surface, then the palm turns to face it
        let T, n;
        if (spec.hand) {
          const o = sd === "left" ? "right" : "left";
          T = body.joint(`${o}_middle1`).lerp(body.joint(`${o}_wrist`), 0.4); n = new THREE.Vector3(0, 0, 1).applyQuaternion(qT);
        } else ({ point: T, normal: n } = reachTarget(spec, sd));
        if (spec.normal) n = V3(spec.normal).normalize().applyQuaternion(qT);   // fixed approach direction (e.g. from below)
        const palm = body.joint(`${sd}_wrist`).lerp(body.joint(`${sd}_middle1`), 0.6);
        const want = T.clone().addScaledVector(n, 0.025).sub(palm.sub(body.joint(`${sd}_wrist`)));
        solveIK(chain, want, pole);
        const palmN = new THREE.Vector3(0, -1, 0).applyQuaternion(wrist.getWorldQuaternion(new THREE.Quaternion()));
        rotateWorld(wrist, palmN, n.clone().negate());
        body.dirty = true;
      }
      const reached = body.joint(`${sd}_wrist`).lerp(body.joint(`${sd}_middle1`), 0.6).distanceTo(spec.hand ? body.joint(`${sd === "left" ? "right" : "left"}_wrist`) : reachTarget(spec, sd).point);
      if (reached > 0.12) notes.push(`${sd} hand could not reach the ${key} (${Math.round(reached * 100)} cm short)`);
    }
    return true;
  }
  /** Apply pose-edit operations: body and hand changes in order, then the feet go back on the floor, then the
   *  camera operations (framing needs the final pose). Returns notes about anything skipped or limited. */
  function applyOps(ops) {
    const notes = [];
    let posed = false;
    const camOps = [];
    for (const op of ops || []) {
      try {
        if (op.op === "camera") camOps.push(op);
        else if (op.op === "reset") {
          for (const sd of SIDES) hands[sd] = structuredClone(HAND_PRESETS.relaxed);
          aPose(); posed = true;
        } else if (op.op === "rotate" || op.op === "set") posed = rotateOp(op, op.op === "set", notes) || posed;
        else if (op.op === "arm" || op.op === "leg") { aimLimb(op, op.op, notes); posed = true; }
        else if (op.op === "reach") posed = reachOp(op, notes) || posed;
        else if (op.op === "hand") {
          const sides = op.side === "left" || op.side === "right" ? [op.side] : SIDES;
          if (op.preset && !HAND_PRESETS[op.preset]) notes.push(`unknown hand preset "${op.preset}"`);
          for (const sd of sides) {
            const h = HAND_PRESETS[op.preset] ? structuredClone(HAND_PRESETS[op.preset]) : hands[sd];
            if (Array.isArray(op.curl) && op.curl.length === 5) h.curl = op.curl.map((c) => Math.max(0, Math.min(1, +c || 0)));
            if (op.spread != null) h.spread = Math.max(-0.5, Math.min(1, +op.spread));
            hands[sd] = h; applyHand(sd);
          }
          posed = true;
        } else notes.push(`unknown operation "${op.op}"`);
      } catch (e) { notes.push(`${op.op} failed: ${e.message}`); }
      body.dirty = true;   // the next operation (e.g. a reach) must see this one's result
    }
    if (posed) {
      standOnFloor();
      if (!camOps.length) frameBody(orbit.target.clone().sub(camera.position), 0.06, framePart);   // keep the body in the shot
    }
    for (const op of camOps) {
      try { cameraOp(op, notes); } catch (e) { notes.push(`camera failed: ${e.message}`); }
    }
    syncHandUI(); changed();
    return notes;
  }
  const history = saved?.history ? structuredClone(saved.history) : [];
  const ask = async () => {   // -> true when the change was applied
    const box = $("[data-ask]"), out = $("[data-ask-out]"), btns = $$('[data-act="ask"], [data-act="ask-use"]'), text = box.value.trim();
    if (!text || !body) { if (!text) box.focus(); return false; }
    btns.forEach((b) => b.disabled = true); out.textContent = "Asking the local LLM… (about 20–40 s)";
    try {
      const r = await fetch("/api/scene/ops", { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ text, image_b64: renderImage("render"), history: history.slice(-6) }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`);
      pushUndo();
      const notes = applyOps(j.operations);
      history.push({ text, operations: j.operations });
      out.textContent = `${j.operations.length} change(s): ${j.rationale}${notes.length ? ` · ${notes.join("; ")}` : ""}${j.engine !== "local" ? " (rules, LLM unavailable)" : ""}` +
        ` · applied here; press “${saveLabel}” when it looks right`;
      box.value = "";
      return true;
    } catch (e) { out.textContent = e.message; return false; }
    finally { btns.forEach((b) => b.disabled = false); }
  };
  $('[data-act="ask"]').onclick = ask;
  $('[data-act="ask-use"]').onclick = async () => { if (await ask()) $('[data-act="save"]').click(); };

  // ---- skeleton overlay (preview of what the image model receives) ----
  const showSkel = $('[data-opt="skeleton"]'), ctx = ov.getContext("2d");
  let ovVersion = -1, ovTimer = null, ovKp = null;
  function drawOverlay() {
    ctx.clearRect(0, 0, ov.width, ov.height);
    if (!showSkel.checked || !ovKp) return;
    const p = ovKp.pose.people[0], X = (q) => q[0] * ov.width, Y = (q) => q[1] * ov.height, s = ov.width / 400;
    ctx.lineCap = "round";
    LIMBS.forEach(([a, b], i) => {
      const A = p.body[a], Bq = p.body[b];
      if (A[2] < 0.3 || Bq[2] < 0.3) return;
      ctx.strokeStyle = `rgba(${LIMB_RGB[i]},0.75)`; ctx.lineWidth = 4 * s;
      ctx.beginPath(); ctx.moveTo(X(A), Y(A)); ctx.lineTo(X(Bq), Y(Bq)); ctx.stroke();
    });
    for (const hand of [p.left_hand, p.right_hand]) {
      ctx.strokeStyle = "rgba(80,160,255,0.9)"; ctx.lineWidth = 1.5 * s;
      for (const [a, b] of HAND_EDGES) {
        if (hand[a][2] < 0.3 || hand[b][2] < 0.3) continue;
        ctx.beginPath(); ctx.moveTo(X(hand[a]), Y(hand[a])); ctx.lineTo(X(hand[b]), Y(hand[b])); ctx.stroke();
      }
    }
    ctx.fillStyle = "#fff";
    for (const q of [...p.face, ...p.feet]) if (q[2] >= 0.3) { ctx.beginPath(); ctx.arc(X(q), Y(q), 1.3 * s, 0, 7); ctx.fill(); }
  }
  showSkel.onchange = () => { ovVersion = -1; drawOverlay(); };

  // ---- save / close ----
  let alive = true;
  const close = () => {   // the window always goes away, even if freeing a GPU resource fails
    alive = false;
    try { gizmo.dispose(); orbit.dispose(); renderer.dispose(); ex?.dispose(); body?.dispose(); }
    catch (e) { console.warn("scene editor cleanup:", e); }
    finally { root.remove(); onClose?.(); }
  };
  $('[data-act="cancel"]').onclick = close;
  $('[data-act="save"]').onclick = async () => {
    let out;
    try { out = exportScene(); } catch (e) { err.textContent = e.message; return; }
    if (out.body_keypoints_in_frame < 4) { err.textContent = "The body is (almost) outside the camera frame. Use “Frame the body”."; return; }
    const btn = $('[data-act="save"]'); btn.disabled = true; btn.textContent = "Saving…";
    try { await onSave?.(out); close(); }
    catch (e) { err.textContent = e.message; btn.disabled = false; btn.textContent = saveLabel; }
  };

  (function loop() {
    if (!alive) return;
    syncCamera();
    renderer.render(scene, camera);
    if (showSkel.checked && body && ovVersion !== poseVersion && !aim?.drag) {   // visibility rays only when idle
      clearTimeout(ovTimer);
      const v = poseVersion;
      ovTimer = setTimeout(() => { if (!alive || v !== poseVersion) return; ovKp = keypoints(camera, true); ovVersion = v; drawOverlay(); }, 150);
      ovVersion = poseVersion;
    }
    requestAnimationFrame(loop);
  })();

  // ---- start ----
  try {
    await loadGender(gender, null);
    if (saved) restore({ q: body.meta.joint_names.map((n) => saved.joints[n]), transl: saved.transl, betas: saved.betas, hands: saved.hands || hands });
    syncShapeUI(); syncHandUI();
    if (!restoreCamera(saved?.camera)) { persp.setFocalLength(50); persp.updateProjectionMatrix(); frameBody(new THREE.Vector3(0, 0, -1)); }
    $(".body3d-loading").remove();
  } catch (e) {
    if (hidden) { close(); throw e; }
    $(".body3d-loading").textContent = `Could not load the body: ${e.message}`;
  }
  return { close, exportScene, orbit, get body() { return body; }, get camera() { return camera; }, keypoints: () => keypoints(camera, true),
    setPose: (fn) => { fn(body, THREE); changed(); }, frameBody, applyOps, applyPreset: (side, p) => { hands[side] = structuredClone(HAND_PRESETS[p]); applyHand(side); syncHandUI(); } };
}

/** Render job from the scene step (vf/scene_jobs.py): load a scene (or the A-pose), apply operations, export. */
export async function renderSceneJob({ scene = null, ops = [], width = 896, height = 1152 }) {
  const ed = await openSceneEditor({ width, height, scene, hidden: true });
  try {
    const notes = ed.applyOps(ops);
    return { ...ed.exportScene(), op_notes: notes };
  } finally { ed.close(); }
}
