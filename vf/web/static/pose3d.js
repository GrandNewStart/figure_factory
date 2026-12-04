// 3D pose editor (three.js). Opens over the review UI; returns an edited OpenPose-18 skeleton.
//
// - Starts from the pose step's 2D DWPose skeleton, lifted to 3D from bone lengths (Taylor's method:
//   dz = sqrt(L² - d²), sign ambiguous -> "Flip depth" per joint), or from a saved 3D pose.
// - Forward kinematics: every joint is an Object3D parented to the previous one, so rotating a joint
//   swings everything below it; bone lengths never change. The pelvis moves the whole body.
// - Orthographic camera: the start view reproduces the original 2D skeleton exactly; whatever view the
//   user leaves the camera in is the generation camera (the canvas has the output's aspect ratio).
import * as THREE from "three";
import { OrbitControls } from "/vendor/three/controls/OrbitControls.js";
import { TransformControls } from "/vendor/three/controls/TransformControls.js";

const NAMES = ["nose", "neck", "right shoulder", "right elbow", "right wrist", "left shoulder", "left elbow", "left wrist",
  "right hip", "right knee", "right ankle", "left hip", "left knee", "left ankle", "right eye", "left eye", "right ear", "left ear", "pelvis"];
const PELVIS = 18;
const PARENT = { 1: 18, 0: 1, 14: 0, 15: 0, 16: 14, 17: 15, 2: 1, 3: 2, 4: 3, 5: 1, 6: 5, 7: 6, 8: 18, 9: 8, 10: 9, 11: 18, 12: 11, 13: 12 };
// bone length relative to torso (neck -> pelvis = 1)
const CANON = { 1: 1.0, 0: 0.32, 14: 0.09, 15: 0.09, 16: 0.13, 17: 0.13, 2: 0.38, 5: 0.38, 3: 0.58, 6: 0.58, 4: 0.52, 7: 0.52,
  8: 0.2, 11: 0.2, 9: 0.82, 12: 0.82, 10: 0.8, 13: 0.8 };
// default direction (image space, y down) for joints the detector missed
const DEFAULT_DIR = { 1: [0, -1], 0: [0, -1], 14: [-0.4, -1], 15: [0.4, -1], 16: [-1, 0.2], 17: [1, 0.2], 2: [-1, 0], 5: [1, 0],
  3: [-0.2, 1], 6: [0.2, 1], 4: [-0.1, 1], 7: [0.1, 1], 8: [-1, 0], 11: [1, 0], 9: [0, 1], 12: [0, 1], 10: [0, 1], 13: [0, 1] };
const SYM = { 2: 5, 5: 2, 3: 6, 6: 3, 4: 7, 7: 4, 8: 11, 11: 8, 9: 12, 12: 9, 10: 13, 13: 10, 14: 15, 15: 14, 16: 17, 17: 16 };
// OpenPose limb colours (limb = child joint), joint colours
const LIMB_COLOR = { 2: [255, 0, 0], 5: [255, 85, 0], 3: [255, 170, 0], 4: [255, 255, 0], 6: [170, 255, 0], 7: [85, 255, 0],
  8: [0, 255, 0], 9: [0, 255, 85], 10: [0, 255, 170], 11: [0, 255, 255], 12: [0, 170, 255], 13: [0, 85, 255], 0: [0, 0, 255],
  14: [85, 0, 255], 16: [170, 0, 255], 15: [255, 0, 255], 17: [255, 0, 170], 1: [255, 255, 255] };
const KP = 0.3;
// Hand / face / foot points ride rigidly on a body joint: a hand on its wrist (rotate the wrist to turn
// the hand), the face on the nose (head), each foot on its ankle. COCO-WholeBody feet: left toes+heel
// first, then right.
const ATTACH = [
  { key: "face", anchor: 0 }, { key: "left_hand", anchor: 7 }, { key: "right_hand", anchor: 4 },
  { key: "feet", anchor: 13, from: 0, to: 3 }, { key: "feet", anchor: 10, from: 3, to: 6 },
];
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]];
// visit order: parents before children
const ORDER = [18, 1, 8, 11, 0, 2, 5, 9, 12, 14, 15, 3, 6, 10, 13, 16, 17, 4, 7];

const rgb = (c) => new THREE.Color(c[0] / 255, c[1] / 255, c[2] / 255);

/** 2D DWPose (normalized) -> world positions [x,y,z] for 19 joints (incl. pelvis). */
function lift(person, W, H) {
  const aspect = W / H;
  const toWorld = (p) => [(p[0] * 2 - 1) * aspect, -(p[1] * 2 - 1)];
  const b = person.body;
  const ok = (i) => b[i] && b[i][2] >= KP;
  const P = {};
  for (let i = 0; i < 18; i++) if (ok(i)) P[i] = toWorld(b[i]);
  if (P[8] && P[11]) P[18] = [(P[8][0] + P[11][0]) / 2, (P[8][1] + P[11][1]) / 2];
  else if (P[1]) P[18] = [P[1][0], P[1][1] - 0.5];
  else P[18] = [0, -0.1];
  if (!P[1]) P[1] = [P[18][0], P[18][1] + 0.5];
  const torso = Math.hypot(P[1][0] - P[18][0], P[1][1] - P[18][1]) || 0.5;
  const d2 = (a, c) => Math.hypot(a[0] - c[0], a[1] - c[1]);
  // Bone length: the longer of the observed left/right 2D lengths (a limb seen foreshortened on one
  // side gets depth from its counterpart). Average proportions are used only when neither side is
  // visible; using them as a floor invented depth for figures with long or stylised limbs.
  const len = (i) => {
    const par = PARENT[i], s = SYM[i];
    const seen = [];
    if (P[i] && P[par]) seen.push(d2(P[i], P[par]));
    if (s != null && P[s] && P[PARENT[s]]) seen.push(d2(P[s], P[PARENT[s]]));
    return seen.length ? Math.max(...seen) : CANON[i] * torso;
  };
  const W3 = { 18: [P[18][0], P[18][1], 0] };
  const estimated = new Set();
  for (const i of ORDER) {
    if (i === 18) continue;
    const par = W3[PARENT[i]];
    const L = len(i);
    if (P[i]) {
      const d = Math.hypot(P[i][0] - par[0], P[i][1] - par[1]);
      const dz = Math.sqrt(Math.max(0, L * L - d * d)) * (i <= 1 || i >= 14 ? 0 : 1);  // limbs default toward camera
      W3[i] = [P[i][0], P[i][1], par[2] + dz];
    } else {
      const [dx, dy] = DEFAULT_DIR[i];
      const n = Math.hypot(dx, dy);
      W3[i] = [par[0] + (dx / n) * L, par[1] - (dy / n) * L, par[2]];
      estimated.add(i);
    }
  }
  return { joints: W3, estimated: [...estimated] };
}

export function openPoseEditor({ pose, pose3d, title = "Edit pose in 3D", onSave, onClose }) {
  const W = pose.width, H = pose.height, aspect = W / H;
  const person = pose.people?.[0];
  if (!person && !pose3d) throw new Error("no person in this pose to edit");
  const start = pose3d ? { joints: pose3d.joints, estimated: pose3d.estimated || [] } : lift(person, W, H);

  // ---- DOM ----
  const root = document.createElement("div");
  root.className = "modal pose3d";
  root.innerHTML = `
    <div class="pose3d-wrap">
      <div class="pose3d-view"><canvas></canvas><div class="pose3d-frame-label">camera frame = output image (${W}×${H})</div></div>
      <div class="pose3d-panel">
        <h2>${title}</h2>
        <div class="hint"><b>Grab an arm or leg and drag it</b> to swing it (it moves in the screen plane; orbit the
          view to move it in depth). <b>Click a body part</b> for rotation rings: everything below it follows. Click the
          <b>head</b> to turn the head, the <b>chest</b> to turn or bend the upper body, the <b>hips</b> to turn the whole
          body, a <b>forearm</b> to twist the hand. Drag empty space to orbit, scroll to zoom, right-drag to pan.
          The view you leave is the camera used for the image.</div>
        <div class="hint"><span class="swatch" style="background:#e0a47c"></span> the person's right side
          <span class="swatch" style="background:#84a7da;margin-left:10px"></span> left side</div>
        <div class="sel">Selected: <b data-sel>none</b> <span class="hint" data-hover></span></div>
        <div class="row">
          <button class="btn small" data-mode="rotate">Rotate joint</button>
          <button class="btn small" data-mode="body">Move whole body</button>
        </div>
        <div class="row">
          <button class="btn small" data-act="flip">Flip depth</button>
          <button class="btn small" data-act="reset-joint">Reset joint</button>
          <button class="btn small" data-act="mirror">Copy pose to other side</button>
        </div>
        <div class="row">
          <button class="btn small" data-view="front">Front view</button>
          <button class="btn small" data-view="side">Side view</button>
          <button class="btn small" data-view="top">Top view</button>
          <button class="btn small" data-act="undo">Undo</button>
        </div>
        <div class="hint" data-est></div>
        <label class="hint"><input type="checkbox" data-opt="mannequin" checked> Show body</label>
        <label class="hint"><input type="checkbox" data-opt="skeleton"> Show skeleton (what the image model receives)</label>
        <label class="hint"><input type="checkbox" data-opt="depth"> <b>Experimental:</b> also send a depth map of the mannequin.
          In tests it didn't improve poses (strong settings make the person look like a mannequin), so it's off by default.</label>
        <div class="row"><button class="btn small" data-act="depth-preview">Preview depth map</button></div>
        <img data-depth-preview class="hidden" style="max-width:100%;max-height:220px;border:1px solid var(--line);border-radius:6px;align-self:flex-start">
        <div class="hint">Hands, face and feet keep the shape detected in the pose and ride on their joint: swing the
          arm and the hand follows.</div>
        <div class="row end" style="margin-top:auto">
          <button class="btn" data-act="cancel">Cancel</button>
          <button class="btn primary" data-act="save">Use this pose</button>
        </div>
        <div class="error" data-err></div>
      </div>
    </div>`;
  document.body.appendChild(root);
  const canvas = root.querySelector("canvas");
  const view = root.querySelector(".pose3d-view");
  const narrow = window.innerWidth <= 760;   // phone: the panel goes under the view
  const maxH = narrow ? window.innerHeight * 0.6 : Math.min(window.innerHeight * 0.86, 1000), maxW = narrow ? window.innerWidth - 24 : window.innerWidth - 420;
  let ch = maxH, cw = ch * aspect;
  if (cw > maxW) { cw = maxW; ch = cw / aspect; }
  view.style.width = `${cw}px`; view.style.height = `${ch}px`;

  // ---- three.js scene ----
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(cw, ch);
  renderer.setClearColor(0x101318);
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-aspect, aspect, 1, -1, 0.01, 100);
  camera.position.set(0, 0, 10);
  const orbit = new OrbitControls(camera, canvas);
  orbit.target.set(0, 0, 0);
  orbit.enableDamping = false;
  scene.add(new THREE.AmbientLight(0xffffff, 0.45));
  scene.add(new THREE.HemisphereLight(0xffffff, 0x3a4250, 0.7));
  const sun = new THREE.DirectionalLight(0xffffff, 1.1); sun.position.set(2, 3, 5); scene.add(sun);
  const rim = new THREE.DirectionalLight(0xffffff, 0.35); rim.position.set(-3, 1, -4); scene.add(rim);

  // ---- rig ----
  const objs = {};                    // joint index -> Object3D (FK chain)
  const spheres = [];                 // pickable
  const restLocal = {};               // for "reset joint"
  const sphereGeo = new THREE.SphereGeometry(0.022, 16, 12);
  const boneMeshes = {};              // child index -> mesh (lives in parent's frame)

  function makeBone(child) {
    const par = objs[PARENT[child]];
    if (boneMeshes[child]) { par.remove(boneMeshes[child]); boneMeshes[child].geometry.dispose(); }
    const v = objs[child].position.clone();
    const L = v.length();
    if (L < 1e-6) return;
    const geo = new THREE.CylinderGeometry(0.012, 0.012, L, 10);
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: rgb(LIMB_COLOR[child] || [200, 200, 200]), transparent: true, opacity: 0.85 }));
    mesh.position.copy(v.clone().multiplyScalar(0.5));
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v.clone().normalize());
    mesh.layers.set(2);
    par.add(mesh);
    boneMeshes[child] = mesh;
    makeBody(child);
  }

  // ---- mannequin: an articulated human body on the rig ----
  // Every part is a child of a joint's Object3D, so it moves exactly with the skeleton that is sent to the
  // image model. Layer 1: drawn in the editor and the only thing the depth camera sees. The skeleton itself
  // (spheres, sticks, hand/face points) is on layer 2, hidden by default. Colour tells the sides apart:
  // the person's right side is warm, the left side cool. Each mesh carries `pick`: the joint that grabbing
  // it moves (a limb part swings its bone; head, chest, shoulders and hips open rotation rings).
  const Y = new THREE.Vector3(0, 1, 0);
  const RIGHT = new Set([2, 3, 4, 8, 9, 10, 14, 16]), LEFT = new Set([5, 6, 7, 11, 12, 13, 15, 17]);
  const sideOf = (i) => RIGHT.has(i) ? "right" : LEFT.has(i) ? "left" : "center";
  const SIDE_COLOR = { right: 0xe0a47c, left: 0x84a7da, center: 0xcfc8bc, dark: 0x2a2a30, hair: 0x4b3a30 };
  const MAT = {}, HI = {};
  for (const [k, c] of Object.entries(SIDE_COLOR)) {
    MAT[k] = new THREE.MeshStandardMaterial({ color: c, roughness: 0.8, metalness: 0 });
    HI[k] = new THREE.MeshStandardMaterial({ color: c, roughness: 0.8, metalness: 0, emissive: 0xffd34d, emissiveIntensity: 0.35 });
  }
  function setBodyOpacity(o) {
    for (const m of [...Object.values(MAT), ...Object.values(HI)]) { m.transparent = o < 1; m.opacity = o; m.depthWrite = o >= 1; m.needsUpdate = true; }
  }
  const bodyMeshes = {};           // part key -> Object3D (mesh or group)
  const T = () => restLocal[1].length();   // torso length: the unit for body sizes
  function putBody(key, parent, obj, pick, ring = pick) {   // pick: joint a drag moves; ring: joint a click rotates
    const old = bodyMeshes[key];
    if (old) { old.parent?.remove(old); old.traverse((o) => o.geometry?.dispose()); }
    obj.traverse((o) => { o.layers.set(1); Object.assign(o.userData, { pick, ring, part: String(key) }); });
    parent.add(obj);
    bodyMeshes[key] = obj;
    refreshHighlight();
  }
  function part(geo, side) { const m = new THREE.Mesh(geo, MAT[side]); m.userData.side = side; return m; }
  function seg(a, b, r0, r1, side, cap = true) {   // tapered segment a -> b (radius r0 -> r1), rounded end at b
    const g = new THREE.Group(), v = b.clone().sub(a), L = v.length();
    if (L < 1e-6) return g;
    const c = part(new THREE.CylinderGeometry(r1, r0, L, 18), side);
    c.position.copy(a.clone().add(v.clone().multiplyScalar(0.5)));
    c.quaternion.setFromUnitVectors(Y, v.clone().normalize());
    g.add(c);
    if (cap) { const s = part(new THREE.SphereGeometry(r1, 16, 12), side); s.position.copy(b); g.add(s); }
    return g;
  }
  function ellipsoid(r, side) { const m = part(new THREE.SphereGeometry(1, 28, 18), side); m.scale.set(r[0], r[1], r[2]); return m; }
  function frame(across, up) {     // orientation with y exactly along `up` (the part's length), x as close to `across` as possible
    const Yn = up.clone().normalize();
    let X = across.clone().sub(Yn.clone().multiplyScalar(across.dot(Yn)));
    if (X.length() < 1e-6) X = new THREE.Vector3(1, 0, 0).sub(Yn.clone().multiplyScalar(Yn.x));
    if (X.length() < 1e-6) X = new THREE.Vector3(0, 0, 1);
    X.normalize();
    const Z = new THREE.Vector3().crossVectors(X, Yn);
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(X, Yn, Z));
  }
  const inFrameOf = (v, o) => v.clone().applyQuaternion(o.quaternion.clone().invert());   // parent-frame vector -> o's frame
  const ZERO = () => new THREE.Vector3();

  const LIMB_R = { 3: [0.085, 0.065], 6: [0.085, 0.065], 4: [0.065, 0.048], 7: [0.065, 0.048],
    9: [0.13, 0.085], 12: [0.13, 0.085], 10: [0.085, 0.058], 13: [0.085, 0.058] };
  function makeBody(child) {
    if (!restLocal[1] || ORDER.some((i) => !objs[i])) return;
    const t = T();
    if (LIMB_R[child]) {
      const [a, b] = LIMB_R[child];
      putBody(child, objs[PARENT[child]], seg(ZERO(), objs[child].position, a * t, b * t, sideOf(child)), child, PARENT[child]);
    } else if (child === 2 || child === 5) {       // trapezius from the neck to a round shoulder
      putBody(child, objs[1], seg(ZERO(), objs[child].position, 0.055 * t, 0.078 * t, sideOf(child)), child);
      makeTrunk();
    } else if (child === 1 || child === 8 || child === 11) {
      makeTrunk();
    } else if (child === 0 || child >= 14) {
      makeHead();
    }
  }
  // Torso: one smooth body-shaped surface (hips, waist, chest, shoulders) from a width/depth profile along
  // pelvis -> neck (h = 0 at the pelvis joint, 1 at the neck). It is cut at the waist: the lower half rides on
  // the pelvis, the upper half on the neck joint, so turning the chest twists at the waist like a mannequin.
  function profile(pts, h) {
    for (let k = 1; k < pts.length; k++) if (h <= pts[k][0]) {
      const [h0, v0] = pts[k - 1], [h1, v1] = pts[k], u = (h - h0) / (h1 - h0);
      return v0 + (v1 - v0) * (u * u * (3 - 2 * u));     // smoothstep between profile points
    }
    return pts.at(-1)[1];
  }
  // geometry in a frame with y up from the pelvis, origin at h = 0. `tuck`: the end at the waist cut ("top" or
  // "bottom") narrows a little, so it stays inside the other half when the chest turns against the hips.
  function torsoPiece(h0, h1, L, wx, dz, tuck) {
    const geo = new THREE.CylinderGeometry(1, 1, 1, 32, 24);
    const pos = geo.attributes.position;
    for (let k = 0; k < pos.count; k++) {
      const u = pos.getY(k) + 0.5, h = h0 + u * (h1 - h0);
      const e = tuck === "top" ? u : 1 - u, f = 1 - 0.14 * Math.max(0, (e - 0.75) / 0.25) ** 2;
      pos.setXYZ(k, pos.getX(k) * profile(wx, h) * f, h * L, pos.getZ(k) * profile(dz, h) * f);
    }
    geo.computeVertexNormals();
    return geo;
  }
  function makeTrunk() {
    const t = T();
    const up = objs[1].position.clone(), L = up.length();                 // pelvis -> neck, pelvis frame
    const upN = inFrameOf(up, objs[1]);                                    // the same, neck frame
    const sh = objs[5].position.clone().sub(objs[2].position);            // right -> left shoulder, neck frame
    const hp = objs[11].position.clone().sub(objs[8].position);           // right -> left hip, pelvis frame
    const shW = Math.max(sh.length(), 0.45 * t), hipW = Math.max(hp.length(), 0.32 * t);
    const shDir = sh.length() > 1e-4 ? sh : new THREE.Vector3(1, 0, 0), hpDir = hp.length() > 1e-4 ? hp : new THREE.Vector3(1, 0, 0);
    const wx = [[-0.16, hipW * 0.35], [-0.06, hipW * 0.68], [0.08, hipW * 0.78], [0.3, hipW * 0.66], [0.5, (shW * 0.42 + hipW * 0.6) / 2],
      [0.72, shW * 0.45], [0.88, shW * 0.5], [0.97, shW * 0.36], [1.04, 0.07 * t]];
    const dz = [[-0.16, 0.08 * t], [-0.04, 0.15 * t], [0.12, 0.155 * t], [0.4, 0.13 * t], [0.7, 0.165 * t], [0.9, 0.14 * t], [1.04, 0.06 * t]];
    const lower = part(torsoPiece(-0.16, 0.6, L, wx, dz, "top"), "center");
    lower.quaternion.copy(frame(hpDir, up));
    putBody("trunk", objs[PELVIS], lower, PELVIS);
    const upper = part(torsoPiece(0.4, 1.04, L, wx, dz, "bottom"), "center");
    upper.position.copy(upN.clone().normalize().multiplyScalar(-L));       // its origin (h = 0) sits at the pelvis
    upper.quaternion.copy(frame(shDir, upN));
    putBody("chest", objs[1], upper, 1);
  }
  function makeHead() {
    const t = T(), nose = objs[0];
    // neck: from the neck joint towards the nose
    putBody("neck", objs[1], seg(ZERO(), objs[0].position.clone().multiplyScalar(0.8), 0.095 * t, 0.085 * t, "center", false), 0);
    // Head frame, from the rest pose (all frames were world-aligned when the rig was built, so this stays put in
    // the nose frame and turns with it): `up` = the torso's up, so the head sits upright on the body (the lifted
    // nose depth is too unreliable for the head's pitch); `across` = the ear line (else the eyes) for its turn.
    const earR = restLocal[14].clone().add(restLocal[16]), earL = restLocal[15].clone().add(restLocal[17]);
    let across = earL.clone().sub(earR);
    if (across.length() < 0.05 * t) across = restLocal[15].clone().sub(restLocal[14]);
    if (across.length() < 1e-4) across = new THREE.Vector3(1, 0, 0);
    let up = restLocal[1].clone().normalize();
    across = across.sub(up.clone().multiplyScalar(across.dot(up)));
    if (across.length() < 1e-4) across = new THREE.Vector3(1, 0, 0);
    across.normalize();
    const fwd = new THREE.Vector3().crossVectors(across, up).normalize();   // the way the face looks
    const q = frame(across, up);
    const at = (x, y, z) => across.clone().multiplyScalar(x * t).add(up.clone().multiplyScalar(y * t)).add(fwd.clone().multiplyScalar(z * t));
    const g = new THREE.Group();
    const skull = ellipsoid([0.15 * t, 0.19 * t, 0.175 * t], "center");
    skull.position.copy(at(0, 0.07, -0.13)); skull.quaternion.copy(q); g.add(skull);
    const jaw = ellipsoid([0.11 * t, 0.1 * t, 0.12 * t], "center");
    jaw.position.copy(at(0, -0.07, -0.07)); jaw.quaternion.copy(q); g.add(jaw);
    const noseTip = part(new THREE.ConeGeometry(0.025 * t, 0.06 * t, 12), "center");
    noseTip.position.copy(at(0, 0.0, 0.065)); noseTip.quaternion.setFromUnitVectors(Y, fwd); g.add(noseTip);
    const hair = ellipsoid([0.158 * t, 0.17 * t, 0.17 * t], "hair");    // back and top: tells front from back at a glance
    hair.position.copy(at(0, 0.12, -0.17)); hair.quaternion.copy(q); g.add(hair);
    for (const [x, side] of [[-0.05, "right"], [0.05, "left"]]) {
      const eye = part(new THREE.SphereGeometry(0.024 * t, 12, 10), "dark");
      eye.position.copy(at(x, 0.06, 0.03)); g.add(eye);
      const ear = ellipsoid([0.02 * t, 0.045 * t, 0.03 * t], side);
      ear.position.copy(at(x * 3, 0.05, -0.13)); ear.quaternion.copy(q); g.add(ear);
    }
    putBody("head", nose, g, 0);
  }
  function makeHands() {
    const t = T();
    for (const [wrist, key] of [[4, "right_hand"], [7, "left_hand"]]) {
      const side = sideOf(wrist), g = groups.find((x) => x.key === key);
      const P = (k) => g.local[k], ok = (k) => g && g.conf[k] >= KP;
      const out = new THREE.Group();
      if (g && [0, 5, 9, 13, 17].every(ok)) {
        const base = [0, 5, 9, 13, 17].map(P);
        const c = base.reduce((a, b) => a.clone().add(b)).multiplyScalar(1 / 5);
        const across = P(17).clone().sub(P(5)), along = P(9).clone().sub(P(0));
        const palm = ellipsoid([Math.max(across.length() * 0.62, 0.03 * t), Math.max(along.length() * 0.55, 0.035 * t), 0.024 * t], side);
        palm.position.copy(c); palm.quaternion.copy(frame(across, along)); out.add(palm);
        out.add(seg(ZERO(), P(0), 0.045 * t, 0.04 * t, side));   // the detected hand may sit a little off the wrist joint
        for (const chain of [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]) {
          const r = (chain[0] === 1 ? 0.019 : 0.015) * t;
          let prev = chain[0] === 1 ? 0 : chain[0];
          for (const k of chain[0] === 1 ? chain : chain.slice(1)) {
            if (!ok(prev) || !ok(k)) break;
            out.add(seg(P(prev), P(k), r, r * 0.9, side));
            prev = k;
          }
        }
      } else {                       // hand not seen: a mitten along the forearm
        const dir = objs[wrist].position.clone().normalize();
        out.add(seg(ZERO(), dir.multiplyScalar(0.15 * t), 0.045 * t, 0.04 * t, side));
      }
      putBody("hand" + wrist, objs[wrist], out, wrist);
    }
  }
  function makeFeet() {
    const t = T();
    for (const [ankle, from] of [[13, 0], [10, 3]]) {
      const side = sideOf(ankle), g = groups.find((x) => x.key === "feet" && x.from === from);
      const ok = (k) => g && g.conf[k] >= KP;
      let heel, toes, across;
      if (g && ok(0) && ok(2)) {     // COCO-WholeBody foot: big toe, small toe, heel
        heel = g.local[2].clone(); toes = ok(1) ? g.local[0].clone().add(g.local[1]).multiplyScalar(0.5) : g.local[0].clone();
        across = ok(1) ? g.local[1].clone().sub(g.local[0]) : null;
      } else {
        heel = new THREE.Vector3(0, -0.06 * t, -0.04 * t); toes = new THREE.Vector3(0, -0.08 * t, 0.2 * t);
      }
      const along = toes.clone().sub(heel);
      if (!across || across.length() < 1e-4) across = new THREE.Vector3().crossVectors(along, Y);
      if (across.length() < 1e-4) across = new THREE.Vector3(1, 0, 0);
      const foot = ellipsoid([0.045 * t, Math.max(along.length() * 0.58, 0.05 * t), 0.04 * t], side);
      foot.position.copy(heel.clone().add(toes).multiplyScalar(0.5));
      foot.quaternion.copy(frame(across, along));
      const out = new THREE.Group(); out.add(foot);
      out.add(seg(ZERO(), heel.clone().add(along.clone().multiplyScalar(0.25)), 0.045 * t, 0.04 * t, side));   // ankle -> foot
      putBody("foot" + ankle, objs[ankle], out, ankle);
    }
  }
  function makeExtremities() { makeHead(); makeHands(); makeFeet(); }

  // hover / selection highlight on the mannequin: the hovered part, and the parts the selected joint turns
  let hover = null, selectedRef = () => null;
  function refreshHighlight() {
    const sel = selectedRef();
    for (const o of Object.values(bodyMeshes)) o.traverse((m) => {
      if (!m.isMesh || !m.userData.side) return;
      const on = (hover && m.userData.part === hover.part) || (sel != null && m.userData.ring === sel);
      m.material = (on && !["dark", "hair"].includes(m.userData.side) ? HI : MAT)[m.userData.side];
    });
  }

  function build(joints) {
    for (const i of ORDER) {
      const o = new THREE.Object3D();
      o.name = NAMES[i];
      o.userData.index = i;
      const w = new THREE.Vector3(...joints[i]);
      if (i === PELVIS) { o.position.copy(w); scene.add(o); }
      else { const pw = new THREE.Vector3(...joints[PARENT[i]]); o.position.copy(w.sub(pw)); objs[PARENT[i]].add(o); }
      objs[i] = o;
      restLocal[i] = o.position.clone();
      const s = new THREE.Mesh(sphereGeo, new THREE.MeshStandardMaterial({ color: i === PELVIS ? 0xffffff : rgb(LIMB_COLOR[i] || [255, 255, 255]) }));
      s.userData.index = i;
      s.layers.set(2);
      o.add(s);
      spheres.push(s);
    }
    for (const i of ORDER) if (i !== PELVIS) makeBone(i);
  }
  build(start.joints);

  // ---- attached points (hands, face, feet) ----
  // Each group: points in the anchor joint's local frame + their detector confidence. Built from the 2D
  // detection (at the anchor's depth) or from a saved 3D pose.
  const groups = [];   // {key, anchor, from, conf[], local Vector3[], obj}
  const toWorld2 = (p) => [(p[0] * 2 - 1) * aspect, -(p[1] * 2 - 1)];
  function addGroup(g, worldPts, conf) {
    const anchor = objs[g.anchor];
    const aw = new THREE.Vector3(...start.joints[g.anchor]);
    const local = worldPts.map((w) => new THREE.Vector3(...w).sub(aw));
    const vis = local.map((_, k) => conf[k] >= KP);
    const pos = [], col = [];
    const color = g.key === "face" ? [1, 1, 1] : g.key === "feet" ? [0.6, 0.8, 1] : [0.35, 0.6, 1];
    local.forEach((v, k) => { if (vis[k]) { pos.push(v.x, v.y, v.z); col.push(...color); } });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    const pts = new THREE.Points(geo, new THREE.PointsMaterial({ size: g.key === "face" ? 3 : 4, sizeAttenuation: false, vertexColors: true }));
    pts.layers.set(2);
    anchor.add(pts);
    if (g.key.endsWith("hand")) {  // draw the hand's bones too, so its orientation is readable
      const seg = [];
      for (const [a, b] of HAND_EDGES) if (vis[a] && vis[b]) seg.push(local[a].x, local[a].y, local[a].z, local[b].x, local[b].y, local[b].z);
      const lg = new THREE.BufferGeometry(); lg.setAttribute("position", new THREE.Float32BufferAttribute(seg, 3));
      const ls = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x5b9bff }));
      ls.layers.set(2);
      anchor.add(ls);
    }
    groups.push({ ...g, conf, local });
  }
  if (pose3d?.attach) {
    for (const g of pose3d.attach) addGroup(g, g.points.map((p) => p.slice(0, 3)), g.points.map((p) => p[3]));
  } else if (person) {
    for (const g of ATTACH) {
      const src = (person[g.key] || []).slice(g.from ?? 0, g.to ?? undefined);
      if (!src.length) continue;
      const az = start.joints[g.anchor][2];
      addGroup(g, src.map((p) => [...toWorld2(p), az]), src.map((p) => p[2]));
    }
  }
  makeExtremities();
  camera.layers.enable(1);   // mannequin visible by default; the skeleton (layer 2) only on request

  if (start.estimated.length)
    root.querySelector("[data-est]").textContent = `Not visible in the source, placed at a default position: ${start.estimated.map((i) => NAMES[i]).join(", ")}.`;

  // ground grid at the lowest ankle, as an orientation cue
  scene.updateMatrixWorld(true);
  const footY = Math.min(...[10, 13].map((i) => objs[i].getWorldPosition(new THREE.Vector3()).y));
  const grid = new THREE.GridHelper(4, 20, 0x334055, 0x222a36);
  grid.position.y = footY - 0.02;
  scene.add(grid);

  if (pose3d?.camera) {
    camera.position.fromArray(pose3d.camera.position);
    camera.quaternion.fromArray(pose3d.camera.quaternion);
    camera.zoom = pose3d.camera.zoom ?? 1;
    orbit.target.fromArray(pose3d.camera.target ?? [0, 0, 0]);
    camera.updateProjectionMatrix();
  }

  // ---- selection + gizmo ----
  const gizmo = new TransformControls(camera, canvas);
  gizmo.setSpace("local");
  gizmo.setSize(0.8);
  scene.add(gizmo.getHelper());
  gizmo.addEventListener("dragging-changed", (e) => { orbit.enabled = !e.value; if (e.value) pushUndo(); });
  let selected = null, mode = "rotate";
  selectedRef = () => selected;
  const selLabel = root.querySelector("[data-sel]");
  function select(i) {
    selected = i;
    for (const s of spheres) s.scale.setScalar(s.userData.index === i ? 1.7 : 1);
    refreshHighlight();
    if (i == null) { gizmo.detach(); selLabel.textContent = "none"; return; }
    if (mode === "body") { gizmo.setMode("translate"); gizmo.attach(objs[PELVIS]); selLabel.textContent = "whole body"; return; }
    gizmo.setMode("rotate");
    gizmo.attach(objs[i]);
    selLabel.textContent = `${NAMES[i]}${RING_DOES[i] ? ` — the rings ${RING_DOES[i]}` : ""}`;
  }
  // Picking + direct dragging. Grabbing a joint and dragging it swings the bone that ends at it (the
  // parent joint rotates so the bone points at the cursor, in the camera plane; lengths never change).
  // Joints hanging off the neck/pelvis (shoulders, hips, head) use the rotation rings instead, because
  // aiming them would rotate the whole upper/lower body.
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  ray.layers.enableAll();
  const NO_AIM = new Set([1, 0, 2, 5, 8, 11, 14, 15, 16, 17, PELVIS]);
  const PART = { 0: "head", neck: "neck", head: "head", chest: "chest", trunk: "hips", 2: "shoulder", 5: "shoulder",
    3: "upper arm", 6: "upper arm", 4: "forearm", 7: "forearm", hand4: "hand", hand7: "hand", 9: "thigh", 12: "thigh",
    10: "shin", 13: "shin", foot10: "foot", foot13: "foot" };
  const RING_DOES = { 0: "turns the head", 1: "turns or bends the upper body", [PELVIS]: "turns the whole body",
    2: "moves the upper arm", 5: "moves the upper arm", 3: "bends the elbow", 6: "bends the elbow", 4: "turns the hand",
    7: "turns the hand", 8: "moves the thigh", 11: "moves the thigh", 9: "bends the knee", 12: "bends the knee",
    10: "turns the foot", 13: "turns the foot" };
  const sideWord = (i) => RIGHT.has(i) ? "right " : LEFT.has(i) ? "left " : "";
  const partName = (h) => h.part != null ? sideWord(h.pick) + (PART[h.part] || h.part) : NAMES[h.pick];
  function pickables() {
    const out = [];
    if (camera.layers.isEnabled(2)) out.push(...spheres);
    if (camera.layers.isEnabled(1))
      for (const o of Object.values(bodyMeshes)) o.traverse((m) => { if (m.isMesh && m.userData.pick != null) out.push(m); });
    return out;
  }
  const pickInfo = (hit) => {
    if (!hit) return null;
    const u = hit.object.userData;
    return u.pick != null ? { pick: u.pick, ring: u.ring, part: u.part } : { pick: u.index, ring: u.index, part: null };
  };
  let downAt = null, aim = null, lastPick = null;   // lastPick: the bone the user last clicked (for Flip depth)
  const setRay = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
  };
  const hoverLabel = root.querySelector("[data-hover]");
  function setHover(h) {
    if (h?.part === hover?.part && h?.pick === hover?.pick) return;
    hover = h;
    refreshHighlight();
    canvas.style.cursor = !h ? "" : NO_AIM.has(h.pick) ? "pointer" : "grab";
    hoverLabel.textContent = !h ? "" : `${partName(h)}: ${NO_AIM.has(h.pick) ? "" : "drag to swing, "}click for rings (${RING_DOES[h.ring] || "rotate"})`;
  }
  // Capture phase, so this runs before the gizmo's own handler: a press directly on a body part other than
  // the selected one belongs to that part, even if the selected joint's rings overlap it.
  // Dragging a limb part swings the bone it belongs to around its parent joint, in the camera plane: the
  // grabbed point follows the cursor and bone lengths never change. Head, chest, shoulders and hips would
  // swing the whole upper/lower body that way, so they use the rotation rings instead.
  canvas.addEventListener("pointerdown", (e) => {
    downAt = [e.clientX, e.clientY];
    if (e.button !== 0) return;
    if (gizmo.object && gizmo.axis !== null) return;              // on one of the selected joint's rings: the gizmo's
    setRay(e);
    const hit = ray.intersectObjects(pickables(), false)[0];
    const h = pickInfo(hit), i = h?.pick;
    if (i == null) return;                                        // empty space: orbit
    gizmo.enabled = false;                                        // re-enabled on pointerup
    if (NO_AIM.has(i)) return;
    const par = objs[PARENT[i]];
    // lever: the grabbed point projected on the bone, at least half its length (a grab near the parent
    // joint would make the swing jumpy)
    const bone = objs[i].position.clone(), L = bone.length(), dir = bone.clone().normalize();
    const along = Math.max(par.worldToLocal(hit.point.clone()).dot(dir), 0.5 * L);
    aim = { i, ring: h.ring, grab: dir.multiplyScalar(along),
      plane: new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), hit.point.clone()) };
    orbit.enabled = false;
    canvas.style.cursor = "grabbing";
    pushUndo();
  }, true);
  canvas.addEventListener("pointermove", (e) => {
    setRay(e);
    if (!aim) {
      if (e.buttons === 0) setHover(pickInfo(ray.intersectObjects(pickables(), false)[0]));
      return;
    }
    const target = ray.ray.intersectPlane(aim.plane, new THREE.Vector3());
    if (!target) return;
    const par = objs[PARENT[aim.i]];
    const pw = par.getWorldPosition(new THREE.Vector3());
    const cur = par.localToWorld(aim.grab.clone()).sub(pw).normalize();
    const want = target.sub(pw).normalize();
    const dq = new THREE.Quaternion().setFromUnitVectors(cur, want);            // world-space delta
    const pq = par.getWorldQuaternion(new THREE.Quaternion());
    const ppq = par.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
    par.quaternion.copy(ppq.multiply(dq.multiply(pq)));
    par.updateMatrixWorld(true);
  });
  canvas.addEventListener("pointerleave", () => { if (!aim) setHover(null); });
  canvas.addEventListener("pointerup", (e) => {
    const moved = downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4;
    const gizmoWasOff = !gizmo.enabled;
    gizmo.enabled = true;
    if (aim) { const r = aim.ring; lastPick = aim.i; aim = null; orbit.enabled = true; canvas.style.cursor = "grab"; if (!moved) undoStack.pop(); select(r); return; }
    if (!downAt || moved || (gizmo.dragging && !gizmoWasOff)) return;
    setRay(e);
    const h = pickInfo(ray.intersectObjects(pickables(), false)[0]);
    if (h) { lastPick = h.pick; select(h.ring); }
    else if (gizmo.axis === null) select(mode === "body" ? PELVIS : null);   // click on empty space deselects
  });

  // ---- undo ----
  const undoStack = [];
  const snapshot = () => ({ q: Object.fromEntries(ORDER.map((i) => [i, objs[i].quaternion.toArray()])),
    p: Object.fromEntries(ORDER.map((i) => [i, objs[i].position.toArray()])) });
  function pushUndo() { undoStack.push(snapshot()); if (undoStack.length > 50) undoStack.shift(); }
  function restore(s) {
    for (const i of ORDER) { objs[i].quaternion.fromArray(s.q[i]); objs[i].position.fromArray(s.p[i]); }
    for (const i of ORDER) if (i !== PELVIS) makeBone(i);
  }

  // ---- panel actions ----
  const err = root.querySelector("[data-err]");
  root.querySelectorAll("[data-mode]").forEach((b) => b.onclick = () => {
    mode = b.dataset.mode;
    root.querySelectorAll("[data-mode]").forEach((x) => x.classList.toggle("primary", x === b));
    select(mode === "body" ? PELVIS : selected);
  });
  root.querySelector('[data-mode="rotate"]').classList.add("primary");
  const views = { front: [0, 0, 10], side: [10, 0, 0], top: [0, 10, 0.001] };
  root.querySelectorAll("[data-view]").forEach((b) => b.onclick = () => {
    camera.position.fromArray(views[b.dataset.view]); camera.zoom = 1; orbit.target.set(0, 0, 0);
    camera.up.set(0, 1, 0); camera.lookAt(0, 0, 0); camera.updateProjectionMatrix(); orbit.update();
  });
  root.querySelector('[data-act="flip"]').onclick = () => {
    const j = lastPick ?? selected;   // the clicked part's bone (e.g. the forearm), not the joint its rings turn
    if (j == null || j === PELVIS) { err.textContent = "Click a body part first (not the hips)."; return; }
    err.textContent = ""; pushUndo();
    objs[j].position.z *= -1;  // mirror the bone's depth relative to its parent
    makeBone(j);
  };
  root.querySelector('[data-act="reset-joint"]').onclick = () => {
    if (selected == null) return;
    pushUndo(); objs[selected].quaternion.identity(); if (selected !== PELVIS) objs[selected].position.copy(restLocal[selected]);
    if (selected !== PELVIS) makeBone(selected);
  };
  root.querySelector('[data-act="mirror"]').onclick = () => {
    if (selected == null || SYM[selected] == null) { err.textContent = "Select an arm or leg part on one side first."; return; }
    err.textContent = ""; pushUndo();
    // copy the selected side's joint rotations down the chain to the other side, mirrored across x = 0
    const chain = (i) => { const out = [i]; for (const [c, p] of Object.entries(PARENT)) if (+p === i) out.push(...chain(+c)); return out; };
    for (const i of chain(selected)) {
      const j = SYM[i]; if (j == null) continue;
      const q = objs[i].quaternion; objs[j].quaternion.set(q.x, -q.y, -q.z, q.w);
      const p = objs[i].position; objs[j].position.set(-p.x, p.y, p.z); makeBone(j);
    }
  };
  root.querySelector('[data-act="undo"]').onclick = () => { const s = undoStack.pop(); if (s) restore(s); };

  // ---- depth map ----
  // Same camera as the editor view, mannequin only (layer 1), near = white, far = dark, background black:
  // the usual depth-map convention. near/far hug the body so the depth range uses the whole grey scale.
  let depthRenderer = null;
  const depthMat = new THREE.MeshDepthMaterial();
  function renderDepth() {
    scene.updateMatrixWorld(true);
    if (!depthRenderer) {
      depthRenderer = new THREE.WebGLRenderer({ canvas: document.createElement("canvas"), antialias: true, preserveDrawingBuffer: true });
      depthRenderer.setClearColor(0x000000, 1);
    }
    depthRenderer.setPixelRatio(1);
    depthRenderer.setSize(W, H, false);
    const cam = camera.clone();
    cam.layers.set(1);
    cam.updateMatrixWorld(true);
    const inv = cam.matrixWorld.clone().invert(), box = new THREE.Box3();
    Object.values(bodyMeshes).forEach((m) => box.expandByObject(m));
    const d = [];
    for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z])
      d.push(-new THREE.Vector3(x, y, z).applyMatrix4(inv).z);
    const dmin = Math.min(...d), dmax = Math.max(...d);
    cam.near = Math.max(0.001, dmin - 0.01);
    cam.far = dmax + (dmax - dmin) * 0.4;   // farthest body part stays dark grey, not background black
    cam.updateProjectionMatrix();
    scene.overrideMaterial = depthMat;
    depthRenderer.render(scene, cam);
    scene.overrideMaterial = null;
    return depthRenderer.domElement.toDataURL("image/png");
  }
  // body and skeleton toggles; with both on, the body turns see-through so the skeleton shows
  const showBody = root.querySelector('[data-opt="mannequin"]'), showSkel = root.querySelector('[data-opt="skeleton"]');
  function applyVisibility() {
    if (!showBody.checked && !showSkel.checked) showSkel.checked = true;   // never an empty view
    showBody.checked ? camera.layers.enable(1) : camera.layers.disable(1);
    showSkel.checked ? camera.layers.enable(2) : camera.layers.disable(2);
    setBodyOpacity(showSkel.checked ? 0.35 : 1);
    setHover(null);
  }
  showBody.onchange = applyVisibility; showSkel.onchange = applyVisibility;
  root.querySelector('[data-act="depth-preview"]').onclick = () => {
    const img = root.querySelector("[data-depth-preview]"); img.src = renderDepth(); img.classList.remove("hidden");
  };

  // ---- export ----
  function exportPose() {
    scene.updateMatrixWorld(true);
    const body = [], joints = {};
    for (let i = 0; i < 18; i++) {
      const w = objs[i].getWorldPosition(new THREE.Vector3());
      joints[i] = w.toArray();
      const p = w.clone().project(camera);
      body.push([(p.x + 1) / 2, (1 - p.y) / 2, 1.0]);
    }
    joints[PELVIS] = objs[PELVIS].getWorldPosition(new THREE.Vector3()).toArray();
    // attached points: anchor's current world transform applied to their local offsets
    const out2d = { face: [], left_hand: [], right_hand: [], feet: [] }, attach = [];
    for (const g of groups) {
      const m = objs[g.anchor].matrixWorld;
      const world = g.local.map((v) => v.clone().applyMatrix4(m));
      for (let k = 0; k < world.length; k++) {
        const p = world[k].clone().project(camera);
        out2d[g.key].push([(p.x + 1) / 2, (1 - p.y) / 2, g.conf[k]]);   // hidden points keep their low confidence
      }
      attach.push({ key: g.key, anchor: g.anchor, from: g.from, to: g.to,
        points: world.map((w, k) => [...w.toArray(), g.conf[k]]) });
    }
    const inFrame = (b) => b[0] >= 0 && b[0] <= 1 && b[1] >= 0 && b[1] <= 1;
    const inside = body.filter(inFrame).length;
    const extraOutside = Object.values(out2d).flat().filter((b) => b[2] >= KP && !inFrame(b)).length;
    const xs = body.map((b) => b[0]), ys = body.map((b) => b[1]);
    return {
      pose: { width: W, height: H, people: [{ body, ...out2d, score: 1,
        box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] }] },
      pose3d: { joints, attach, estimated: start.estimated, aspect,
        camera: { position: camera.position.toArray(), quaternion: camera.quaternion.toArray(), zoom: camera.zoom,
          target: orbit.target.toArray() } },
      inside, extraOutside,
      depth_png_b64: root.querySelector('[data-opt="depth"]').checked ? renderDepth().split(",")[1] : null,
    };
  }

  let alive = true;
  const close = () => {   // the window always goes away, even if freeing a GPU resource fails
    alive = false;
    try { gizmo.dispose(); orbit.dispose(); renderer.dispose(); depthRenderer?.dispose(); }
    catch (e) { console.warn("pose editor cleanup:", e); }
    finally { root.remove(); onClose?.(); }
  };
  root.querySelector('[data-act="cancel"]').onclick = close;
  root.querySelector('[data-act="save"]').onclick = async () => {
    const out = exportPose();
    if (out.inside < 18 || out.extraOutside) {
      err.textContent = `${18 - out.inside} joint(s) and ${out.extraOutside} hand/face/foot point(s) are outside the camera frame. ` +
        "Zoom out (scroll) or pan (right-drag) so the whole figure is inside.";
      return;
    }
    const btn = root.querySelector('[data-act="save"]'); btn.disabled = true; btn.textContent = "Saving…";
    try { await onSave(out); close(); }
    catch (e) { err.textContent = e.message; btn.disabled = false; btn.textContent = "Use this pose"; }
  };

  (function loop() { if (!alive) return; orbit.update(); renderer.render(scene, camera); requestAnimationFrame(loop); })();
  return { close, exportPose };
}
