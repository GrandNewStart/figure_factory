"""Build browser assets from the owner-downloaded SMPL-X model files (one-time, offline).

Input:  models/smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz   (SMPL-X v1.x, research licence; never redistributed)
Output: models/smplx/build/body_<gender>.glb   skinned mesh, 55 joints, 10 shape morph targets
        models/smplx/build/body_<gender>.json  joint names/parents/rest positions, joint offsets per shape
                                               coefficient, relaxed-hand means, 68 face landmarks, keypoint vertex ids, source hash

The npz files are read with allow_pickle=False (their two object arrays, part2num/joint2num, are not needed).
glTF conventions: metres, +Y up, the body faces +Z (SMPL-X's own frame). Each joint node's rest translation is
its offset from its parent; inverse bind matrices are pure translations, so the rest pose is identity rotations.
Shape: the first NUM_BETAS shape directions become morph targets. Joint positions also move with shape
(J = J_regressor @ (v_template + shapedirs @ betas)), so the json carries the per-beta joint offsets and the
browser moves the bones to match.

Usage: .venv/bin/python -I tools/build_smplx_assets.py [models/smplx]
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from smplx.joint_names import JOINT_NAMES
from smplx.vertex_ids import vertex_ids

NUM_BETAS = 10
GENDERS = ("neutral", "male", "female")


def _pad(b: bytes, fill: bytes) -> bytes:
    return b + fill * (-len(b) % 4)


class _Buf:
    """Accumulates binary data + glTF bufferViews/accessors."""

    def __init__(self):
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def add(self, arr: np.ndarray, ctype: int, typ: str, target: int | None = None, minmax: bool = False) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        self.data += b"\0" * (-len(self.data) % 4)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            view["target"] = target
        self.data += raw
        self.views.append(view)
        acc = {"bufferView": len(self.views) - 1, "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            acc["min"] = arr.min(axis=0).astype(float).tolist()
            acc["max"] = arr.max(axis=0).astype(float).tolist()
        self.accessors.append(acc)
        return len(self.accessors) - 1


FLOAT, UBYTE, UINT = 5126, 5121, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def build(src: Path, out_dir: Path, gender: str) -> dict:
    npz = src / f"SMPLX_{gender.upper()}.npz"
    d = np.load(npz, allow_pickle=False)
    v = d["v_template"].astype(np.float32)                        # (V, 3)
    f = d["f"].astype(np.uint32)                                  # (F, 3)
    W = d["weights"].astype(np.float32)                           # (V, 55)
    Jreg = d["J_regressor"].astype(np.float64)                    # (55, V)
    parents = d["kintree_table"][0].astype(np.int64)              # (55,), root = -1 (stored as uint max)
    parents[0] = -1
    S = d["shapedirs"][:, :, :NUM_BETAS].astype(np.float32)       # (V, 3, B)
    nj = Jreg.shape[0]
    assert nj == 55 and W.shape[1] == 55, (Jreg.shape, W.shape)
    J = (Jreg @ v.astype(np.float64)).astype(np.float32)          # (55, 3) rest joints
    Jdirs = np.einsum("jv,vcb->jcb", Jreg, S.astype(np.float64)).astype(np.float32)   # (55, 3, B)

    # skinning: the 4 largest weights per vertex, renormalised
    idx = np.argsort(-W, axis=1)[:, :4]
    wts = np.take_along_axis(W, idx, axis=1)
    lost = float(1 - wts.sum(1).min())
    wts = (wts / wts.sum(1, keepdims=True)).astype(np.float32)

    buf = _Buf()
    a_pos = buf.add(v, FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)
    a_nrm = buf.add(_normals(v, f), FLOAT, "VEC3", ARRAY_BUFFER)
    a_jnt = buf.add(idx.astype(np.uint8), UBYTE, "VEC4", ARRAY_BUFFER)
    a_wgt = buf.add(wts, FLOAT, "VEC4", ARRAY_BUFFER)
    a_idx = buf.add(f.reshape(-1), UINT, "SCALAR", ELEMENT_ARRAY_BUFFER)
    targets = [{"POSITION": buf.add(S[:, :, b].copy(), FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)}
               for b in range(NUM_BETAS)]
    ibm = np.tile(np.eye(4, dtype=np.float32), (nj, 1, 1))
    ibm[:, :3, 3] = -J                                            # inverse bind = translate(-J)
    a_ibm = buf.add(ibm.transpose(0, 2, 1).reshape(nj, 16), FLOAT, "MAT4")   # glTF matrices are column-major

    names = list(JOINT_NAMES[:nj])
    nodes = []
    for j in range(nj):
        t = J[j] - (J[parents[j]] if parents[j] >= 0 else 0)
        node = {"name": names[j], "translation": t.astype(float).tolist()}
        kids = [int(c) for c in np.nonzero(parents == j)[0]]
        if kids:
            node["children"] = kids
        nodes.append(node)
    mesh_node = len(nodes)
    nodes.append({"name": f"smplx_{gender}", "mesh": 0, "skin": 0})
    gltf = {
        "asset": {"version": "2.0", "generator": "figure_factory build_smplx_assets.py"},
        "scene": 0,
        "scenes": [{"nodes": [0, mesh_node]}],
        "nodes": nodes,
        "meshes": [{"name": f"smplx_{gender}",
                    "primitives": [{"attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "JOINTS_0": a_jnt,
                                                   "WEIGHTS_0": a_wgt},
                                    "indices": a_idx, "targets": targets, "mode": 4}],
                    "weights": [0.0] * NUM_BETAS,
                    "extras": {"targetNames": [f"beta{b}" for b in range(NUM_BETAS)]}}],
        "skins": [{"joints": list(range(nj)), "skeleton": 0, "inverseBindMatrices": a_ibm}],
        "buffers": [{"byteLength": len(buf.data)}],
        "bufferViews": buf.views,
        "accessors": buf.accessors,
    }
    js = _pad(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    bin_ = _pad(bytes(buf.data), b"\0")
    glb = (struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_))
           + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(bin_), 0x004E4942) + bin_)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"body_{gender}.glb").write_bytes(glb)

    meta = {
        "model": "SMPL-X", "gender": gender, "num_betas": NUM_BETAS, "units": "m", "up": "+Y", "facing": "+Z",
        "source": npz.name, "source_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
        "version": (src / "version.txt").read_text().strip() if (src / "version.txt").exists() else None,
        "vertices": int(v.shape[0]), "faces": int(f.shape[0]),
        "joint_names": names, "parents": parents.tolist(),
        "joints_rest": J.astype(float).round(6).tolist(),
        "joint_shapedirs": Jdirs.astype(float).round(7).tolist(),      # [joint][xyz][beta]
        "hands_mean": {"left": d["hands_meanl"].astype(float).tolist(), "right": d["hands_meanr"].astype(float).tolist()},
        # 68 face landmarks (iBUG order): the 17 jaw-contour points of the frontal bin (yaw 0, index 39 of 79)
        # followed by the 51 static ones. Each is a barycentric point on a mesh face.
        "face_landmarks": {"faces_idx": d["dynamic_lmk_faces_idx"][39].tolist() + d["lmk_faces_idx"].tolist(),
                           "bary": d["dynamic_lmk_bary_coords"][39].astype(float).tolist()
                           + d["lmk_bary_coords"].astype(float).tolist()},
        # surface points OpenPose uses that are not joints: nose, eyes, ears, fingertips, toes, heels
        "keypoint_vertices": {k: int(i) for k, i in vertex_ids["smplx"].items()},
        "skin_weight_lost_max": round(lost, 4),
    }
    (out_dir / f"body_{gender}.json").write_text(json.dumps(meta))
    return {"gender": gender, "glb_mb": round(len(glb) / 1e6, 2), "joints": nj, "vertices": int(v.shape[0]),
            "height_m": round(float(v[:, 1].max() - v[:, 1].min()), 3), "skin_weight_lost_max": round(lost, 4)}


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "models/smplx")
    for g in GENDERS:
        if (src / f"SMPLX_{g.upper()}.npz").exists():
            print(build(src, src / "build", g))
