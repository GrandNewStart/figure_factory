import sys, time, json, glob
sys.path.insert(0, ".")
from PIL import Image
from services.stages import pose as P
m = P._load(None)
for f in ["logs/probe/ref_person.png", "logs/probe/turbo_fp8dq_1024_run0.png", "logs/probe_refs/n1_r768_standard_1024.png"]:
    img = Image.open(f)
    t0 = time.time(); pose = m.extract(img); dt = time.time() - t0
    print(f, f"{dt:.2f}s", json.dumps(P.visible_summary(pose)))
    name = f.split("/")[-1][:-4]
    P.render(pose).save(f"logs/pose_test/{name}_skel.png")
    P.render(pose, background=img).save(f"logs/pose_test/{name}_overlay.png")
print("POSE_OK")
