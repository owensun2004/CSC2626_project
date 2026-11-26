"""Best seed (by CPU eval) per (task, rep, obs) -> media/w2/{task}__{rep}__{obs}.mp4 + _anat.png, and media/w2/manifest.json"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np

ROOTS = sys.argv[1:] or ["runs_gpu/week1", "runs_gpu/week2", "runs_gpu/week2_bc", "runs_gpu/week2_abl"]


def collect():
    groups = {}
    for f in glob.glob("runs_gpu/*/*/*/*/s*/cpu_eval.json"):
        root, task, rep, obs, seed = f.split("/")[1:6]
        if f"runs_gpu/{root}" not in ROOTS or any(k in rep for k in os.environ.get("SKIP", "\0").split(",")):
            continue
        groups.setdefault((root, task, rep, obs), []).append((json.load(open(f)), os.path.dirname(f)))
    return groups


def render(item):
    (root, task, rep, obs), runs = item
    from latact.viz import anatomy, policy_video
    best = max(runs, key=lambda r: (r[0]["cpu_success"], r[0]["cpu_return"]))
    name = f"{task}__{rep}__{obs}"
    vid, img = f"media/w2/{name}.mp4", f"media/w2/{name}_anat.png"
    if not os.path.exists(vid):
        policy_video(f"{best[1]}/best.pkl", vid)
    if not os.path.exists(img):
        anatomy(f"{best[1]}/best.pkl", img, title=f"{task} | action space: {rep} | policy obs: {obs} | {best[1]}")
    import pickle
    a = pickle.load(open(f"{best[1]}/best.pkl", "rb"))["args"]
    return name, dict(task=task, rep=rep, obs=obs, root=root, best=best[1], video=vid, anat=img,
                      cpu_success=[r[0]["cpu_success"] for r in runs], cpu_return=[r[0]["cpu_return"] for r in runs],
                      rep_path=a["rep"], bc=bool(a.get("bc_demos")), init_logstd=a.get("init_logstd", 0.0))


if __name__ == "__main__":
    os.makedirs("media/w2", exist_ok=True)
    man = json.load(open("media/w2/manifest.json")) if os.path.exists("media/w2/manifest.json") else {}
    with Pool(int(os.environ.get("NPROC", 12))) as p:
        for name, m in p.imap_unordered(render, sorted(collect().items())):
            man[name] = m
            print(name, np.mean(m["cpu_success"]), flush=True)
    json.dump(man, open("media/w2/manifest.json", "w"), indent=1)
