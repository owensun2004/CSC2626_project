"""Builds the results page (HTML + file map) from media/w2/manifest.json, media/decoder_prior.json, rep metrics.
  python scripts/build_page.py <out_html>   -> prints the files map JSON for the Artifact publish
"""
import glob
import json
import os
import sys

out = sys.argv[1]
man = json.load(open("media/w2/manifest.json"))
prior = json.load(open("media/decoder_prior.json"))
metrics = {}
for t in ["relocate", "pen"]:
    for f in glob.glob(f"reps/{t}/metrics_*.json"):
        for r in json.load(open(f)):
            if (r.get("chunk", 1), r.get("hidden", 256), r.get("layers", 3)) == (1, 256, 3) and r["dim"] == 8 and (r["kind"] != "vae" or abs((r.get("beta") or 0) - 0.001) < 1e-9):
                key = r["kind"] + "8" if r["kind"] != "vae" else "vae8" + r["cond"]
                metrics.setdefault(t, {})[key] = dict(r2=r["r2"], prior=r["prior_bestN"])
abl = {}
for f in glob.glob("runs_gpu/week2_abl/*/*/*/s*/train.csv") + glob.glob("runs_gpu/week2/*/vae8none/*/s*/train.csv"):
    import pandas as pd

    d = pd.read_csv(f)
    task, rep, obs, seed = f.split("/")[2:6]
    if "eval_success" not in d or d.eval_success.notna().sum() == 0:
        continue
    e = d[d.eval_success.notna()]
    abl.setdefault(f"{task}__{rep}__{obs}", []).append(
        dict(seed=seed, step=int(e.step.iloc[-1]), succ=float(e.eval_success.iloc[-3:].mean()), done=os.path.exists(os.path.dirname(f) + "/DONE")))

files = {}
cards = []
for name, m in sorted(man.items()):
    v, a = (f"w2/{os.path.basename(m[k])}".replace("+", "_") for k in ("video", "anat"))
    files[v], files[a] = m["video"], m["anat"]
    cards.append(dict(name=name, task=m["task"], rep=m["rep"], obs=m["obs"], succ=m["cpu_success"], ret=m["cpu_return"],
                      video=v, anat=a, best=m["best"], bc=m["bc"], ls=m["init_logstd"], root=m["root"]))
for p in ["gpu_week2_summary.png", "gpu_week2_curves_std.png", "gpu_week2_curves_priv.png", "gpu_week2_bc_curves.png",
          "rep_metrics.png", "w3_sigma_sweep.png", "w3_sigma_curves.png", "w3_vae_variants.png", "w3_chunk_arch_sae.png", "w3_repeat_vq.png", "traverse_relocate.png", "traverse_pen.png", "gpu_vs_cpu.png", "gpu_week2_abl_curves.png"]:
    if os.path.exists(f"media/{p}"):
        files[f"plots/{p}"] = f"media/{p}"
for p in ["demos_relocate.mp4", "demos_pen.mp4"]:
    files[f"w2/{p}"] = f"media/{p}"

data = dict(cards=cards, prior=prior, metrics=metrics, abl=abl)
html = open("scripts/page_template.html").read().replace("/*__DATA__*/null", json.dumps(data))
open(out, "w").write(html)
json.dump(files, open(out + ".files.json", "w"), indent=0)
print(len(cards), "cards,", len(files), "files")
