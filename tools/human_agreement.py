"""Do the models refuse what humans find hard? Uses CIFAR-10H (Peterson et al., ICCV 2019): ~51 human labels per test image.
Agreement of an image = share of humans who chose the true label. Uses the saved scores in docs/data/results.json (Reina's main runs).
Run: python tools/human_agreement.py   (downloads cifar10h-probs.npy once; writes results/human_agreement.json)"""
import json, os, urllib.request, numpy as np
URL = "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-probs.npy"
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cache = os.path.join(root, "results", "cifar10h-probs.npy")
if not os.path.exists(cache): urllib.request.urlretrieve(URL, cache)
h = np.load(cache); r = json.load(open(os.path.join(root, "docs/data/results.json"))); y = np.array(r["y"])
assert (h.argmax(1) == y).mean() > 0.98  # same image order as our test set
ag = h[np.arange(10000), y]
sel = lambda s, v, c: s >= np.quantile(v, 1 - c)
b = r["baseline"]; bp = np.array(b["test_pred"]); out = {"mean_agreement_all": float(ag.mean()), "coverage": {}}
for c in (0.7, 0.8, 0.9):
    s = r["selectivenet"][str(c)]; sp = np.array(s["test_pred"])
    mb = sel(np.array(b["test_sr"]), np.array(b["val_sr"]), c); ms = sel(np.array(s["test_g"]), np.array(s["val_g"]), c)
    sn_only = ms & (sp != y) & ~(mb & (bp != y)); b_only = mb & (bp != y) & ~(ms & (sp != y))
    out["coverage"][str(c)] = {"baseline_answered": float(ag[mb].mean()), "baseline_refused": float(ag[~mb].mean()),
        "selectivenet_answered": float(ag[ms].mean()), "selectivenet_refused": float(ag[~ms].mean()),
        "selectivenet_only_mistakes": {"n": int(sn_only.sum()), "agreement": float(ag[sn_only].mean())},
        "baseline_only_mistakes": {"n": int(b_only.sum()), "agreement": float(ag[b_only].mean())}}
json.dump(out, open(os.path.join(root, "results", "human_agreement.json"), "w"), indent=1); print(json.dumps(out, indent=1))
