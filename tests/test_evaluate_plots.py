"""evaluate.py / plots.py run on the mock results; web page numbers (docs/core.js) match them. No torch/GPU needed."""
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from selectivenet import evaluate, plots
from selectivenet.outputs import load_all

MOCK = Path(__file__).resolve().parents[1] / "results-mock"
pytestmark = pytest.mark.skipif(not (MOCK / "baseline" / "test.npz").exists(), reason="run export_web --mock --mock-results first")


def test_tables_and_plots():
    res = load_all(MOCK)
    t = evaluate.comparison_table(res, n_boot=50)
    assert len(t) == len(res["selectivenet"]) and t["SR risk %"].between(0, 100).all()
    cal = evaluate.calibration_table(res)
    assert (abs(cal["SelectiveNet, calibrated"] - 100 * cal["target c"]) < 3).all()
    m = evaluate.trained_vs_calibrated_matrix(res)
    n = len(res["selectivenet"]); assert m.shape == (n + ("baseline" in res), n)   # +1 row: Softmax Response
    assert plots.plot_risk_coverage(res) is not None
    imgs = np.zeros((len(res["baseline"]["test"]["y"]), 32, 32, 3), dtype=np.uint8)
    classes = [str(i) for i in range(10)]
    assert plots.difficult_examples_grid(res, imgs, classes) is not None


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_web_risks_match_python(tmp_path):
    """Browser maths (docs/core.js) on the exported mock results gives the same risks as Python (A7)."""
    res = load_all(MOCK)
    py = evaluate.comparison_table(res, n_boot=10)
    js = tmp_path / "t.js"
    js.write_text("""
const fs=require('fs'),vm=require('vm');vm.runInThisContext(fs.readFileSync(process.argv[2],'utf8')+';globalThis.Core=Core');
const d=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),B=d.baseline,out=[];
const errSR=B.test_err||B.test_pred.map((p,i)=>+(p!==d.y[i]));
for(const k of Object.keys(d.selectivenet).sort()){const S=d.selectivenet[k],c=+k,err=S.test_pred.map((p,i)=>+(p!==d.y[i]));
 const sr=Core.selective(B.test_sr,errSR,Core.calibrate(B.val_sr,c)),sn=Core.selective(S.test_g,err,Core.calibrate(S.val_g,c));out.push([c,sr.risk,sn.risk]);}
console.log(JSON.stringify(out));""")
    repo = Path(__file__).resolve().parents[1]
    data = repo / "docs" / "data-mock" / "results.json"
    if not data.exists():
        pytest.skip("docs/data-mock/results.json missing")
    out = subprocess.run(["node", str(js), str(repo / "docs" / "core.js"), str(data)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    for (c, r_sr, r_sn), (_, row) in zip(json.loads(out.stdout), py.iterrows()):
        assert abs(100 * r_sr - row["SR risk %"]) < 0.02 and abs(100 * r_sn - row["SelectiveNet (g) risk %"]) < 0.02
