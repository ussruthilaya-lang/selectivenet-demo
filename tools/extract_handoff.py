"""
Pull results out of a notebook that ran on a REMOTE kernel (VS Code + Colab kernel), where files.download does not reach your PC.
The last cell of notebooks/train_all_colab.ipynb prints the results as base64 text; VS Code saves that text inside the .ipynb.

    python tools/extract_handoff.py notebooks/train_all_colab.ipynb          # unpacks into the repo root (results/, docs/data/, ...)

It checks every chunk and a SHA-256 of the whole zip before touching any file, and refuses to overwrite nothing silently: existing files are replaced.
"""
import base64
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

LINE = re.compile(r"HANDOFF\|([^|]+)\|(\d+)\|(\d+)\|([0-9a-f]{64})\|([A-Za-z0-9+/=]+)")


def notebook_text(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            t = o.get("text") or o.get("data", {}).get("text/plain") or []
            out.append("".join(t) if isinstance(t, list) else t)
    return "\n".join(out)


def extract(path, dest=".", dry=False):
    found = {}
    for name, i, n, sha, data in LINE.findall(notebook_text(path)):
        found.setdefault((name, sha, int(n)), {})[int(i)] = data
    if not found:
        sys.exit("No HANDOFF chunks found. Did the last cell of the notebook run, and did you save the notebook (Ctrl+S)?")
    (name, sha, n), chunks = max(found.items(), key=lambda kv: len(kv[1]))     # the most complete (latest run wins ties)
    missing = [i for i in range(n) if i not in chunks]
    if missing:
        sys.exit(f"Incomplete: {len(missing)} of {n} chunks missing (first: {missing[:5]}). VS Code may have truncated the output; "
                 "rerun the last cell with INCLUDE_CKPT = False and save again.")
    blob = base64.b64decode("".join(chunks[i] for i in range(n)))
    if hashlib.sha256(blob).hexdigest() != sha:
        sys.exit("Checksum mismatch: the data is corrupted. Rerun the last cell and save again.")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        if any(x.startswith(("/", "..")) or ".." in Path(x).parts for x in names):
            sys.exit("Unsafe path in archive; refusing to extract.")
        if not dry:
            z.extractall(dest)
    print(f"OK: {len(names)} files from {name} ({len(blob) / 1e6:.1f} MB) -> {Path(dest).resolve()}")
    return names


if __name__ == "__main__":
    extract(sys.argv[1] if len(sys.argv) > 1 else "notebooks/train_all_colab.ipynb")
