"""Rejoin split weight files and check their SHA-256.
usage:  python join_weights.py                  (all runs)
        python join_weights.py kev_D1_s44       (one run; any part of the folder name works)"""
import glob, hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
m = json.load(open(os.path.join(here, "deberta_512_weights_manifest.json")))
want = sys.argv[1] if len(sys.argv) > 1 else ""
for name, info in sorted(m.items()):
    run = info["run"]
    if want not in run: continue
    parts = sorted(glob.glob(os.path.join(here, run, name + ".part*")))
    if not parts: print("missing parts:", run); continue
    out = os.path.join(here, run, name); h = hashlib.sha256()
    with open(out, "wb") as f:
        for p in parts:
            b = open(p, "rb").read(); f.write(b); h.update(b)
    print(name, "OK" if h.hexdigest() == info["sha256"] else "CHECKSUM MISMATCH", f"({len(parts)} parts)")
