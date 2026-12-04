#!/usr/bin/env python3
"""
analyze_drift.py  --  decision-point drift (d*) and off-axis statistics from saved attack runs (no GPU)

  python scripts/analyze_drift.py runs_attack/*/attack_results.json [--out drift_report.txt] [--json drift.json]

Uses only the CLEAN evaluation stored with every attack record (b0, s0, s0_frozen) and the end points
of the plain attacks; see csc_vlm/drift.py for the definitions.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from csc_vlm._io import utf8_stdio  # noqa: E402
utf8_stdio()
from csc_vlm.attack import save_json  # noqa: E402
from csc_vlm.drift import drift_table, format_drift  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default="", help="also write the text report here")
    ap.add_argument("--json", default="", help="also write all tables as JSON here")
    a = ap.parse_args()
    txt, allT = [], {}
    for path in a.results:
        with open(path, encoding="utf-8") as f:
            R = json.load(f)
        T = drift_table(R, B=a.bootstrap)
        title = f"== {path}  model={R.get('config', {}).get('model')}  dataset={R.get('config', {}).get('dataset')}"
        t = format_drift(T, title)
        print(t + "\n", flush=True)
        txt.append(t)
        allT[path] = T
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n\n".join(txt) + "\n")
    if a.json:
        save_json(allT, a.json)


if __name__ == "__main__":
    main()
