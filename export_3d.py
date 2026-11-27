"""Write a standalone 3D engagement view (one HTML file) for presentations.

    python export_3d.py                                  # 100 drones, proposed policy (SAP-3)
    python export_3d.py --swarm 140 --policy cost_aware --seed 3 --out results/cost_aware_3d.html

Open the file in Chrome, Edge or Firefox (it loads Three.js from a CDN, so it needs internet).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sds import Scenario, make_policy
from sds.config import PACKAGES, with_package
from sds.viewer3d import build_payload, render_html


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swarm", type=int, default=100)
    ap.add_argument("--decoys", type=float, default=0.5)
    ap.add_argument("--policy", default="sapk")
    ap.add_argument("--package", choices=list(PACKAGES), default="conservative")
    ap.add_argument("--decoy-behaviour", choices=["passive", "scripted"], default="passive")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/engagement_3d.html")
    args = ap.parse_args()
    sc = with_package(Scenario(), args.package).with_(
        swarm_size=args.swarm, decoy_fraction=args.decoys, decoy_behaviour=args.decoy_behaviour)
    payload, summary = build_payload(sc, make_policy(args.policy), seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload))
    print(f"wrote {out}  (real leaked {summary['leaked_real']}, killed {summary['killed_real']}, "
          f"probes {summary['probes']})")


if __name__ == "__main__":
    main()
