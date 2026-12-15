"""Record the CFR OpenSpiel version without rewriting the formal manifest."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
from importlib import metadata

import pyspiel


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(run_id: str) -> pathlib.Path:
    cfr_root = pathlib.Path("measurements") / "tournament" / run_id / "cfr"
    manifest_path = cfr_root / "cfr_manifest.json"
    policy_path = cfr_root / "average_policy.npz"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if manifest.get("environment", {}).get("open_spiel") != "unknown":
        raise RuntimeError("Stored CFR manifest does not need the expected addendum")
    try:
        version = metadata.version("open_spiel")
    except metadata.PackageNotFoundError:
        version = getattr(pyspiel, "__version__", "unknown")
    if version == "unknown":
        raise RuntimeError("Current OpenSpiel version is still unavailable")

    addendum = {
        "status": "provenance_correction_only",
        "run_id": run_id,
        "created_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
        "reason": (
            "The original manifest queried open_spiel.__version__, which the "
            "package does not expose. The formal policy and manifest are unchanged."
        ),
        "original_manifest_sha256": _sha256(manifest_path),
        "average_policy_sha256": _sha256(policy_path),
        "open_spiel_version": version,
        "pyspiel_version": getattr(pyspiel, "__version__", "unknown"),
        "original_uses_average_policy": manifest.get("uses_average_policy"),
        "original_iterations": manifest.get("iterations"),
        "original_final_exploitability": manifest.get("final_exploitability"),
    }
    output = cfr_root / "cfr_provenance_addendum.json"
    output.write_text(json.dumps(addendum, indent=2, sort_keys=True), encoding="utf-8")
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    print(f"Wrote {generate(args.run_id)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
