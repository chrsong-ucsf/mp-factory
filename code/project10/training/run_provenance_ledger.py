"""Build a restricted Priority 1B inventory from explicitly selected sources."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path


NAMES = ("identity", "exposure", "masks", "registration", "references")
SCHEMA_VERSION = 1


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def require_revision(expected):
    if revision() != expected:
        raise ValueError("Checkout does not match frozen revision")
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], text=True
    ).strip():
        raise ValueError("Execution checkout must be clean")


def audit_inputs(config, root):
    paths = [config[k] for k in ("discovery", "merged", "smoke", "legacy", "archive", "splits")]
    paths.extend(config["workers"])
    paths.extend(config[k] for k in ("canonical_mapping", "image_hashes", "session_evidence",
                                    "registration_evidence", "asset_splits", "reference_cohort",
                                    "legacy_splits", "evaluation_evidence", "historical_splits") if config.get(k))
    for item in config.get("models", []):
        if item.get("evidence"):
            paths.append(item["evidence"])
    return {str(path): digest(root / path) if (root / path).is_file() else None
            for path in sorted(set(paths))}


def write_json(path, doc):
    with path.open("x") as stream:
        json.dump(doc, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def write_rows(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["status"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def verify_completion(out):
    receipt = json.loads((out / "COMPLETED.json").read_text())
    wanted = {name + ".csv" for name in NAMES} | {"decisions.json", "reconciliation.json"}
    if receipt.get("schema_version") != SCHEMA_VERSION or set(receipt.get("files", {})) != wanted:
        raise ValueError("Incomplete ledger completion record")
    for name, sha in receipt["files"].items():
        if digest(out / name) != sha:
            raise ValueError("Ledger artifact digest mismatch")
    decisions = json.loads((out / "decisions.json").read_text())
    if decisions["revision"] != receipt["revision"]:
        raise ValueError("Ledger revision mismatch")
    for name in NAMES:
        with (out / (name + ".csv")).open(newline="") as stream:
            if sum(1 for _ in csv.DictReader(stream)) != decisions["row_counts"][name]:
                raise ValueError("Ledger table row count mismatch")
    return receipt


def execute(config_path, out, expected_revision):
    from code.project10.training.ledger_assets import build_assets
    from code.project10.training.ledger_exposure import build_exposure
    from code.project10.training.ledger_identity import build_identity

    require_revision(expected_revision)
    config_hash = digest(config_path)
    config = json.loads(config_path.read_text())
    if config["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported config schema version")
    root = Path(config["source_root"])
    if not root.is_absolute():
        raise ValueError("Source root must be absolute")
    inputs = audit_inputs(config, root)
    for key in ("discovery", "merged", "smoke", "legacy", "archive", "splits"):
        if inputs[config[key]] is None:
            raise ValueError(f"Missing required {key} inventory")
    if out.is_symlink() or out.exists():
        raise FileExistsError("Use a fresh ledger directory")
    os.umask(0o077)
    out.mkdir(mode=0o700)
    identity, registration, reconciliation = build_identity(config, root)
    exposure, exposure_counts = build_exposure(config, root, identity)
    masks, references, asset_counts = build_assets(config, root, identity)
    tables = dict(zip(NAMES, (identity, exposure, masks, registration, references)))
    for name, rows in tables.items():
        write_rows(out / (name + ".csv"), rows)
    write_json(out / "reconciliation.json", reconciliation)
    decisions = {
        "schema_version": SCHEMA_VERSION, "revision": expected_revision,
        "config_sha256": config_hash, "input_sha256": inputs,
        "split_sha256": inputs[config["splits"]], "row_counts": {k: len(v) for k, v in tables.items()},
        "exposure": exposure_counts, "assets": asset_counts,
        "branch_status": {"residual": "DEVELOPMENT_ONLY", "segmentation": "DEVELOPMENT_ONLY",
                          "diffusion": "BLOCKED", "tumors": "PENDING"},
        "limitations": ["Provisional inventory. Anatomical QA and eligibility require later review.",
                        "The smoke measurement is development exposure. Unknown lineage cannot certify independence."],
    }
    write_json(out / "decisions.json", decisions)
    require_revision(expected_revision)
    if config_hash != digest(config_path) or inputs != audit_inputs(config, root):
        raise ValueError("Input metadata changed during the run")
    receipt = {"schema_version": SCHEMA_VERSION, "revision": expected_revision,
               "files": {p.name: digest(p) for p in sorted(out.iterdir())}}
    temp = out / ".completion.tmp"
    write_json(temp, receipt)
    temp.replace(out / "COMPLETED.json")
    verify_completion(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    require_revision(args.revision)
    if not args.execute:
        config = json.loads(args.config.read_text())
        print(json.dumps({"mode": "dry-run", "revision": args.revision,
                          "schema_version": config["schema_version"], "output_exists": args.out.exists()}))
        return
    if not os.getenv("SLURM_JOB_ID"):
        parser.error("Execute the ledger under Slurm")
    execute(args.config, args.out, args.revision)


if __name__ == "__main__":
    main()
