"""Submit the CHPC research closeout DAG. No jobs or files without --submit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
P10 = Path("results/project10")
REG = P10 / "manifests/registration_log.csv"
SEG = Path("results/mednext_phase2/fold_0/best_mednext_phase2.pt")
BATCH = "code/slurm_scripts/run_closeout.sbatch"
# Dependencies, GPU, hours, host memory (GiB). Insertion order is topological.
JOBS = {
    "preflight": ([], False, 1, 16),
    "tests": (["preflight"], False, 3, 64),
    "qa": (["preflight"], False, 6, 96),
    "tumors": (["preflight", "qa"], False, 12, 64),
    "p9": (["tests"], True, 12, 96),
    "train": (["qa", "tests", "tumors"], True, 24, 64),
    "evaluate": (["train"], True, 8, 64),
    "stress": (["evaluate"], True, 4, 64),
    "release": (["p9", "tumors", "stress"], False, 2, 32),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def environment_inventory():
    """Record installed distributions without depending on pip's own integrity."""
    packages = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        direct = dist.read_text("direct_url.json")
        packages.append({"name": name, "version": dist.version,
                         "metadata_path": str(dist._path), "direct_url_json": direct})
    return {"python": sys.version, "executable": sys.executable,
            "distributions": sorted(packages, key=lambda p: (p["name"] or "", p["version"] or "", p["metadata_path"]))}


def revision():
    if output("git", "status", "--porcelain", "--", "code", "tests", "pytest.ini"):
        raise ValueError("Commit code and test changes before launching")
    return output("git", "rev-parse", "HEAD")


def commands(run, config):
    manifest = run / "registration_log_audited.csv"
    splits = run / "audited_splits.json"
    train = run / "train"
    ev = run / "evaluation"
    shared = ["--manifest", manifest, "--splits", splits, "--segmenter", SEG]
    diffusion = ["--diffusion-dir", config["diffusion"]] if config["diffusion"] else []
    return {
        "tests": ["-m", "pytest", "-v", "tests/", "code/", "--junitxml", run / "tests.xml"],
        "qa": ["code/project10/training/build_audited_manifest.py", "--manifest", REG,
               "--out-manifest", manifest, "--out-splits", splits],
        "p9": ["code/evaluation/p9_closeout.py", "--out-dir", run / "p9"],
        "tumors": ["code/project10/evaluation/verify_replacement_tumors.py",
                   "--cohort", config["tumor_cohort"], "--out", run / "tumors/summary.json"],
        "train": ["code/project10/training/train_ncct_residual.py", *shared,
                  "--out-dir", train, "--epochs", str(config["epochs"])],
        "evaluate": ["code/project10/evaluation/evaluate_ncct_residual.py", *shared,
                     "--checkpoint", train / "best_residual_composite.pt",
                     "--out-dir", ev, "--split", "test", *diffusion],
        "stress": ["code/project10/evaluation/stress_test_contrast_perturbation.py",
                   "--synthetic_dir", ev / "predictions", "--model_path", SEG,
                   "--out_csv", run / "stress.csv", "--out_md", run / "stress.md",
                   "--out_fig", run / "stress.png", "--num_cases", "50", "--segmenter-grid", "--device", "cuda"],
        "release": ["code/manuscript/closeout_report.py", run],
    }


def inputs(config):
    from code.evaluation.p9_closeout import CHECKPOINTS
    cohort = Path(config["tumor_cohort"])
    evidence_path = Path(config["tumor_evidence"])
    evidence = read(evidence_path)
    if (not evidence.get("passed") or evidence.get("mode") != "cohort" or
            Path(evidence.get("cohort", "")).resolve() != cohort.resolve() or
            evidence.get("cohort_config_sha256") != sha(cohort / "config.json") or
            evidence.get("attempts_sha256") != sha(cohort / "attempts.json") or
            evidence.get("verification_script_sha256") != sha(Path("code/project10/evaluation/verify_replacement_tumors.py")) or
            evidence.get("geometry_backend") != "ellipsoid" or
            evidence.get("lineage_version") != "totalsegmentator-native-binary-v1" or
            not evidence.get("synthetic_controls", {}).get("all_passed")):
        raise ValueError("Replacement tumor cohort lacks matching successful verification")
    attempts = read(cohort / "attempts.json")
    cohort_config = read(cohort / "config.json")
    audit_dir = Path(cohort_config["input_audit"])
    pilot_evidence = Path(cohort_config["pilot_evidence"])
    if (cohort_config.get("mode") != "cohort" or
            cohort_config.get("geometry_backend") != "ellipsoid" or
            cohort_config.get("generator_sha256") != sha(Path("code/project10/kinetics/replacement_tumors.py")) or
            cohort_config.get("kinetics_sha256") != sha(Path("code/project10/kinetics/multiphase_tumor_kinetics.py")) or
            sha(audit_dir / "candidates.jsonl") != cohort_config["input_audit_sha256"] or
            sha(audit_dir / "config.json") != cohort_config["input_config_sha256"] or
            sha(pilot_evidence) != cohort_config["pilot_evidence_sha256"]):
        raise ValueError("Changed tumor source audit or pilot evidence")
    generated = [r for r in attempts if r["status"] == "generated"]
    if (not generated or any(r["status"] == "failed" for r in attempts) or
            evidence.get("verified") != len(generated) or evidence.get("failures")):
        raise ValueError("Incomplete replacement tumor evidence")
    files = [REG, *(Path("results") / p for p in CHECKPOINTS.values()),
             cohort / "config.json", cohort / "attempts.json", evidence_path, pilot_evidence,
             audit_dir / "config.json", audit_dir / "candidates.jsonl",
             Path("results/ensemble_audit_summary.csv"),
             Path("results/ensemble_phase2_audit_summary.csv"),
             Path("results/model_comparison_phase2.csv")]
    checked_sources = {}
    for row in generated:
        folder = cohort / row["folder"]
        if folder.parent != cohort or folder.name != f"{row['pair_id']}__{row['type']}":
            raise ValueError("Invalid lesion path")
        for name, expected in row["hashes"].items():
            path = folder / name
            if Path(name).name != name or sha(path) != expected:
                raise ValueError(f"Changed lesion artifact {path}")
        for key, digest_key in (("source", "source_sha256"), ("host_producer", "host_producer_sha256")):
            path = row["candidate"][key]
            if path not in checked_sources:
                checked_sources[path] = sha(path)
            if checked_sources[path] != row["candidate"][digest_key]:
                raise ValueError(f"Changed tumor {key}")
        producer = read(Path(row["candidate"]["host_producer"]))
        for organ in ("liver", "pancreas"):
            mask = producer["masks"][organ]
            if mask["path"] not in checked_sources:
                checked_sources[mask["path"]] = sha(mask["path"])
            if checked_sources[mask["path"]] != mask["sha256"]:
                raise ValueError(f"Changed tumor {organ} host mask")
    if config["diffusion"] and not Path(config["diffusion"]).is_dir():
        raise FileNotFoundError(config["diffusion"])
    return {str(p): sha(p) for p in files}


def verify_tumor_train_split(run, config):
    """Bind generated lesion patients and pairs to this run's audited training split."""
    splits = read(run / "audited_splits.json")["splits"]
    train = splits["train"]
    patients, pairs = set(train["patient_ids"]), set(train["pair_ids"])
    held_out = set(splits["validation"]["patient_ids"]) | set(splits["test"]["patient_ids"])
    if not patients or not pairs or patients & held_out:
        raise ValueError("Invalid or overlapping audited patient splits")
    with (run / "registration_log_audited.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    mapping = {row["pair_id"]: row["patient_id"] for row in records}
    if len(mapping) != len(records):
        raise ValueError("Duplicate audited pair identities")
    attempts = read(Path(config["tumor_cohort"]) / "attempts.json")
    generated = [row for row in attempts if row["status"] == "generated"]
    if not generated:
        raise ValueError("No generated tumor cases")
    for row in generated:
        pair = row["pair_id"]
        patient = row["candidate"]["patient_id"]
        if pair not in pairs or patient not in patients or mapping.get(pair) != patient:
            raise ValueError(f"Tumor source is not in this run's audited train split: {pair}")


def verify_release(run, config):
    """Revalidate the completed release and its frozen upstream evidence."""
    check(run, "release")
    if not {"release.json", "FINAL_REPORT.md"} <= read(run / "release.done.json")["sha256"].keys():
        raise ValueError("Incomplete release completion record")
    release = read(run / "release.json")
    if release.get("commit") != config["commit"] or release.get("scope") != "research_closeout":
        raise ValueError("Invalid release identity")
    hashes = release.get("sha256")
    required = {"config.json", "inputs.json", "FINAL_REPORT.md"} | {
        f"{name}.done.json" for name in JOBS if name != "release"
    }
    if not isinstance(hashes, dict) or not required <= hashes.keys():
        raise ValueError("Incomplete release manifest")
    for name, expected in hashes.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Invalid release artifact path: {name}")
        if sha(run / path) != expected:
            raise ValueError(f"Changed release artifact: {name}")
    for name in JOBS:
        check(run, name)
    if inputs(config) != read(run / "inputs.json"):
        raise ValueError("Frozen input artifacts changed")
    print(f"Verified research release: {run}", flush=True)


def worker(run, stage):
    config = read(run / "config.json")
    if not os.getenv("SLURM_JOB_ID") or revision() != config["commit"]:
        raise RuntimeError("Requires a Slurm allocation on the submitted commit")
    if stage == "verify-release":
        return verify_release(run, config)
    deps, gpu, _, _ = JOBS[stage]
    for dep in set(deps + (["preflight"] if stage != "preflight" else [])):
        check(run, dep)
    stamp = run / f"{stage}.done.json"
    if stamp.exists():
        raise FileExistsError(stamp)
    if gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device")
    if stage == "preflight":
        if sys.version_info < (3, 11):
            raise RuntimeError("Activate Python 3.11 or later")
        for package in ("nibabel", "nrrd", "torch", "monai", "nnunet_mednext", "SimpleITK",
                        "pandas", "skimage", "pytest", "matplotlib"):
            importlib.import_module(package)
        save(run / "inputs.json", inputs(config))
        save(run / "environment.json", environment_inventory())
    else:
        if inputs(config) != read(run / "inputs.json"):
            raise RuntimeError("Input artifacts changed since preflight")
        if stage in ("tumors", "train", "release"):
            verify_tumor_train_split(run, config)
        if stage == "release":
            check(run, "qa")
            from project10.training.build_audited_manifest import verify_audited_inputs
            verify_audited_inputs(run / "registration_log_audited.csv", run / "audited_splits.json",
                                  "results/totalseg_gi_masks", "total")
            for name in JOBS:
                if name != stage:
                    check(run, name)
        cmd = [sys.executable, "-u", *map(str, commands(run, config)[stage])]
        latest = run / "train/last_residual.pt"
        if stage == "train" and latest.exists():
            cmd += ["--resume", str(latest)]
        # Preserve interrupted attempts outside the final manifest.
        previous = {"p9": "p9", "evaluate": "evaluation", "tumors": "tumors"}.get(stage)
        if previous and (run / previous).exists():
            (run / previous).rename(run / f"partial-{stage}-{os.environ['SLURM_JOB_ID']}")
        if stage == "qa":
            for filename in ("registration_log_audited.csv", "audited_splits.json", "audited_splits.failed.json"):
                prior = run / filename
                if prior.exists():
                    prior.rename(run / f"partial-{os.environ['SLURM_JOB_ID']}-{filename}")
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    artifacts = {
        "preflight": ["inputs.json", "environment.json", "config.json"],
        "tests": ["tests.xml"],
        "qa": ["registration_log_audited.csv", "audited_splits.json"],
        "p9": ["p9/summary.json", "p9/cohort.json", "p9/matched.csv"],
        "tumors": ["tumors/summary.json", "tumors/lesions.csv"],
        "train": ["train/best_residual_composite.pt", "train/residual_training_log.csv"],
        "evaluate": ["evaluation/summary.json", "evaluation/metrics.csv"],
        "stress": ["stress.csv", "stress.md", "stress.png"],
        "release": ["FINAL_REPORT.md", "release.json"],
    }[stage]
    if any(not (run / p).stat().st_size for p in artifacts):
        raise ValueError(f"Empty output for {stage}")
    save(stamp, {"job": os.environ["SLURM_JOB_ID"], "commit": config["commit"],
                 "sha256": {p: sha(run / p) for p in artifacts}})


def check(run, stage):
    record = read(run / f"{stage}.done.json")
    if record["commit"] != read(run / "config.json")["commit"] or not record["sha256"]:
        raise ValueError(f"Invalid completion record for {stage}")
    for p, digest in record["sha256"].items():
        if sha(run / p) != digest:
            raise ValueError(f"Changed artifact {p}")


def submit(run, config, live, resume=False):
    jobs = {}
    if live:
        config["commit"] = revision()
        queue = output("squeue", "--me", "-h", "-o", "%i %j %T")
        print("Current Slurm queue", queue, sep="\n")
        if any(len(row.split()) >= 2 and row.split()[1] in {"mp_" + s for s in JOBS}
               for row in queue.splitlines()):
            raise RuntimeError("Active closeout jobs found. Inspect squeue before restarting.")
        if resume:
            if config != read(run / "config.json"):
                raise ValueError("Use the original revision, epoch count and diffusion settings")
            if (run / "jobs.json").exists():
                jobs = read(run / "jobs.json")
        else:
            run.mkdir(parents=True, exist_ok=False)
            (run / "logs").mkdir()
            save(run / "config.json", config)
    for name, (deps, gpu, hours, mem) in JOBS.items():
        if resume and (run / f"{name}.done.json").is_file():
            print(f"Using prior {name} completion record. Workers will verify hashes.")
            continue
        deps = [d for d in deps if not (resume and (run / f"{d}.done.json").is_file())]
        cmd = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes", f"--chdir={ROOT}",
               f"--job-name=mp_{name}", f"--output={run}/logs/{name}_%j.out",
               f"--error={run}/logs/{name}_%j.err", f"--time={hours:02}:00:00", f"--mem={mem}G"]
        if gpu:
            cmd += ["--partition=gpu", "--qos=gpu", "--gres=gpu:1"]
        if deps:
            cmd += ["--dependency=afterok:" + ":".join(jobs[d] for d in deps)]
        cmd += [BATCH, str(run), name]
        print(shlex.join(cmd), flush=True)
        if live:
            job = output(*cmd).split(";")[0]
            if not job.isdigit():
                raise ValueError(f"Unrecognized sbatch response {job}")
            jobs[name] = job
            save(run / "jobs.json", jobs)
            print(name, job, flush=True)
        else:
            jobs[name] = f"<{name}>"
            if name != "preflight":
                print("  python -u", shlex.join(list(map(str, commands(run, config)[name]))))


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--diffusion-dir", help="Optional frozen diffusion crops with matching provenance")
    parser.add_argument("--tumor-cohort", help="Verified replacement tumor cohort directory")
    parser.add_argument("--tumor-evidence", help="Independent successful cohort verification JSON")
    parser.add_argument("--resume", action="store_true", help="Retry incomplete stages for --run-id")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(Path(args.worker[0]), args.worker[1])
    if not args.tumor_cohort or not args.tumor_evidence:
        parser.error("--tumor-cohort and --tumor-evidence are required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.run_id) or args.epochs < 1:
        parser.error("Invalid run ID or epoch count")
    run = ROOT / "results/closeout" / args.run_id
    if args.resume and not (run / "config.json").is_file():
        parser.error("Resume requires a previous --run-id")
    print("Run directory", run)
    submit(run, {"epochs": args.epochs, "diffusion": args.diffusion_dir,
                 "tumor_cohort": str(Path(args.tumor_cohort).resolve()),
                 "tumor_evidence": str(Path(args.tumor_evidence).resolve())},
           args.submit, args.resume)


if __name__ == "__main__":
    main()
