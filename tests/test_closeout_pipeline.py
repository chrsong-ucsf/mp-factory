"""Orchestration, release and tumor controls for the CHPC closeout."""
from pathlib import Path


from code.slurm_scripts import closeout as flow
from code.manuscript.closeout_report import coverage


def test_environment_inventory_uses_installed_metadata(monkeypatch):
    class Distribution:
        metadata = {"Name": "Example"}
        version = "1.2"
        _path = "/example.dist-info"

        def read_text(self, name):
            assert name == "direct_url.json"
            return '{"url": "file:///source"}'

    monkeypatch.setattr(flow.importlib.metadata, "distributions", lambda: [Distribution()])
    assert flow.environment_inventory()["distributions"] == [
        {"name": "Example", "version": "1.2", "metadata_path": "/example.dist-info",
         "direct_url_json": '{"url": "file:///source"}'}]

    Distribution.metadata = {}
    Distribution.version = None
    entry = flow.environment_inventory()["distributions"][0]
    assert entry["name"] is None and entry["version"] is None


def test_submission_graph_and_retry(tmp_path, monkeypatch):
    import pytest
    calls = []

    def fake(*args):
        if args[0] == "squeue":
            return ""
        assert args[0] == "sbatch"
        calls.append(args)
        return str(len(calls)) + ";cluster"

    monkeypatch.setattr(flow, "revision", lambda: "rev")
    monkeypatch.setattr(flow, "output", fake)
    run = tmp_path / "closeout"
    cfg = {"epochs": 1, "diffusion": None, "tumor_cohort": "/cohort", "tumor_evidence": "/evidence"}
    flow.submit(run, cfg, False)
    assert not calls and not run.exists()
    flow.submit(run, cfg, True)
    jobs = flow.read(run / "jobs.json")
    assert list(jobs) == list(flow.JOBS)
    for cmd in calls:
        deps, gpu, *_ = flow.JOBS[cmd[-1]]
        assert ("--gres=gpu:1" in cmd) == gpu
        if deps:
            assert "--dependency=afterok:" + ":".join(jobs[d] for d in deps) in cmd
        assert Path(cmd[-3]).is_file()
    with pytest.raises(FileExistsError):
        flow.submit(run, cfg, True)
    (run / "preflight.done.json").write_text("{}")
    calls.clear()
    flow.submit(run, cfg, True, resume=True)
    assert calls[0][-1] == "tests"
    assert not any(a.startswith("--dependency") for a in calls[0])
    assert "tumors" in flow.JOBS["train"][0]


def test_replacement_cohort_evidence_rejects_drift(tmp_path, monkeypatch):
    import json
    import pytest
    import code.evaluation.p9_closeout as p9
    monkeypatch.setattr(p9, "CHECKPOINTS", {})
    monkeypatch.setattr(flow, "REG", tmp_path / "reg")
    (tmp_path / "reg").write_text("reg")
    cohort, audit = tmp_path / "cohort", tmp_path / "audit"
    cohort.mkdir()
    audit.mkdir()
    (audit / "config.json").write_text('{}')
    (audit / "candidates.jsonl").write_text('{}')
    pilot = tmp_path / "pilot.json"
    pilot.write_text('{}')
    source, host = tmp_path / 'source', tmp_path / 'host'
    source.write_bytes(b'source')
    host.write_bytes(b'host')
    producer = tmp_path / 'producer.json'
    flow.save(producer, {'masks': {organ: {'path': str(host), 'sha256': flow.sha(host)}
                                   for organ in ('liver', 'pancreas')}})
    tumor = cohort / 'a__hcc'
    tumor.mkdir()
    (tumor / 'mask.nii.gz').write_bytes(b'mask')
    config = {'mode': 'cohort', 'geometry_backend': 'ellipsoid', 'input_audit': str(audit),
              'generator_sha256': flow.sha(Path('code/project10/kinetics/replacement_tumors.py')),
              'kinetics_sha256': flow.sha(Path('code/project10/kinetics/multiphase_tumor_kinetics.py')),
              'input_audit_sha256': flow.sha(audit / 'candidates.jsonl'),
              'input_config_sha256': flow.sha(audit / 'config.json'),
              'pilot_evidence': str(pilot), 'pilot_evidence_sha256': flow.sha(pilot)}
    flow.save(cohort / 'config.json', config)
    attempt = {'status': 'generated', 'folder': 'a__hcc', 'pair_id': 'a', 'type': 'hcc',
               'hashes': {'mask.nii.gz': flow.sha(tumor / 'mask.nii.gz')},
               'candidate': {'source': str(source), 'source_sha256': flow.sha(source),
                             'host_producer': str(producer), 'host_producer_sha256': flow.sha(producer)}}
    flow.save(cohort / 'attempts.json', [attempt])
    evidence = tmp_path / 'evidence.json'
    flow.save(evidence, {'passed': True, 'mode': 'cohort', 'cohort': str(cohort),
                         'cohort_config_sha256': flow.sha(cohort / 'config.json'),
                         'attempts_sha256': flow.sha(cohort / 'attempts.json'),
                         'verified': 1, 'failures': [], 'geometry_backend': 'ellipsoid',
                         'lineage_version': 'totalsegmentator-native-binary-v1',
                         'verification_script_sha256': flow.sha(Path('code/project10/evaluation/verify_replacement_tumors.py')),
                         'synthetic_controls': {'all_passed': True}})
    cfg = {'tumor_cohort': str(cohort), 'tumor_evidence': str(evidence), 'diffusion': None}
    flow.inputs(cfg)
    data = json.loads(evidence.read_text())
    data['synthetic_controls']['all_passed'] = False
    flow.save(evidence, data)
    with pytest.raises(ValueError, match='lacks matching'):
        flow.inputs(cfg)
    data['synthetic_controls']['all_passed'] = True
    flow.save(evidence, data)
    (tumor / 'mask.nii.gz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed lesion artifact'):
        flow.inputs(cfg)
    data = json.loads(evidence.read_text())
    data['passed'] = False
    flow.save(evidence, data)
    with pytest.raises(ValueError, match='lacks matching'):
        flow.inputs(cfg)


def test_drift_and_coverage(tmp_path):
    import pytest
    flow.save(tmp_path / "config.json", {"commit": "rev"})
    item = tmp_path / "frozen"
    item.write_text("test")
    flow.save(tmp_path / "qa.done.json", {"commit": "rev", "sha256": {"frozen": flow.sha(item)}})
    flow.check(tmp_path, "qa")
    item.write_text("replacement")
    with pytest.raises(ValueError, match="Changed artifact"):
        flow.check(tmp_path, "qa")
    records = [{"pair_id": "a", "method": m} for m in ("residual", "ncct")]
    coverage(records, ["a"], ["ncct", "residual"])
    for bad in (records[1:], records * 2, records + [{"pair_id": "b", "method": "ncct"}]):
        with pytest.raises(ValueError):
            coverage(bad, ["a"], ["ncct", "residual"])


def test_actual_lesion_containment_and_missing_phase(tmp_path):
    import pytest
    import nibabel as nib
    import numpy as np
    from code.project10.evaluation.audit_closeout_tumors import audit

    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    mask[2:6, 2:6, 2:6] = 1
    row = dict(Mask_File="abc_hcc_mask.nii.gz", Pair_ID="abc", Subject_ID="abc",
               Organ="liver", Tumor_Type="hcc", Tumor_Voxels=64, Tumor_Volume_cc=.064)
    def save(name, arr):
        nib.save(nib.Nifti1Image(arr, np.eye(4)), tmp_path / name)
    save(row["Mask_File"], mask)
    host = np.full_like(mask, 5)
    save("abc.nii.gz", host)
    for phase in ("ncct", "arterial", "venous"):
        save(f"abc_hcc_{phase}.nii.gz", mask * 70)
        row[phase.capitalize() + "_Mean_HU"] = 70
    assert audit(row, tmp_path, [tmp_path])["Tumor_Volume_cc"] == pytest.approx(.064)
    host[2, 2, 2] = 0
    save("abc.nii.gz", host)
    with pytest.raises(ValueError, match="outside host"):
        audit(row, tmp_path, [tmp_path])
    host.fill(5)
    save("abc.nii.gz", host)
    (tmp_path / "abc_hcc_venous.nii.gz").unlink()
    with pytest.raises(FileNotFoundError):
        audit(row, tmp_path, [tmp_path])


def test_release_smoke_and_replaced_prediction(tmp_path):
    from code.manuscript.closeout_report import main
    for folder in ("train", "p9", "tumors", "evaluation/predictions"):
        (tmp_path / folder).mkdir(parents=True)
    flow.save(tmp_path / "config.json", {"commit": "rev", "diffusion": None})
    (tmp_path / "tests.xml").write_text("<testsuite><testcase/></testsuite>")
    splits = {s: {"patient_ids": [s], "pair_ids": [s]} for s in ("train", "validation", "test")}
    flow.save(tmp_path / "audited_splits.json", {"splits": splits, "input_count": 3, "scored_count": 3,
                                               "excluded_pair_ids": []})
    (tmp_path / "registration_log_audited.csv").write_text(
        "pair_id,patient_id,phase_target\n" + "".join(f"{s},{s},venous\n" for s in splits))
    checkpoint = tmp_path / "train/best_residual_composite.pt"
    checkpoint.write_bytes(b"checkpoint")
    prediction = tmp_path / "evaluation/predictions/test_synthetic_contrast.nii.gz"
    prediction.write_bytes(b"prediction")
    methods = ["residual", "ncct", "phase_shift"]
    keys = "tissue_mae_hu,enhancement_bias_abs_hu,ssim,psnr_db,segmentation_dice"
    scores = {k: {"mean": 1} for k in keys.split(",")}
    (tmp_path / "evaluation/metrics.csv").write_text(
        "pair_id,patient_id,phase,method," + keys + "\n" +
        "".join(f"test,test,venous,{m},1,1,1,1,1\n" for m in methods))
    flow.save(tmp_path / "evaluation/summary.json", {
        "split": "test", "n_pairs": 1, "n_patients": 1, "methods": methods,
        "provenance": {"splits_sha256": flow.sha(tmp_path / "audited_splits.json")},
        "checkpoint_sha256": flow.sha(checkpoint), "prediction_sha256": {"test": flow.sha(prediction)},
        "by_phase": {"venous": {m: scores for m in methods}}})
    conditions = ("Baseline", "HU_Shift_-50", "HU_Shift_-20", "HU_Shift_+20", "HU_Shift_+50",
                  "Noise_Low_15HU", "Noise_High_30HU", "Combined_Stress")
    (tmp_path / "stress.csv").write_text("pair_id,condition,eligible_organs_count,mean_retention_dice\n"
                                         + "".join(f"test,{c},1,1\n" for c in conditions))
    flow.save(tmp_path / "tumors/summary.json", {"verified": 1, "manifest_rows": 1, "failures": [],
        "synthetic_controls": {"all_passed": True}, "subtypes": {"hcc": {"n": 1, "directional_compliance": 1}}})
    (tmp_path / "tumors/lesions.csv").write_text("Tumor_Type\nhcc\n")
    models = ["MedNeXt", "Swin-UNETR", "EnsembleConsensus"]
    models += [m + "_Phase2" for m in models] + ["TotalSegmentator"]
    flow.save(tmp_path / "p9/summary.json", {"status": "complete", "n_scans": 1,
        "n_patients": 1, "exclusions": {}, "propagated": {},
        "direct": {m: {"mean_dice": 1, "organ_dice": {"small_bowel": 1}, "n_patients": 1} for m in models}})
    (tmp_path / "p9/matched.csv").write_text("model_name\n" + "\n".join(models))
    main(tmp_path)
    assert "FINAL_REPORT.md" in flow.read(tmp_path / "release.json")["sha256"]
    prediction.write_bytes(b"replacement")
    try:
        main(tmp_path)
    except ValueError as exc:
        assert "Prediction drift" in str(exc)
    else:
        raise AssertionError("Release accepted a replaced prediction")


def test_tumor_sources_must_match_fresh_training_split(tmp_path):
    import pytest

    cohort = tmp_path / "cohort"
    cohort.mkdir()
    cfg = {"tumor_cohort": str(cohort)}
    flow.save(cohort / "attempts.json", [{"status": "generated", "pair_id": "a",
                                           "candidate": {"patient_id": "p"}}])
    splits = {"train": {"pair_ids": ["a"], "patient_ids": ["p"]},
              "validation": {"pair_ids": ["b"], "patient_ids": ["q"]},
              "test": {"pair_ids": ["c"], "patient_ids": ["r"]}}
    flow.save(tmp_path / "audited_splits.json", {"splits": splits})
    (tmp_path / "registration_log_audited.csv").write_text("pair_id,patient_id\na,p\n")
    flow.verify_tumor_train_split(tmp_path, cfg)
    splits["train"]["pair_ids"] = ["other"]
    flow.save(tmp_path / "audited_splits.json", {"splits": splits})
    with pytest.raises(ValueError, match="not in this run"):
        flow.verify_tumor_train_split(tmp_path, cfg)
    splits["train"]["pair_ids"] = ["a"]
    splits["test"]["patient_ids"] = ["p"]
    flow.save(tmp_path / "audited_splits.json", {"splits": splits})
    with pytest.raises(ValueError, match="overlapping"):
        flow.verify_tumor_train_split(tmp_path, cfg)
    assert "qa" in flow.JOBS["tumors"][0]
    assert "tumors" in flow.JOBS["train"][0]


def test_release_verifier_rejects_manifest_drift(tmp_path, monkeypatch):
    import pytest

    config = {"commit": "rev"}
    flow.save(tmp_path / "config.json", config)
    flow.save(tmp_path / "inputs.json", {"source": "hash"})
    (tmp_path / "FINAL_REPORT.md").write_text("report")
    for name in flow.JOBS:
        if name != "release":
            flow.save(tmp_path / f"{name}.done.json", {"commit": "rev", "sha256": {"inputs.json": flow.sha(tmp_path / "inputs.json")}})
    files = ["config.json", "inputs.json", "FINAL_REPORT.md"] + [
        f"{name}.done.json" for name in flow.JOBS if name != "release"]
    flow.save(tmp_path / "release.json", {"commit": "rev", "scope": "research_closeout",
                                           "sha256": {p: flow.sha(tmp_path / p) for p in files}})
    flow.save(tmp_path / "release.done.json", {"commit": "rev", "sha256": {
        "release.json": flow.sha(tmp_path / "release.json"),
        "FINAL_REPORT.md": flow.sha(tmp_path / "FINAL_REPORT.md")}})
    monkeypatch.setattr(flow, "inputs", lambda _: {"source": "hash"})
    flow.verify_release(tmp_path, config)
    (tmp_path / "tests.done.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed release artifact"):
        flow.verify_release(tmp_path, config)
