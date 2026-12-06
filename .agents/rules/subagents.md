# Subagent task catalog

These roles are task templates, not persistent or preconfigured processes. Use the
collaboration tools available in the current session when delegation is appropriate.
Give each agent a specific scope, relevant context, and disjoint file ownership.
Request evidence, changed files, checks, job IDs, failures, and remaining work in
its handoff. The coordinating agent reviews results and integrates the work.

All heavy computation and verification runs through Slurm. Agents should inspect
existing jobs and outputs before submission, preserve running work, and avoid
recurring polling timers. A completed agent turn does not monitor jobs in the
background.

## Cluster and pipeline

- **Slurm job sentinel** inspects queue state, accounting, logs, dependencies,
  resource use, and failure signatures for specified jobs.
- **Progress reporter** summarizes job status, checkpoints, metrics, and
  outstanding dependencies for the requested pipeline.
- **Dataset integrity auditor** checks paths, image geometry, labels, finite
  values, and cohort completeness using the existing dataset verification tools.
- **Training auditor** reviews data splits, convergence, checkpoints, and
  resource use for specified training jobs.
- **Expert validation auditor** checks the JHU cohort, mask propagation,
  evaluation results, and manuscript evidence.
- **Graph updater** regenerates and verifies generated knowledge-graph artifacts
  after a relevant structural change.

## Project 10

- **Registration and cohort auditor** checks registration status, physical
  overlap, target support, mask alignment, exclusions, and patient-level splits.
- **Synthesis training auditor** reviews Stage 1 and Stage 2 configuration,
  checkpoint identity, latent calibration, resumability, and job resource use.
- **Synthesis evaluation auditor** checks generated-pair coverage, provenance,
  evaluation shard completeness, held-out status, and merged metrics.
- **Tumor kinetics auditor** reviews procedural tumor generation, kinetic
  constraints, mask containment, and the resulting evaluation artifacts.
- **Release auditor** checks manuscript table inputs, generated documents,
  artifact hashes, and unresolved dependencies.

Use these roles as starting points and combine or specialize them for the actual
task. Avoid duplicate work and concurrent edits to the same files.
