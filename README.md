# Zero-Inflated Flow Matching Remote Workspace

This is the remote HPC workspace for the Zero-Inflated Flow Matching project.

Project topic:

```text
Zero-Inflated Flow Matching for Semi-Continuous Data Generation
```

Primary task:

```text
conditional generation p(Y | X)
```

Primary dataset:

- MEPS healthcare expenditure.

Secondary datasets:

- precipitation amount;
- synthetic zero-inflated benchmarks.

The concrete implementation and experiments are expected to be handled by the online/remote agent in this directory.

**Quick run (gpu37):**

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  CUDA_VISIBLE_DEVICES=1 nohup bash scripts/queue_gpu37.sh > runs/queue_logs/nohup.out 2>&1 &'
```

Environment: `/shared/healthinfolab/phz24002/anaconda3/envs/zifm`.

External baselines:

- `external/twostageSL/` — [two-stage super learner](https://github.com/wuziyueemory/twostageSL) + MEPS 2016→2017 paper reproduction ([PMC9683480](https://pmc.ncbi.nlm.nih.gov/articles/PMC9683480/)); see `external/twostageSL/repro/README.md`.

Suggested structure:

- `STATUS.md`: current run state, best model, key numbers (updated after major milestones).
- `TODO.md`: active task list.
- `LOG.md`: append-only experiment/development log.
- `RESULTS.md`: result summaries and tables.
- `AGENT_NOTES.md`: instructions for the online agent.
- `runs/`: experiment logs and outputs.
- `data/`: local or linked datasets.
- `src/`: implementation code.