# Contributing / Quy trình đóng góp

1. Work on a focused branch per experimental change or documentation task.
2. Keep source in `src/`, reproducible CLI orchestration in `scripts/`, new configuration in `configs/`, and regression checks in `tests/`.
3. Before changing model/data/protocol, record the research question, baseline, controlled factors, seed, evaluation split and acceptance criteria. Do not tune on test results.
4. Run CPU regression tests where dependencies are available. A passing synthetic test is not evidence of a successful full training run.
5. Review `git status`, `git diff`, and `python tools/check_repository.py --include-untracked`. Stage specific files; exclude raw data, checkpoints, experiment ZIPs, test logs and credentials.
6. For experiments, record source/config/cache hashes, metric summaries and run state. Preserve historical notebooks and run contracts; do not overwrite prior successful or failed scientific evidence.
7. Open a pull request describing purpose, changed files, test results, run identity and limitations. Review before merging. No force push to rewrite shared history.

PR checklist / Danh sách kiểm tra:
- [ ] Scope is clear and linked to a research question or reproducibility task.
- [ ] Code behavior and evaluation protocol changes are documented.
- [ ] CPU tests/status documented honestly.
- [ ] No raw/private inputs, large artifacts, credentials or local path dependencies.
- [ ] Evidence/metadata and exact source identity preserved.
- [ ] Authorship, external data/model terms and software licensing reviewed before public release.

See [artifact policy](docs/artifact_policy.md) for allowed public artifacts and local/private storage.
