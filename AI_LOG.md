# AI tool use log

Save the complete text of each prompt and assistant response in `ai_logs/` as `prompt_01.md`, `prompt_02.md`, and so on. Keep the table below as an index; do not replace full transcripts with summaries in those files.

| Date | Prompt number | Prompt summary | Full output location | What was used in the code |
| --- | --- | --- | --- | --- |
| 2026-12-11 | 01 | Scaffold the coursework repository, record environment details, and initialize Git. | `ai_logs/prompt_01.md` (save the full prompt and response here) | Repository structure, documented module stubs, and setup metadata only; no model or optimizer implementation. |
| 2026-12-12 | 02 | Implement TSP reference solvers, CSV/MDS loader, normalization, step-feature dataset pipeline, data contract, tests, and reference tour plots. | `ai_logs/prompt_02.md` | `src/solvers.py`, `src/data.py`, `tests/test_data.py`, `docs/data_contract.md`, `results/scaler.json`, and figures in `results/figures/`. |
| 2026-12-12 | 03 | MLP from scratch | `ai_logs/prompt_03a.md`, `ai_logs/prompt_03b.md`, `ai_logs/prompt_03c.md` | `src/mlp.py`, `tests/test_mlp.py`, `docs/mlp_math.md` |
| 2026-12-12 | 04 (attempt 1) | Local-repo run failed: the agent had no access to the repository (sandbox). Redone in sandbox mode | `ai_logs/prompt_04_attempt1_no_repo.md` | None (no code used) |
| 2026-12-12 | 04 | Five optimizers (SGD, Momentum, RMSprop, AdaGrad, Adam), tests, figure and math doc. Generated in a sandbox chat tool, copied manually into the repo, re-tested locally | `ai_logs/prompt_04.md` | `src/optimizers.py`, `tests/test_optimizers.py`, `scripts/plot_optimizer_paths.py`, `results/figures/optimizer_paths.png`, `docs/optimizers_math.md` |
