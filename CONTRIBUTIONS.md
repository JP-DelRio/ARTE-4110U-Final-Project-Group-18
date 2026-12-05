# Contributions

ARTE 4110U Final Project, Group 18: DeepBeak

Each member's work is listed by milestone, with the files, experiments and report
sections they owned. It matches the Git history and Section 9 of the final report.

## Jonathan Leaper (100924543)

| Milestone | Files and experiments | Report sections |
| --- | --- | --- |
| 1. Proposal | | |
| 2. Technical checkpoint | Set up the repository and virtual environment (`pyproject.toml`, `uv.lock`). Committed the notebook. Trained the baseline SmallCNN and ResNet18 models (`outputs/deepbeak/`) | Remaining work, risks and timeline |
| 3. Final submission | Reran both models with dropout and noise evaluation (`outputs/deepbeak/` results, weights, figures) | |

## Juan Pablo Del Rio (100925845)

| Milestone | Files and experiments | Report sections |
| --- | --- | --- |
| 1. Proposal | | |
| 2. Technical checkpoint | Wrote the training code in `DeepBeak.ipynb` (sent by email, committed by Jonathan). Initial configuration and hyperparameters | Introduction and problem |
| 3. Final submission | | Report drafting |

## Washma Zubair (100781878)

| Milestone | Files and experiments | Report sections |
| --- | --- | --- |
| 1. Proposal | None | None |
| 2. Technical checkpoint | None | None |
| 3. Final submission | `requirements.txt`: fixed the library list to match the notebook. `plot_per_species_recall.py` and `outputs/deepbeak/per_species_recall.png`: ran the per-species recall analysis and produced the chart. `predict.py`: inference from the saved weights without retraining, tested on a test-set recording (European Bee-eater, 99.7%). `README.md`: setup, data, training, testing and inference instructions | Section 6 error analysis. Checked the report and repository against the rubric and corrected the split description, table labels and rounding |

## Use of generative AI

Washma used Claude (Anthropic) to check the report and repository against the rubric,
to help write `plot_per_species_recall.py` and `predict.py`, and to draft `README.md`.
She ran, tested and committed these files and wrote the error analysis herself.
