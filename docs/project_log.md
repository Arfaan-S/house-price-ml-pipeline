## 2026-11-09: Setup and data exploration

**Done**
- Created private GitHub repo, set up VS Code, virtual environment and project structure.
- Selected the California Housing dataset (20,640 rows, 10 columns) and checked it
  against the Kaggle version.
- Completed EDA notebook (notebooks/01_eda.ipynb).

**Key findings** (reworded from section 9 of the notebook)
- Data quality: ...
- Target: ...
- Key predictors: ...
- Preprocessing decisions: ...
- Risks and limitations: ...

**Difficulties**
- Two .venv folders (one outside the repo); fixed by opening the repo as the workspace root.
- Docker cannot run in Colab, so decided to work locally in VS Code instead.

**Next:** preprocessing pipeline in src/, baseline model.