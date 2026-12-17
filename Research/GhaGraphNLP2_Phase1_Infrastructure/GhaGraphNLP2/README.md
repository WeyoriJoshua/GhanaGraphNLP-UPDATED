# GhaGraphNLP 2.0 — Phase 1

Open `notebooks/P1_00_Data_Provenance_Schema_and_Integrity_Audit.ipynb` in Jupyter or VS Code. Python 3.11+ is recommended. The audit itself uses only Python's standard library; Jupyter/IPython is needed to run a notebook. No environment or core package is changed automatically.

The notebook is self-contained and can also run outside this bundle. Set PROJECT_ROOT to a **new** GhaGraphNLP2 directory. On first run it creates a draft configuration and reports BLOCKED. Edit `configs/p1_audit.json` with explicit paths, provenance, source-bound human review and required documents, then Restart Kernel / Run All. Raw CSV files may stay in their original directories using absolute paths. Output must be outside raw input directories.

`data/raw/` is a location convention, not an instruction to overwrite old research. `src/` holds the matching reusable audit engine, `docs/` contains historical inventory and limitations, `artifacts/audits/` stores unique audit runs, and `tests/` holds synthetic software tests. No model training code is included. Samples and audit reports contain source text; review redistribution permissions before sharing.

Run software checks from the project root with `python -m unittest discover -s tests -v`. Synthetic tests validate software behavior only; they are not research results. Historical source notebooks are not included in this bundle and have not been modified.
