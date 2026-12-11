# Notebook preparation audit

Original: `fahd (1) copy(1).ipynb` (81 cells). Original SHA-256: `3eacb11dbecbd47cbd84483a996c33ef6ecd00d42a6c60264fcdd4d8fb63431b`.

Saved outputs indicate Cell 22 verified 48 configurations and 24 paired comparisons. Cell 23 reported 36/37 checks passed, the sole unresolved check being explicit inclusion of the latest notebook. This preparation supplies source code but does not retroactively change that old audit. Rerun Cell 23 and inspect the new archive.

Retained original zero-based cell indices: 5, 8, 10, 11, 12, 13, 14, 15, 17, 18, 19, 23, 24, 25, 27, 28, 30, 31, 32, 34, 33, 36, 37, 38, 39, 40, 41, 42, 43.

Omitted inline installs, Colab-only download helper (saved ModuleNotFoundError on Windows), duplicate unexecuted Colab robustness cell, preliminary original-result provenance scan, old experimental branches and empty cells. Historical sampler separated; preliminary separate outer-test sensitivity retained as exploratory source. Cell 19 still performs both training-only validation and exploratory outer-test comparisons, preserving the actual protocol. No numerical settings changed.

Changes:
- 33: corrected storage message; local directory already configured in source.
- 37: explicitly include notebook, historical sampler, configuration and requirements in export.
- 38: replaced absolute Windows result path with relative path.
- 39: replaced absolute Windows result path with relative path.
- 40: replaced absolute Windows result path with relative path.
- 41: replaced absolute Windows result path with relative path.
- 42: replaced absolute Windows result path with relative path.
- 43: replaced absolute Windows result path with relative path.
- Historical sampler local drive paths replaced with configurable environment variables.
- Dataset fingerprint preflight added.
- Outputs and execution counts cleared.

Validation: notebook schema validation and Python syntax parsing of all retained code cells. No execution of full dataset, training, or dependency installation; runtime compatibility and equivalence remain unverified. No obvious credential assignments found in retained source during pattern scan; author must review before publication. Historical source inventory is unresolved.
