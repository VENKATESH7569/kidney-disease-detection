# Contributing

Thanks for your interest. This is a small personal learning project —
a from-scratch NumPy CNN on synthetic images.

- No real patient data, ever. Do not add medical images or datasets
  without a clear licence and a discussion first.
- Keep the core dependency-light: NumPy only (Pillow optional).
- Run the tests before opening a PR:
  `python -m unittest discover -s tests -v`
- New layers or preprocessing steps should come with tests
  (shape checks, and a gradient check where it applies).
