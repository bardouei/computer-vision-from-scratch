# Contributing

Branch from current `main` and keep each pull request focused on one pipeline. Include the input type, observed output and expected behavior. State whether verification used fixtures, a live model or a camera.

## Test a change

Follow [Testing](TESTING.md) to create a separate environment for each pipeline. From [face-detection](face-detection/) or [pose-coach](pose-coach/), run `python -m unittest discover -s tests -v`. From [road-defect-segmentation](road-defect-segmentation/), run `python -m pytest -q`.

Use synthetic frames, controlled landmarks or temporary files for regression tests. Keep camera recordings, personal images and generated predictions out of commits. For model changes, document the source, revision, license and expected preprocessing in the relevant guide.

## Versioning

Track each pipeline's CLI, dependency constraints and model revision separately. Record path changes, breaking output changes and migration steps under [Unreleased](CHANGELOG.md#unreleased). For a packaged distribution, update the version in its `pyproject.toml` when releasing it. Include a model revision separately from the package version.
