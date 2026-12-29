# Contributing

Bug reports and pull requests are welcome. For anything larger than a fix, open an issue first so we
can agree on the approach before you spend time on it.

## Setup

```bash
git clone https://github.com/anjijava16/plumbeval
cd plumbeval
uv sync --group dev --all-extras
uv run pytest
uv run ruff format . && uv run ruff check . && uv run mypy
```

The tests need no API key and no network. The provider tests run the real SDKs against a local server.

## Adding a metric

1. Write it in the matching file under `src/plumbeval/metrics/` and export it from `__init__.py`.
   That also makes it available in configs.
2. Add no dependencies to the core. If a metric needs one, put it behind an extra.
3. Test the edge cases: empty output, identical input, several references. If a well-known library
   computes the same thing, test against it.
4. Add a line to `docs/metrics.md`, including when the metric misleads.

A metric must never return a number when it could not measure. Raise an exception; the framework turns
it into an error.

## Changing a judge's prompt

Changing the wording changes people's scores. Say in the pull request what you tested it on, and mention
it in the changelog. If you change the shared system prompt, raise `_PROMPT_VERSION`.

## Releasing

1. Update `src/plumbeval/_version.py` and `CHANGELOG.md`.
2. Create a GitHub release with the tag `vX.Y.Z`. The `release` workflow checks that the tag matches,
   runs the tests and publishes to PyPI.

The first release needs a one-time setup. On PyPI, under *Publishing*, add a pending trusted publisher
with project `plumbeval`, owner `anjijava16`, repository `plumbeval`, workflow `release.yml` and
environment `pypi`. On GitHub, create an environment called `pypi`. No token is stored anywhere.
