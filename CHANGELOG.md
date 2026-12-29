# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org). Until 1.0, minor versions may change the API.

## [Unreleased]

## [0.1.0]

First public release. A rewrite of the earlier `custom.evals` proof of concept; see
[docs/migration.md](docs/migration.md) for what moved and which scores were wrong.

### Added

- Metrics for text, JSON, retrieval, agent tool calls, OCR, personal data and latency.
- Model judges with structured output, voting, caching and claim-level faithfulness.
- Cascades that call a model only when cheaper checks cannot decide.
- A parallel runner with gates, and comparison of two runs with confidence intervals.
- The `plumbeval` command, with JSON, Markdown and JUnit reports.
- OpenAI, Anthropic and LiteLLM clients, and a small protocol for others.
- OpenTelemetry spans.
