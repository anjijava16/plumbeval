# Security

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/anjijava16/plumbeval/security/advisories/new), not in a
public issue. Fixes go into the latest release.

Known limits, so they do not come as a surprise:

- Config files can import Python code. Only run configs you trust.
- Judges can be manipulated by the text they evaluate. See `docs/judges.md`.
- JSON reports and the verdict cache can contain text from your dataset.
