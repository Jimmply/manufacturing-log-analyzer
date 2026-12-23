# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use
**Security → Report a vulnerability** on this repository to send a private
report.

Only the latest commit on `main` is supported.

## API keys

The analyzer reads LLM API keys from environment variables
(`GEMINI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`) or
from `--api-key`. The dashboard shows the key field as a password field.

- Copy `.env.example` to `.env` for local keys. `.env` is in `.gitignore`.
  Never commit it.
- `--api-key` on the command line can end up in your shell history. Prefer the
  environment variable.
- If a key leaks, revoke it at the provider first, then remove it from the
  repository.

## Automated checks

- CI runs `pip-audit` against the requirements files and Ruff's security
  rules (`S`, from flake8-bandit) on every push, every pull request and once a
  week.
- CodeQL scans the Python code and the workflow files.
- Dependabot opens weekly update PRs for Python packages and GitHub Actions.
- The pre-commit hooks block committed private keys.
