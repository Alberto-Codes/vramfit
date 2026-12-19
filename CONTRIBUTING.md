# Contributing to vramfit

Thanks for your interest in contributing to vramfit! This guide covers everything you need to get started.

## Reporting Issues

Use the [Issues page](https://github.com/Alberto-Codes/vramfit/issues).
Two templates exist:

- **Bug report** -- the exact command, the expected and actual result,
  the environment (GPU, driver, CUDA version), and any artifact the
  command read or wrote. A bug without a reproduction gets one request
  for it, then closes.
- **Question or proposal** -- a question about how the tool works, or a
  problem statement with a proposed change.

## Support

One maintainer triages issues, without a fixed schedule. The maintainer
answers reproducible bugs, questions the docs do not answer, and
proposals that name the ADR or docs page they touch. The maintainer
does not debug a scan or pack on hardware they cannot reach, and does
not support runtimes, quantization formats, or GPUs outside the
[README requirements](README.md#requirements). A scan or pack question
can consume a day of GPU time, so a report without a reproduction stays
unanswered.

Issues labeled `chart`, `chart:discuss`, `chart:research`, or
`chart:task` belong to a multi-session effort the maintainer runs under
the convention in [docs/explanation/charting.md](docs/explanation/charting.md),
and plain issues carry no such label.

## Prerequisites

- **Python** >= 3.12
- **uv** with `uv audit` (tested with 0.13.6) -- [install guide](https://docs.astral.sh/uv/getting-started/installation/)
- **git**
- **pre-commit** -- [install guide](https://pre-commit.com/#install)
- **CUDA GPU** -- only for `-m gpu` tests; everything else runs on CPU

## Fork and Clone

```bash
# 1. Fork the repo on GitHub (click "Fork" button)
# 2. Clone your fork
git clone https://github.com/<your-username>/vramfit.git
cd vramfit

# 3. Add the upstream remote
git remote add upstream https://github.com/Alberto-Codes/vramfit.git

# 4. Create a feature branch
git checkout -b feat/<scope>-<description>
```

## Development Setup

```bash
# Install in development mode with all dev dependencies
uv sync --dev

# Verify installation
uv run vramfit --help
```

## Pre-Commit Hooks

vramfit uses pre-commit hooks to catch issues before they reach CI. Pre-commit is not a project dependency -- if you don't have it yet, see the [install guide](https://pre-commit.com/#install). Then activate the hooks:

```bash
pre-commit install
```

Hooks that run on each commit:

| Hook | What it checks |
|------|---------------|
| yamllint | YAML syntax and formatting |
| actionlint | GitHub Actions workflow validity |
| ruff-check | Python linting |
| ruff-format | Python code formatting |
| uv-lock | Lockfile is in sync with pyproject.toml |
| uv-audit | Known vulnerabilities in the lockfile and the running uv version |
| ty | Type checking |
| pytest | Fast suite: unit + contract (hermetic) |
| import-linter | Hex layers, domain purity, no heavy ML deps (ADR-0008) |
| loc-check | 300/320 code-line cap per module |
| doc-refs | Docs reference living module paths |
| docvet | Docstring quality on staged files |

All hooks must pass before the commit succeeds. A **pre-push** hook
additionally runs the full suite (thorough hypothesis profile, e2e via
subprocess, 90% coverage gate). Install both stages:

```bash
pre-commit install --hook-type pre-commit --hook-type pre-push
```

## Quality Gates

All seven gates must pass before opening a PR. Run them locally:

```bash
uv run ruff check .                  # Linting
uv run ruff format --check .         # Format check
uv run ty check                      # Type checking
uv run pytest -m "not gpu and not integration"  # Tests (CI enforces 90% coverage)
uv run lint-imports                  # Hex layers + domain purity
uv run python scripts/check_loc.py src  # File size cap (300/320 code lines)
uv run python scripts/check_banned_terms.py  # Pre-rename tool name (#154)
uv run docvet check --all            # Docstring quality
```

To auto-fix linting and formatting issues:

```bash
uv run ruff check --fix .
uv run ruff format .
```

## Coding Standards

- `from __future__ import annotations` at the top of every file
- Google-style docstrings on all public functions and classes
- Type hints on all function signatures (`list[str]`, not `List[str]`)
- 88-char soft limit (formatter), 100-char hard limit (linter)
- 300 code lines per module (soft), 320 hard -- decompose, don't excuse.
  Code lines exclude comments and docstrings (`scripts/check_loc.py`)
- No relative imports (full package paths only)

## Testing

```bash
uv run pytest                  # Default: fast suite (unit + contract)
uv run pytest -m e2e           # Console-script flows via subprocess
uv run pytest -m contract      # Verified-fake port suites only
uv run pytest -k test_name     # Single test by name
HYPOTHESIS_PROFILE=thorough uv run pytest -m "not gpu and not integration"
```

Test naming convention: `test_<what>_<condition>_<expected_result>`

Tiers per [ADR-0009](docs/adr/0009-testing-strategy.md): `unit` (pure
logic + hypothesis properties), `contract` (verified fakes — required
for every new port), `integration` (real resources, resource-gated),
`e2e` (console script), plus `gpu`/`slow` axes.

Two assisted `Q2_0` pack suites read `VRAMFIT_LLAMA_CPP_BIN`, a
directory holding built `llama-quantize` and `llama-bench`.
`test_q2_0_stock_toolchain` runs a 64-wide expert stack, and
`test_q2_0_real_row_widths` runs the 30B target's own 2688 and 1856.
Both skip when the variable is unset, when a tool is missing, or when
the scan extra is absent. Both carry the `integration` and `slow`
markers, so the default run deselects them.

GPU-dependent tests must carry the `gpu` marker and skip cleanly when CUDA is
absent -- CI runners have no GPU, so anything unmarked must pass on CPU.

## Commit Conventions

Commits follow the [Conventional Commits](https://www.conventionalcommits.org/) format:

```
type(scope): description
```

| Type | Purpose |
|------|---------|
| feat | New feature |
| fix | Bug fix |
| docs | Documentation only |
| refactor | Code restructuring |
| test | Adding or updating tests |
| chore | Maintenance tasks |
| perf | Performance improvements |
| ci | Workflows and release machinery |

**Scopes:** scan, plan, pack, cli, config, docs, arch, domain, ports, adapters

**Examples:**

```
feat(scan): add per-layer KL-divergence sensitivity metric
fix(plan): respect kv-headroom when solving the bit budget
docs(pack): document vLLM checkpoint layout
```

**Which types reach the changelog.** release-please lists `feat`, `fix`, and
`perf` in the release notes. Those three types cut a release. It hides `docs`,
`refactor`, `test`, `chore`, and `ci`, which cut no release on their own. Two
markers override the hidden list. A `!` breaking marker and a `Release-As:`
footer each force a release from any type. This repo writes docs ahead of
code, so a documentation commit must not mark a release on its own. Describe
user-facing documentation in the `feat` or `fix` commit that proves it.
[`release-please-config.json`](release-please-config.json) holds the
authoritative lists. A type absent from that file cuts no release and reaches
no changelog.

Do not add `Co-Authored-By` trailers to commits.

## Pull Request Process

1. Push your branch to your fork: `git push -u origin feat/<scope>-<description>`
2. Open a **draft** PR against `upstream/main` (non-draft PRs trigger automated review prematurely)
3. Fill out the [PR template](.github/PULL_REQUEST_TEMPLATE.md) -- remove HTML comments, keep visible content. The PR title becomes the squash-commit subject and (later) the release-please changelog entry, so it must follow conventional commits: `type(scope): description`
4. All CI checks must pass before review
5. PRs are squash-merged to keep a linear history

## CI Security Policy

Dated note, 2026-08-10 (ticket [#76](https://github.com/Alberto-Codes/vramfit/issues/76)).
This section records the fork-PR policy and the repository settings that
enforce it. Settings are not self-documenting, so this note is the record.
The author of a change to a setting, a secret, or a workflow trigger must
amend this note in the same PR.

**Verified 2026-12-18 (#623).** CI and CodeQL run on pull requests
and pushes to main. CodeQL also runs weekly. Neither workflow uses
the release secret.

- Release Please uses `RELEASE_PLEASE_TOKEN` on pushes to main.
  The maintainer rotated it on 2026-12-18. A release branch push
  must trigger the same checks as a contributor push.
- Publishing a release triggers PyPI publishing. TestPyPI uses a
  manual dispatch. Both use trusted publishing.
- The default `GITHUB_TOKEN` is read-only.
- Actions cannot create or approve pull requests with that token.
- Fork workflows require approval for all outside collaborators.

The `main-protection` ruleset blocks force pushes and deletion.
It requires a pull request, resolved review threads, lint, type-check,
boundaries, docvet, CodeQL analyze and the CPU test matrix. Copilot
reviews ready pull requests. No actor has a ruleset bypass.

**Rules.**

- Workflows must not use `pull_request_target`. That trigger grants the
  job the base repository's secrets and a write token. The bug lands
  when such a job checks out fork-PR code
  ([Securely using pull_request_target](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target)).
- Workflows must not check out fork-PR code in a job that holds a secret
  or a write token. One recorded exception: the `codeql.yml` analyze job
  holds `security-events: write` and checks out PR code. GitHub caps
  fork-PR tokens at read-only, so the write scope applies only to
  same-repository runs.
- The author of a workflow change that needs `pull_request_target` or an
  elevated checkout must amend this note in the same PR.

**Why.** Fork pull requests run untrusted code on shared runners.
Keep credentials out of those jobs. Require approval before an outside
contributor consumes runner time.

## Dependency Vulnerabilities

Run `bash scripts/audit.sh` with the same uv executable you use for
development. CI and pre-commit run that command. It checks every
locked dependency group and extra with `uv audit --locked`. A second
audit checks the running uv version using temporary script metadata.
Either failure stops the gate.

The [upstream scanner](https://github.com/owenlamont/uv-secure#deprecation-notice)
retired in favor of `uv audit`. Removing it also removes its vulnerable
orjson dependency (#628). The old crash retry (#46) applied only to
that scanner.

Upgrade a vulnerable package with `uv lock --upgrade-package <pkg>`.
If no fix exists, check whether the dependency can be removed.
Report unresolved advisories on the tracker. Keep the gate blocking.

**One unfixed advisory the scanner no longer reports.**
GHSA-4j2p-28q2-5m79 / CVE-2026-69112 declares `accelerate` <= 1.14.0
affected. The `scan` extra floors `accelerate` at 1.15, which sits
outside that range, so the audit is green. The upgrade cleared the
scanner. It did not fix the vulnerability.

Upstream declined the fix and closed PR 4214 on 2026-09-08. `accelerate`
1.15.0 ships the vulnerable `os.path.join` over unchecked `weight_map`
values byte-identical to 1.14.0. Neither version checks that path with
`realpath`, `commonpath`, `is_relative_to`, or `.resolve()`.

vramfit is safe for a different reason. vramfit never calls the affected
entry points, `load_checkpoint_in_model` and
`load_checkpoint_and_dispatch`. vramfit reads the shard index itself,
and that reader refuses a `weight_map` entry outside the model
directory.

vramfit reaches `accelerate` transitively. The scan meter calls
`from_pretrained` with `device_map`, and `transformers` loads the
checkpoint from there. A direct call to either entry point is one way
to move this exposure. A `transformers` upgrade that changes how a
model loads is another. Read this note in either case. The scanner will
not warn you. The audit needs no exception.

## Key Constraints

- Keep heavy ML dependencies (torch, transformers) out of the base install -- they live behind the `scan` and `pack` extras (ADR-0005)
- Never use relative imports
- Never use `__main__.py` (entry point is `[project.scripts]`)
- Always target `main` for PRs (single-branch workflow)
