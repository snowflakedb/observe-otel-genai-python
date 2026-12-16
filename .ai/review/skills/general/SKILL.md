# General review rules

Derived from upstream's `.github/copilot-instructions.md` at the commit in `UPSTREAM_COMMIT`,
with this fork's rules from `AGENTS.md` and `CONTRIBUTING.md` added. When a sync changes upstream's
review rules, update this file to match.

Report problems the diff introduces or makes worse. Before reporting, name the changed line, the
rule it breaks, and what goes wrong because of it. Don't repeat existing review comments or flag
unrelated pre-existing issues. For a missing test, name the behavior that could regress without it.

Start each comment with `[major]` or `[minor]` and the section name, e.g. `[major] [scope]`.

## What not to flag

CI already runs these checks on every PR. Don't repeat what they report:

| Check | Covers |
| --- | --- |
| `precommit` (ruff, ruff-format, uv-lock, rstcheck) | Lint, formatting, import order, line length, `uv.lock` freshness, RST syntax |
| `typecheck` (pyright, strict) | Type errors in packages listed under `[tool.pyright] include` |
| `spellcheck` (codespell) | Spelling |
| `shellcheck` | Shell scripts |
| `readme` | `README.rst` renders on PyPI |
| `license-header-check` | Missing license headers |
| `check-versions` | Packages not sharing one version |
| `deps-check` (`scripts/check_deps.py`) | `_instruments` matching `pyproject.toml`, the `observe-util-genai` pin, pins in `tests/requirements.oldest.txt`, missing `oldest` requirement files |
| `check-util-api` | Removed or changed public objects in `observe-util-genai` |
| `changelog` workflow | Direct edits to `CHANGELOG.md`, missing changelog fragments |
| `test` matrix | Test failures in the `oldest`, `latest`, and `conformance` envs |

Review what a check can't decide: whether the change is correct, whether it matches the GenAI
semantic conventions, whether it does what the PR says, and whether it weakens or bypasses a check.

## Top checks

- **Duplication.** Flag blocks of about 5 or more lines copied across modules, wrappers, or
  sync/async variants, and helpers rewritten when the package or `observe-util-genai` already has
  one.
- **Dead code.** Flag unused parameters, fields, aliases, imports, and helpers; tests that only
  exercise dead code; and attributes set again after being passed to a `handler.*()` factory.
  ```python
  # Flag
  inv = handler.inference(provider, model, server_address=host)
  inv.request_model = model  # already passed to the factory
  ```
- **Comments and docs.** Flag comments that restate the code, describe history ("previously",
  "now we"), justify the change, or no longer match the code.
- **Types.** Flag `Any`/`object` annotations, `type: ignore` comments, and `getattr`/`hasattr` on
  objects whose type is known. Pyright doesn't catch these.
- **User-facing docs** (`README.rst`, public docstrings, changelog fragments). Flag text that is
  wordy, mentions private names or implementation details, is boilerplate, or no longer matches
  the behavior.
- **Scope.** Flag changes unrelated to the PR's goal, reverts of recently merged unrelated changes
  (a stale branch), and titles, descriptions, or changelogs that don't match the diff.
- **Version-specific code.** Flag branches for specific dependency versions (conditional imports,
  no-op fallbacks) that no test in the `oldest` or `latest` env runs.

## Staying close to upstream

This repo is a fork of `open-telemetry/opentelemetry-python-genai`. Every line that differs from
upstream is a merge conflict on the next sync. These rules apply to code that came from upstream:
everything except the Claude Agent SDK package
(`instrumentation/opentelemetry-instrumentation-genai-claude-agent-sdk`), which is our own.

- **Where the change belongs.** Vendor-neutral work (framework version support, correctness fixes,
  missing standard attributes, new semantic conventions) belongs upstream. Flag such a change
  unless the PR description says one of these: upstream rejected it, upstream won't land it in
  time, it is specific to Observe, or it is a fix we carry while the upstream PR is in review. In
  the last case, the description must link the upstream PR.
- **No extra differences.** Flag reformatting, reordering, or reorganizing upstream code, and
  renames beyond the `observeinc` import namespace. Class names, environment variables, entry point
  groups, and directory names stay upstream's.
- **Keep fork-only code separate.** Flag edits to an upstream test where a new
  `test_observe_*.py` file next to it would do. Prefer putting fork-only logic in its own
  `_observe_*.py` module over spreading it through upstream files.
- **Fork-only settings.** New environment variables that only this fork reads start with
  `OBSERVE_GENAI_` and are read in `observe-util-genai`, not in an instrumentation.
- **License headers.** New files written by us start with `# Copyright Snowflake Inc.`. Files that
  came from upstream keep `Copyright The OpenTelemetry Authors`.

## Changelog fragments

Fragments live in `<package>/.changelog/` and hold one short line.

- A fork-only change uses `+<short-name>.<type>`. A change that has an upstream PR uses that
  upstream PR's number, `<number>.<type>`. Flag a fragment named after this repo's PR number:
  changelog links point at upstream, so it would link to an unrelated PR.
- Types are `added`, `changed`, `deprecated`, `removed`, `fixed`.
- Flag fragments for test-only, tooling, or internal changes. Those use the `Skip Changelog` label.
- Flag a fragment that includes the PR number in its text.

## PR description

- Flag a description that doesn't say what the change does, or, for a feature, why.
- When it applies, the description should say which part of the GenAI semantic conventions the
  change follows.
- A fix we carry while upstream reviews it must link the upstream PR.
