# Build, test matrix, and CI review rules

Derived from upstream's `.github/instructions/build-config.instructions.md` and the shared-config
sections of upstream's `.github/copilot-instructions.md`, at the commit in `UPSTREAM_COMMIT`, with
this fork's release and sync setup in place of upstream's. When a sync changes those files, update
this one to match.

Only review these files, and skip everything else this rule was triggered for: `tox.ini`,
`pytest.ini`, `eachdist.ini`, `versions.env`, root and package `pyproject.toml`,
`**/tests/requirements.*.txt`, `dev-requirements*.txt`, `.github/workflows/**`, and `scripts/**`.

These rules cover what CI can't check: a test env that never runs, a bound that is never
exercised, a check that quietly stops covering ground. All of them pass CI while being wrong.

Start each comment with `[major]` or `[minor]` and the rule area, e.g. `[major] [test-matrix]`.

## 1. Test matrix

A new package under `instrumentation/<pkg>/` must be fully wired into `tox.ini`. Check each of
these, not just the first:

- `envlist`: `py3{11,15}-test-instrumentation-genai-<lib>-latest`,
  `py311-test-instrumentation-genai-<lib>-oldest`, and
  `py314-test-instrumentation-genai-<lib>-conformance`.
- `[testenv] deps`: the factor-conditional `-r .../tests/requirements.<factor>.txt` lines plus
  `{[testenv]test_deps}` / `{[testenv]pytest_deps}`. Requirements install here, not in
  `commands_pre`.
- `[testenv] commands`: the pytest line and, for packages with `tests/test_conformance.py`, a
  separate `-conformance` pytest line, with the regular line using `--ignore` on that file.
- `[testenv:typecheck] deps`: `-e {toxinidir}/instrumentation/<pkg>[instruments]`.

The uv workspace picks up new packages through the `instrumentation/*` glob in the root
`pyproject.toml`, so no edit is needed there.

## 2. Versions and releases

- All published packages share one version, our own and not upstream's. A new package's
  `version.py` matches the others, with no `.dev` suffix.
- The **Build release artifacts** workflow (`scripts/build_release.py`) builds every package under
  `util/` and `instrumentation/` unless its `pyproject.toml` has the `Private :: Do Not Upload`
  classifier. Flag a new package that isn't meant to be published but lacks that classifier.
- A minor release moves the `observe-util-genai` requirement in every instrumentation to the new
  minor (e.g. `>= 0.3.0, <0.4`). Flag a release PR that changes the version without moving the pin.

## 3. Lower bounds

The `oldest` factor sets `UV_RESOLUTION=lowest-direct`, so lower bounds come from `pyproject.toml`,
and `deps-check` already enforces that. Don't repeat what it catches.

What's left to review is whether a changed bound is justified. A raised floor needs a reason in
the PR description (a feature or fix the code now depends on). A lowered floor needs evidence the
older version actually works, not just that the env resolves.

## 4. Pyright scope

`[tool.pyright] include` is opt-in and grows one package at a time. Review changes by direction:

- Adding a package to `include` is welcome. `src/**` is never excluded.
- Excluding a package's `tests/**` and `examples/**` is the current convention when it joins
  `include`, but only as a stopgap. A PR that types its tests and drops the exclusion is an
  improvement.
- Flag the reverse: a package removed from `include`, or a `src/**` path added to `exclude`, to
  make a type error go away.

## 5. Checks and scripts

- A change that narrows what a check scans (a new skip entry, a new excluded path, a `|| true`)
  must say why in the PR description. A check that quietly covers less still reads as passing.
- Skip lists must not weaken a check. Excluding a bare directory name also excludes any real
  source directory with that name. Prefer path-anchored patterns (`*/.tox/*`) over bare names
  (`.tox`).
- Commands in `tox.ini` and `scripts/*.sh` run on Linux and macOS. Flag GNU-only flags in new or
  changed lines (e.g. `xargs --no-run-if-empty`, `sed -i` without a backup suffix, `readlink -f`).
- No developer-local paths in shared config. `.gitignore` already covers `venv*/`, `.venv*/`, and
  `.tox`; flag entries that only make sense on one person's machine.

## 6. Config that packages can override

Root config doesn't reach every package. Before approving a change to a root setting, check
whether a package overrides the same section in its own `pyproject.toml`:

- `pytest.ini` is ignored by packages that define `[tool.pytest.ini_options]`. Today that is
  `claude-agent-sdk`. A new root pytest setting must also be added there, or that block removed.
- The same applies to `[tool.ruff]` and `[tool.pyright]` overrides.

Flag a root-config change whose stated goal ("fixes the warning everywhere") isn't actually
reached for the packages that override it.

## 7. Upstream sync

`scripts/sync_upstream.sh` deletes upstream files this fork doesn't carry. Most of `tox.ini`,
`pyproject.toml`, and the workflows came from upstream, and every difference is a conflict on the
next sync.

- Taking a new upstream package means adding it to `KEEP_UNDER_INSTRUMENTATION` in
  `scripts/sync_upstream.sh`. Keeping a new upstream workflow means adding it to `KEEP_WORKFLOWS`.
  Otherwise the next sync deletes it.
- Flag reformatting or reordering of upstream config beyond what the change needs.
- `build-release-artifacts.yml` and `scripts/build_release.py` are our own and aren't synced.
