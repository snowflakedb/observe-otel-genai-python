# Instrumentation review rules

Applies to `instrumentation/**`. Derived from upstream's
`.github/instructions/instrumentation.instructions.md` at the commit in `UPSTREAM_COMMIT`, with
references to files and packages this fork doesn't have replaced by this fork's own. When a sync
changes that file, update this one to match. `instrumentation/AGENTS.md` has the reasoning behind
these rules.

Start each comment with `[major]` or `[minor]` and the rule area, e.g. `[major] [tests]`.

## Top checks

Go through these on every PR before the detailed sections.

**Tests.** For every new or changed instrumented method, list which of these are missing and flag
the PR. Only count variants the API actually has and paths that apply to it: sync | async |
streaming | provider error | stream closed early | content capture on | content capture off
(content absent).
- For a fix or behavior change, flag tests that would pass without it. Tests that only add
  coverage are fine. Require exact values when the value is the contract; presence, absence,
  length, or substring checks are fine when those are the behavior under test.
- Flag tests that call `_private` helpers or hand-built SDK mocks instead of the instrumented
  library's public API.
- Flag changes that drop coverage of a previously tested path (deleted cassettes, removed
  branches, fixtures forced onto a different API mode).

**Types and speculative code.**
- Flag `Any`/`object` in signatures and `getattr`/`hasattr` on known SDK types. Flag reads of
  fields, params, or methods that don't exist in every supported library version, and guards for
  cases the library never produces.
  ```python
  # Flag
  def _set_response(inv, response: Any) -> None:
      inv.response_model_name = getattr(response, "model", None)


  # Prefer
  def _set_response(inv: InferenceInvocation, response: ChatCompletion) -> None:
      inv.response_model_name = response.model
  ```

**Semantic convention values.**
- Flag `gen_ai.provider.name` fallbacks other than `unknown` (e.g. the framework name),
  `gen_ai.agent.id` set from a local object id or name, finish reasons defaulted instead of
  mapped, and spans or metric points emitted per retry.
- When the client can be pointed at another provider's endpoint (OpenAI- or Anthropic-compatible
  APIs), the provider must come from `observeinc.util.genai.observe_provider.provider_from_host`.
  Flag a package-local host-to-provider map.
- Flag sampling-relevant values (agent name, conversation id) set after the `handler.*()` call.

**Values and finalization.**
- Flag `x or default` / `if x:` on numeric or boolean telemetry values, and placeholder `''`/`0`
  for missing values.
  ```python
  # Flag
  inv.temperature = kwargs.get("temperature") or None
  # Prefer
  if (temperature := kwargs.get("temperature")) is not None:
      inv.temperature = temperature
  ```
- Flag code paths that start an invocation without reaching `stop()`/`fail()`.

**Messages and content.**
- Flag `json.dumps`/`str()` results assigned to util message or tool fields,
  `TextPart(content=str(block))` or `GenericPart` for non-text blocks, and branches that silently
  drop block types the library documents.
- Flag message parts, tool definitions, or streamed text built when content capture is disabled.
- Flag any deprecated util API, such as `LLMInvocation`, `GenericPart`, deprecated part aliases or
  fields, `get_telemetry_handler()`, and `invocation.suspend()`.

**Versions.**
- Flag patches of optional or version-specific symbols that break `instrument()` or uninstrument
  when the symbol is missing, patches applied to re-exporting modules instead of the defining
  class, and version-specific branches no `oldest`/`latest` test reaches.

**Performance.** Flag per-call work that can run once at instrument time (imports, signature
inspection, feature checks; binding each call's arguments is per-call work), per-chunk stream
processing that re-joins or re-parses everything so far, and blocking work on async paths.

**Errors.** Flag telemetry code that can raise into the user's call or import (e.g. unguarded
base64/JSON parsing). Also flag broad `try`/`except` around whole wrappers or around util calls.
Extraction should be typed so it can't raise, with narrow `try`/`except` only around parsing
untyped data.

**Spans.** Flag duplicate spans when one wrapped entry point calls another for the same logical
operation (distinct nested operations like agent tool calls or nested workflows keep their
spans), and code that turns off or changes the library's own telemetry by default.

**Util helpers.** Flag package-local copies of provider-agnostic helpers (base64/data URLs,
provider-name maps) that exist in, or belong in, `observe-util-genai`.

**Conformance.** In packages that ship `tests/conformance/`, every semconv operation the package
emits needs a scenario. Flag new attributes, modes, or streaming variants no scenario exercises,
and `expected_metrics` not updated when the util adds a signal.

**Return contract.** Flag wrappers that change the returned type or shape (`isinstance` breaks, a
coroutine becomes a value), trigger work early (`raw_response.parse()`, reading request bodies,
iterating inputs before the SDK), change values the library receives (pass-through wrappers like
`IteratorCapture` are fine), or replace functions without `@functools.wraps`.

**Context.** Flag paths where the invocation's span stays current in the caller's context after
the call returns (streams, tool streams, raw responses, early returns); async invocations started
when the coroutine is created instead of inside it; and suppressed context detach errors.

**Parity.** Check sync/async counterparts and callers of changed shared helpers for the same bug.
Unrelated pre-existing bugs in sibling instrumentations are follow-ups, not reasons to expand the
PR.

## 0. Reviewer mindset

Review as a long-term maintainer.

For a new instrumentation, check the library's docs and its runtime dependencies. If it depends on
`opentelemetry-api` (or other `opentelemetry-*` packages) at runtime, or documents a first-party
OpenTelemetry plugin, flag it: the library may already emit its own telemetry. Also flag a new
instrumentation upstream could carry, unless the PR says why it belongs here (see "Before you write
code here" in `CONTRIBUTING.md`).

For changes to existing instrumentations, prefer backwards compatibility. Breaking changes need a
reason in the PR; prefer opt-in or additive changes.

## 1. Telemetry and configuration through `observe-util-genai`

- Spans, logs, metrics, and events must go through `observe-util-genai`
  (`observeinc.util.genai`). Direct use of `Tracer`, `Meter`, `Logger`, or event APIs is not
  allowed, and neither is importing a private `observeinc.util.genai._*` module.
- `TelemetryHandler` must get the dotted instrumentation package path as
  `instrumentation_scope_name` and the package's `__version__` as `instrumentation_scope_version`.
  `__package__` is fine when it resolves to that exact path. Each package checks this with a
  `TelemetryHandlerScopeTest` subclass. `get_telemetry_handler()` is deprecated; flag new uses.
- Content capture, hooks, and other shared settings belong to the util. Flag instrumentations that
  add their own environment variables, settings, or hook interfaces.
- Completion hooks follow the util's contract (reference: `OpenAIInstrumentor` in
  `instrumentation/opentelemetry-instrumentation-genai-openai/src/observeinc/instrumentation/genai/openai/__init__.py`):
  `_instrument` resolves `kwargs.get("completion_hook") or load_completion_hook()` and passes it to
  `TelemetryHandler`. Flag instrumentations that define their own hook interface, call
  `on_completion` directly, wrap the hook in `try/except`, drop the `load_completion_hook()`
  fallback, or don't pass `completion_hook` through `instrument()`.
- Message content, prompts, and tool call arguments must only be set through the util's content
  capture path, never as unconditional span or log attributes.
- Adding attributes to invocations created by the util is fine.
- Captured request properties that may hold iterators use `IteratorCapture`. Flag bypassing it,
  draining or replaying iterators, wrapping unrelated arguments, capturing when disabled, snapshots
  taken before the SDK reads the value, and a missing `observe-util-genai[wrapt]` extra in
  `pyproject.toml`.
- Streaming responses subclass the util's `SyncStreamWrapper` / `AsyncStreamWrapper`
  (`observeinc.util.genai.stream`, needs `observe-util-genai[wrapt]`). The invocation is created
  with `_attach_to_context=False`, the SDK call runs inside `with invocation.activate():`, and the
  wrapper gets the invocation through `super().__init__(stream, invocation)`. Flag hand-written
  stream wrappers, calling `invocation.stop()` when the SDK returns the stream, calling the
  deprecated `invocation.suspend()`, and overriding `_execution_context()` on an invocation-backed
  wrapper.
- Instrumentation must not change what a call returns or when its work happens. Flag work the SDK
  didn't do (building a result early to read telemetry from it), a changed return type
  (`isinstance`/`__class__` must still resolve to the original; `wrapt.ObjectProxy` is the usual
  way), and replacement functions missing `@functools.wraps(original)`. Full transparency isn't
  always possible; prefer the least intrusive option.
- If the util is missing a capability, it lands in the util first.

## 2. Which operations a package emits

Apply the checks in `instrumentation/AGENTS.md` ("Decide what the library supports"). Flag:

- An operation the library hands off to another instrumentable library (e.g. a framework calling
  `openai` under the hood). It belongs to that library's instrumentation.
- An operation the library has no concept of: inference or embeddings unless the library itself
  makes the model call; `invoke_agent` unless it models agents; `invoke_workflow` unless it models
  workflows, graphs, or complex agents.

## 3. Semantic conventions

- Attributes, spans, events, and metrics must match the
  [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/tree/main/docs/gen-ai).
- Attribute names come from the semconv attribute modules under `opentelemetry.semconv`, not
  hardcoded strings. `gen_ai.*` names come from
  `opentelemetry.semconv._incubating.attributes.gen_ai_attributes`.
- For attributes with a known value set, use the generated enum (e.g. `GenAiOutputTypeValues`)
  instead of string literals.
- Flag `Any`, a dict, a `TypedDict`, or another ad-hoc value built for an attribute that semconv
  models in
  [`models.py`](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py)
  (messages, tool definitions, system instructions, retrieval documents, ...). These must use the
  matching `observeinc.util.genai.types` dataclass.
- Flag `GenericPart`. It is deprecated; content maps to a specific part type or is dropped.
- Flag a local workaround for a util type that can't hold what the provider returns (dropping the
  data, stuffing it into an unrelated field, bypassing the type). The util type must be extended.
- If a signal isn't in semconv yet, wait for semconv.

## 4. Exception handling

- When catching the library's exceptions to record telemetry, re-raise the original exception
  unchanged.
- Flag telemetry-finalizing handlers that catch `Exception` instead of `BaseException`, which
  misses `asyncio.CancelledError` and similar.
- Don't raise new exceptions in instrumentation or telemetry code.

## 5. Tests

- Cover sync and async variants of every instrumented public API when both exist.
- Cover streaming and non-streaming variants when both exist.
- Flag missing iterator tests for nested values, partial reads, errors, or file-backed content.
- Cover the happy path and errors. For errors, at least: provider error or endpoint unavailable,
  stream interrupted by the network, stream closed early by the caller, and an exception raised by
  the caller inside the `with ...stream(...) as stream:` block before the stream is drained.
- Provider calls replay recorded VCR cassettes that are committed with the test; CI only replays.
  The Claude Agent SDK package has no HTTP layer in our process and uses synthetic recordings in
  `tests/recordings/` instead, so the cassette rules don't apply to it.
- Tests check exact attribute names and value types against the semconv spec.
- Test against the oldest and latest supported library versions through
  `tests/requirements.{oldest,latest}.txt` and the `oldest`/`latest` `tox.ini` factors.
- `tests/conftest.py` uses the shared fixtures through
  `pytest_plugins = ["observeinc.test_util_genai.fixtures", "observeinc.test_util_genai.vcr"]`
  (without the `vcr` entry when the package has no cassettes). Flag local copies of the in-memory
  provider/exporter setup or the VCR serializer.
- Before cassettes are committed, the conftest's `vcr_config` must scrub account-identifying values
  (`filter_headers` for requests, `scrub_response_headers_overwrite` for responses), such as
  `authorization`, `openai-organization`, `openai-project`, `Set-Cookie`, and response-body fields
  tied to a real account.
- Conformance packages ship `tests/conformance/<scenario>.py` modules, each with a subclass of
  `observeinc.test_util_genai.conformance.Scenario` that sets `expected_spans` and
  `expected_metrics` and implements `run(...)`, plus a `tests/test_conformance.py` that runs them
  through `observeinc.test_util_genai.conformance.run_conformance`.

## 6. Examples

A new instrumentation ships a minimal example under the package's `examples/`, with a `manual/`
and a `zero-code/` (auto-instrumentation) variant.

## 7. README

- Each package's `README.rst` is its PyPI description. Flag user-visible changes to the public API,
  configuration (environment variables, `instrument()` keyword arguments), supported operations or
  span types, or examples that don't update the package `README.rst`.
- Flag README claims the code doesn't back up: options, span types, or metrics it doesn't emit.

## 8. Package naming and versioning

- An instrumentation lives in `instrumentation/opentelemetry-instrumentation-genai-<name>/` (the
  directory keeps upstream's name), is published as `observe-instrumentation-genai-<name>`, and
  imports as `observeinc.instrumentation.genai.<name>`.
- All published packages share one version, our own and not upstream's. `version.py` holds the next
  release version with no `.dev` suffix.

## 9. Dependency versions

- Flag `pyproject.toml` changes that pin to exact patch ranges (`== x.y.z` or `~= x.y.z`) without
  need. Prefer ranges that allow minor updates (`~= x.y` or `>= x.y.z, < (x+1)`).
- OpenTelemetry beta packages (`opentelemetry-instrumentation`, `opentelemetry-semantic-conventions`)
  use `>=` with the next major as the upper bound (e.g. `>= 0.64b0, <1`), not `~=`.
- Keep shared OpenTelemetry requirements (`opentelemetry-api`, `opentelemetry-instrumentation`,
  `opentelemetry-semantic-conventions`) consistent across packages.
- `observe-util-genai` is pinned to the current util minor (e.g. `>= 0.2.0, <0.3`).
