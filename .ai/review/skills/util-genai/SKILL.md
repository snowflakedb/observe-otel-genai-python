# observe-util-genai review rules

Applies to `util/opentelemetry-util-genai/**`. Derived from upstream's
`.github/instructions/util-genai.instructions.md` at the commit in `UPSTREAM_COMMIT`, with this
fork's own rules added. When a sync changes that file, update this one to match.
`util/opentelemetry-util-genai/AGENTS.md` has the reasoning behind these rules.

Start each comment with `[major]` or `[minor]` and the rule area, e.g. `[major] [api]`.

## 0. Reviewer mindset

Review as a long-term maintainer. Every instrumentation in the repo depends on this package, and
churn here breaks them. Default to backwards-compatible changes. Every public addition is a
long-term commitment, so keep the public API small.

## 1. Semantic conventions first

No code without semconv. If a signal, attribute, or operation isn't in the
[GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/),
the semconv change lands first. Fork-only behavior (see section 8) is the exception.

## 2. Semantic conventions

- Names of attributes, operations, and spans match semconv exactly.
- Use the matching `opentelemetry.semconv` module per namespace (`gen_ai`, `server`, `error`, ...).
  Don't hardcode a name when a constant exists.
- Shared attributes behave the same across invocation types (same conditions, same defaults). If
  semconv lists an attribute for several invocations, set it on all of them.
- Attributes whose value is a structured document (messages, tool definitions, system instructions,
  retrieval documents, ...) are modeled in
  [`models.py`](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py),
  with a JSON schema under `model/gen-ai/gen-ai-*.json`. Check `types.py` changes against the ref
  pinned in `versions.env` (`SEMCONV_GENAI_REF`), not `main`, and flag:
  - a field whose name, optionality, or value type differs from the model, such as required where
    the model says optional, or a field the model doesn't declare;
  - a type added or changed without citing the model it mirrors.

## 3. Public API compatibility

- Don't remove or rename public objects. Deprecate first with a docstring note naming the
  replacement (not `@deprecated`, which is unreliable).
- The `check-util-api` CI job fails when a public object is removed or its signature changes
  compared to `main`. When a PR does this on purpose, ask it to list which released
  `observe-instrumentation-genai-*` packages it checked. A maintainer then adds the
  `Approve Public API check` label.
- Private modules and module-private objects start with `_`. Default to private unless
  instrumentations need it.
- Flag every `Any` in the public API (anything not under a `_`-prefixed module): parameters, return
  types, and dataclass fields. Require the narrowest type that fits: the semconv model's type where
  one exists, `AttributeValue`, or a union or `TypeAlias` of the accepted shapes.

## 4. Invocation shape

- Factory methods accept every sampling-relevant semconv attribute as a parameter. Attributes that
  semconv also marks required are required parameters (no default).
- Factory methods map 1:1 to distinct semconv operation types (inference, embeddings, retrieval,
  tool execution, agent invocation, workflow invocation). Names match the operation unambiguously:
  `create_agent` and `invoke_agent` are different operations, so `agent()` alone is ambiguous.
- Each operation has a factory such as `inference(...)`. Returned invocations can also be used as
  context managers.
- Never construct invocation types directly (`InferenceInvocation(...)`). That skips span creation
  and turns every telemetry call into a silent no-op. Always use the `handler` factory.

## 5. Exception handling

- When catching the library's exceptions to record telemetry, re-raise the original exception
  unchanged.
- Don't raise new exceptions in util code.

## 6. Performance

Keep the hot path tight:

- Avoid per-invocation allocations, and don't let state grow without bound.
- Skip content capture when it is turned off.
- Skip setting span attributes when the span isn't recording.
- Still record attributes that feed metrics: metrics are recorded whether or not the span is
  sampled.

## 7. No copy-paste

Don't copy logic across invocation types. Extract shared helpers.

## 8. Fork-only behavior

This package carries behavior upstream doesn't have, such as the `ALLOW_LIST` content capture
mode, the content length cap (`OBSERVE_GENAI_MAX_CONTENT_LENGTH`), user and conversation ids on
metrics, and `provider_from_host`.

- Fork-only logic lives in its own `_observe_*.py` module (or `observe_*.py` when public) with a
  module docstring that says it is specific to this fork. Flag fork-only logic spread through
  upstream modules beyond the call that hooks it in.
- Fork-only settings are environment variables starting with `OBSERVE_GENAI_`.
- Under `ALLOW_LIST`, every span, event, and metric point keeps only the attributes in the `keep`
  list of `_content_allow_list.json`. Flag a new attribute that carries no content but isn't added
  to `keep` (it would be silently dropped for allow-list users), and flag any content-bearing key
  added to `keep`. Other Observe SDKs share this list, so a change to it should say whether they
  need the same change.
- Tests for fork-only behavior go in `tests/test_observe_*.py`, not in upstream test files.

## 9. Tests

- Every new operation type or attribute change needs tests that check exact attribute names and
  value types against semconv.
- Cover success (`invocation.stop()`), failure (`invocation.fail(exc)`), and conditional attribute
  logic.
- Prefer the public API in tests.

## 10. Documentation

- Docstrings for invocation types and span or event helpers link to the matching semconv operation.
- When attributes are added or changed, the docstring says what is set and when.
- User-visible settings, including fork-only ones, are described in the package `README.rst`.

## 11. PR description

When it applies, the description says which part of the GenAI semantic conventions the change
follows and how instrumentations should use it.
