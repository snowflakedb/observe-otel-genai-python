# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!--
Do *NOT* add changelog entries here!

This changelog is managed by towncrier and is compiled at release time.

See [CONTRIBUTING.md](../../CONTRIBUTING.md#4-update-the-changelog) for details.
-->

<!-- changelog start -->

## Version 0.2.0 (2026-12-14)

Based on upstream
[opentelemetry-python-genai](https://github.com/open-telemetry/opentelemetry-python-genai)
at commit `7a576de9`.

### Added

- Add support for configuring content capture modes programmatically in
  `TelemetryHandler`
  ([#840](https://github.com/open-telemetry/opentelemetry-python-genai/pull/840))
- Emit GenAI exception events when an operation fails with an exception.
  ([#1015](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1015))
- Expose `ContextData` in `observeinc.util.genai.invocation` as the base class
  for invocation context data containers.
  ([#1041](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1041))
- Add `realtime_inference` and `user_speech` invocations, realtime session
  started/ended events, and `TranscriptionPart` message part.
  ([#1087](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1087))
- Invocations created with ``_attach_to_context=False`` are made current by
  ``with invocation:``, ``invocation.activate()``, and stream wrappers around
  each read and close.
  ([#1094](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1094))
- Add `observeinc.util.genai.observe_provider.provider_from_host`, which names
  the provider serving an OpenAI- or Anthropic-compatible API at a host.

### Changed

- BREAKING: Record structured GenAI content attributes (input/output messages,
  system instructions, tool definitions, tool call arguments and result,
  retrieval documents) as structured values instead of JSON strings.
  ([#1013](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1013))
- Move `wrapt` to an optional `observe-util-genai[wrapt]` extra (used by
  `observeinc.util.genai.stream` and `observeinc.util.genai.iterator_capture`)
  and remove the unused `opentelemetry-instrumentation` dependency from
  `observe-util-genai`.
  ([#1052](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1052))
- ``invocation.activate()`` fails the invocation when an exception escapes the
  block, and the completion hook runs with the invocation span current.
  ([#1094](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1094))
- BREAKING: Replace `gen_ai.prompt.variable.<key>` attributes with the
  structured `gen_ai.prompt.variables` object attribute on inference spans and
  events.
  ([#1110](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1110))
- GenAI content models now implement ``Mapping`` and are recorded on spans and
  events without an extra conversion pass
  ([#1133](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1133))
- Use `enum.StrEnum` for `Modality` and `Role`. `str(Role.X)` now returns the
  value.
  ([#1167](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1167))
- Require `opentelemetry-api ~= 1.46` and migrate to the stable
  `opentelemetry.logs` API.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))
- Leave `exception.message` and `exception.stacktrace` off the exception events
  unless content goes to events (`EVENT_ONLY` or `SPAN_AND_EVENT`), since the
  error message can quote the prompt. Otherwise the event keeps only
  `exception.type`.

### Deprecated

- Deprecate ``invocation.suspend()``; create invocations with
  ``_attach_to_context=False`` and scope work with ``with invocation:`` or
  ``invocation.activate()``.
  ([#1094](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1094))

### Removed

- Remove `enrich_from_context` from `InferenceInvocation`,
  `EmbeddingInvocation`, `RetrievalInvocation`, and `FetchResponseInvocation`.
  ([#1041](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1041))
- Remove the `completion_hook` parameter from `EmbeddingInvocation`,
  `RetrievalInvocation`, and `ToolInvocation`. The positional parameters after
  it, `provider` on `EmbeddingInvocation` and `name` on `ToolInvocation`, move
  up one place.
  ([#980](https://github.com/open-telemetry/opentelemetry-python-genai/pull/980))

### Fixed

- Preserve outer invocation typed attributes over colliding entries in
  `attributes` and `metric_attributes` dictionaries when enriching from
  context.
  ([#1041](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1041))
- Omit unset optional fields of GenAI message types when converting them with
  `object_to_any_value`, instead of emitting `None`.
  ([#1075](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1075))
- Omit unset optional fields from the files written by the upload completion
  hook, instead of writing `null`.
  ([#1082](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1082))
- Finishing an invocation inside a still-active nested scope no longer replaces
  that scope's context with the caller's.
  ([#1094](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1094))
- `activate()` now fails the invocation when `GeneratorExit` escapes the block,
  such as an async call whose coroutine is closed mid-await, instead of leaving
  its span open.
  ([#1096](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1096))
- Stream wrappers no longer swallow errors from the wrapped stream's
  ``close()`` when the caller's ``with`` block raises, matching uninstrumented
  SDK streams.
  ([#1115](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1115))
- Omit zero `gen_ai.usage.cache_read.input_tokens` and
  `gen_ai.usage.cache_write.input_tokens` on remote agent invocation spans.
  ([#1141](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1141))

## Version 0.1.0 (2026-11-02)

First release. It is based on upstream
[opentelemetry-python-genai](https://github.com/open-telemetry/opentelemetry-python-genai)
at commit `068606f9`, and the entries below describe how it differs from
upstream's last release, `1.3b0`.

### Added

- Add agent call count metrics on LocalAgentInvocation.
  ([#634](https://github.com/open-telemetry/opentelemetry-python-genai/pull/634))
- Check if logger is enabled before emitting inference details event, and set
  event severity to DEBUG per GenAI semantic conventions.
  ([#836](https://github.com/open-telemetry/opentelemetry-python-genai/pull/836))
- Add support for Python 3.15.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))
- Add `OBSERVE_GENAI_CAPTURE_USER_ID_FROM_LIBRARY`, which lets instrumentations
  record a user id passed to the instrumented library as `user.id`, through
  `observeinc.util.genai.user_id.with_library_user_id`.
- Add `OBSERVE_GENAI_METRICS_INCLUDE_CONVERSATION_ID`, which puts
  `gen_ai.conversation.id` on every metric when set to `true`.
- Add `OBSERVE_GENAI_METRICS_INCLUDE_USER_ID`, which puts `user.id` on every
  metric when set to `true`.
- Add a `conversation_id` parameter to `handler.tool()` and
  `handler.retrieval()`, matching `inference()` and `workflow()`.
- Add the `ALLOW_LIST` value for
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`. It captures no content,
  and every span, event and metric keeps only the attributes on a fixed
  allowlist, with no status description or exception message.
- Cap each captured content attribute at 1,048,576 characters by default,
  keeping JSON values valid. Set `OBSERVE_GENAI_MAX_CONTENT_LENGTH` to change
  the cap, or to `0` to turn it off.
- Record `user.id` on every GenAI span started inside
  `observeinc.util.genai.user_id.using_user_id`.
- Record the enclosing agent's `gen_ai.agent.name` on inference, embeddings,
  retrieval and fetch-response spans and their metrics, and on tools created
  without one. It travels on the OTel Context like the conversation id, and
  those handler factories accept an explicit `agent_name`.
- Record the inference token metrics of semantic-conventions-genai#374,
  alongside `gen_ai.client.token.usage`.
- Set `gen_ai.conversation.id` on every span, including tool, embeddings,
  retrieval and fetch-response spans, so all of a conversation's spans appear
  together in Observe.

### Changed

- Import as `observeinc.util.genai` instead of upstream's path, so this package
  can be installed next to the upstream OpenTelemetry GenAI packages without
  overwriting their files.
- Leave the status description off failed spans under `NO_CONTENT` and
  `EVENT_ONLY`, since the error message can quote the prompt. The span keeps
  its ERROR status and `error.type`.

### Deprecated

- Deprecate ``OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT`` environment variable; it
  is now ignored. ``gen_ai.client.inference.operation.details`` events are now
  emitted by default whenever the logger is enabled and can be disabled via
  logger configuration, see
  https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/examples/suppress-inference-event/README.rst
  for examples.
  ([#836](https://github.com/open-telemetry/opentelemetry-python-genai/pull/836))
- Deprecate `record_stream_chunk()` on invocation types other than
  `InferenceInvocation`, where it is now a no-op.
  ([#880](https://github.com/open-telemetry/opentelemetry-python-genai/pull/880))

### Removed

- Drop support for Python 3.10.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))

### Fixed

- Record the `gen_ai.client.operation.time_to_first_chunk` and
  `gen_ai.client.operation.time_per_output_chunk` metrics only for streamed
  inference invocations; streamed agent, workflow and fetch_response
  invocations no longer emit them.
  ([#880](https://github.com/open-telemetry/opentelemetry-python-genai/pull/880))
