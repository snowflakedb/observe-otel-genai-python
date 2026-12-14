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

- Add support for configuring content capture modes programmatically
  ([#840](https://github.com/open-telemetry/opentelemetry-python-genai/pull/840))
- Trace legacy completions (`client.completions.create`), sync, async and
  streamed, as `text_completion` operations.
  ([#1137](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1137))

### Changed

- Require `observe-util-genai` from the same minor release, `>= 0.2.0, <0.3`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
- Require `opentelemetry-api ~= 1.46`.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))

### Fixed

- Record `tool_call` instead of `tool_calls`/`function_call` in
  `gen_ai.response.finish_reasons`.
  ([#1049](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1049))
- Fix chat spans from `chat.completions.stream()` not ending when the `with`
  block is exited before the stream is fully read, and record exceptions raised
  inside the block.
  ([#1054](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1054))
- Report `gen_ai.provider.name` from the base URL host, so an OpenAI client
  pointed at Snowflake Cortex, Azure, Bedrock, Groq, DeepSeek, xAI, Mistral, or
  Gemini no longer reports `openai`.

## Version 0.1.0 (2026-11-02)

First release. It is based on upstream
[opentelemetry-python-genai](https://github.com/open-telemetry/opentelemetry-python-genai)
at commit `068606f9`, and the entries below describe how it differs from
upstream's last release, `1.3b0`.

### Added

- Add support for Python 3.15.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))

### Changed

- Import as `observeinc.instrumentation.genai.openai` instead of upstream's
  path, so this package can be installed next to the upstream OpenTelemetry
  GenAI packages without overwriting their files.
- Publish as `observe-instrumentation-genai-openai`, depending on
  `observe-util-genai` in place of `opentelemetry-util-genai`. Use it in place of
  upstream's `opentelemetry-instrumentation-genai-openai`.

### Removed

- Remove ``OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT`` environment variable.
  ``gen_ai.client.inference.operation.details`` events are now emitted by
  default whenever the logger is enabled and can be disabled via logger
  configuration, see
  https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/examples/suppress-inference-event/README.rst
  for examples.
  ([#836](https://github.com/open-telemetry/opentelemetry-python-genai/pull/836))
- Drop support for Python 3.10.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))

### Fixed

- Fix embedding dimension counts for explicitly requested base64 responses
  without changing the SDK's returned embeddings.
  ([#981](https://github.com/open-telemetry/opentelemetry-python-genai/pull/981))
