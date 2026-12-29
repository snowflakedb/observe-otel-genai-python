# Copyright Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""``instrument(content_capturing_mode=...)`` takes precedence over the
environment variable. Specific to this fork."""

from __future__ import annotations

import pytest

from observeinc.instrumentation.genai.claude_agent_sdk import (
    ClaudeAgentSDKInstrumentor,
)
from observeinc.util.genai.types import ContentCapturingMode
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)

from .test_stream import assistant, drive, init, result

MODES = ContentCapturingMode


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("argument", "environment", "captured"),
    [
        (MODES.NO_CONTENT, "SPAN_ONLY", False),
        (MODES.SPAN_ONLY, "NO_CONTENT", True),
        (None, "SPAN_ONLY", True),
        (None, "NO_CONTENT", False),
    ],
)
async def test_the_argument_wins_over_the_environment(
    argument,
    environment,
    captured,
    tracer_provider,
    span_exporter,
    monkeypatch,
    uninstrument_claude_agent_sdk,
):
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", environment
    )
    instrumentor = ClaudeAgentSDKInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider, content_capturing_mode=argument
    )

    await drive(instrumentor._handler, [init(), assistant(), result()])

    spans = span_exporter.get_finished_spans()
    assert spans
    assert (
        any(GenAI.GEN_AI_INPUT_MESSAGES in s.attributes for s in spans)
        is captured
    )
