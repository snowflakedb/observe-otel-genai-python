# Copyright Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exception events without the message and stacktrace. Specific to this fork.

Both can quote the prompt, so unless events carry content, an exception event
records only ``exception.type``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Never

from observeinc.util.genai.utils import fq_exception_type
from opentelemetry.context import Context
from opentelemetry.logs import Logger, LogRecord, SeverityNumber
from opentelemetry.semconv.attributes.exception_attributes import (
    EXCEPTION_TYPE,
)
from opentelemetry.util.types import AnyValue


def drop_exception_details(logger: Logger) -> Logger:
    return _ExceptionTypeOnlyLogger(logger)


class _ExceptionTypeOnlyLogger(Logger):
    def __init__(self, logger: Logger) -> None:
        self._logger = logger

    def enabled(
        self,
        *,
        context: Context | None = None,
        severity_number: SeverityNumber | None = None,
        event_name: str | None = None,
        **_kwargs: Never,
    ) -> bool:
        return self._logger.enabled(
            context=context,
            severity_number=severity_number,
            event_name=event_name,
        )

    def emit(
        self,
        record: LogRecord | None = None,
        *,
        timestamp: int | None = None,
        observed_timestamp: int | None = None,
        context: Context | None = None,
        severity_number: SeverityNumber | None = None,
        severity_text: str | None = None,
        body: AnyValue | None = None,
        attributes: Mapping[str, AnyValue] | None = None,
        event_name: str | None = None,
        exception: BaseException | None = None,
        **_kwargs: Never,
    ) -> None:
        if record is None:
            record = LogRecord(
                timestamp=timestamp,
                observed_timestamp=observed_timestamp,
                context=context,
                severity_number=severity_number,
                severity_text=severity_text,
                body=body,
                attributes=attributes,
                event_name=event_name,
                exception=exception,
            )
        if (raised := record.exception) is not None:
            record = copy.copy(record)
            record.attributes = {
                **(record.attributes or {}),
                EXCEPTION_TYPE: fq_exception_type(raised),
            }
            record.exception = None
        self._logger.emit(record)
