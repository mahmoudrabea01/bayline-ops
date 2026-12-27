"""Request a first extraction from the model."""

import json
from dataclasses import dataclass
from typing import Any

from bayline.llm import ChatMessage, ChatRequest
from bayline.models import Topic
from bayline.tracking_numbers import is_valid, normalise


class ParseError(ValueError):
    """Raised when an extraction response cannot be parsed or validated."""


@dataclass(frozen=True)
class Extraction:
    """Structured result extracted from a customer message."""

    primary_topic: Topic
    topics: tuple[str, ...]
    tracking_numbers: tuple[str, ...]
    invalid_tracking_mentions: tuple[str, ...]


PROMPT = (
    'Return one JSON object only, with no code fences, with "primary_topic", "topics" '
    'and "tracking_numbers". '
    "Topics: status_question, delay, return, damage, address_change, claim_followup, "
    "billing, other. Return tracking numbers as a plain list of strings exactly as "
    "written in the message."
)


def build_request(message) -> ChatRequest:
    """Build a request for one customer message."""
    return ChatRequest(
        (ChatMessage("system", PROMPT), ChatMessage("user", message.body))
    )


def extract_raw(client, message) -> str:
    """Return the model's reply without interpreting it."""
    return client.complete(build_request(message)).text


def _find_json_object(raw: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()

    for index, char in enumerate(raw):
        if char != "{":
            continue

        try:
            result, _ = decoder.raw_decode(raw, index)
        except json.JSONDecodeError:
            continue

        if isinstance(result, dict):
            return result

    raise ParseError("No valid JSON object found in model response")


def _parse_topic(value: Any) -> Topic:
    if not isinstance(value, str):
        raise ParseError("Topic must be a string")

    try:
        return Topic(value)
    except ValueError:
        raise ParseError(f"Invalid topic: {value}") from None


def _parse_topics(values: Any) -> tuple[str, ...]:
    if not isinstance(values, list):
        raise ParseError("Topics must be a list")

    topics = []

    for value in values:
        topic = _parse_topic(value)
        topics.append(topic.value)

    topics = tuple(sorted(set(topics)))

    return topics


def parse_extraction(raw: str) -> Extraction:
    """Parse and validate the model's extraction response."""
    data = _find_json_object(raw)

    primary_topic = _parse_topic(data.get("primary_topic"))
    topics = _parse_topics(data.get("topics"))

    topics = tuple(sorted(set(topics) | {primary_topic.value}))

    raw_numbers = data.get("tracking_numbers")

    if not isinstance(raw_numbers, list):
        raise ParseError("Tracking numbers must be a list")

    if not all(isinstance(value, str) for value in raw_numbers):
        raise ParseError("Each tracking number must be a string")

    valid_numbers = []
    invalid_numbers = []

    for value in raw_numbers:
        number = normalise(value)

        if is_valid(number):
            valid_numbers.append(number)
        else:
            invalid_numbers.append(number)

    valid_numbers = tuple(sorted(set(valid_numbers)))
    invalid_numbers = tuple(sorted(set(invalid_numbers)))

    return Extraction(
        primary_topic=primary_topic,
        topics=topics,
        tracking_numbers=valid_numbers,
        invalid_tracking_mentions=invalid_numbers,
    )


def extract(client, message) -> Extraction:
    """Extract and validate structured information from a customer message."""
    return parse_extraction(extract_raw(client, message))
