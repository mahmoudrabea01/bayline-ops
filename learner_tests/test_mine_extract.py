"""My additional tests for the extraction helper."""

import pytest

from bayline.assist.extract import ParseError, parse_extraction
from bayline.models import Topic
from bayline.tracking_numbers import make_tracking_number


def test_primary_topic_is_added_when_missing_from_topics():
    raw = '{"primary_topic":"delay",' '"topics":["return"],' '"tracking_numbers":[]}'

    result = parse_extraction(raw)

    assert result.primary_topic == Topic.DELAY
    assert result.topics == ("delay", "return")


def test_topics_must_be_a_list():
    raw = '{"primary_topic":"delay",' '"topics":"delay",' '"tracking_numbers":[]}'

    with pytest.raises(ParseError):
        parse_extraction(raw)


def test_topic_items_must_be_valid_strings():
    raw = (
        '{"primary_topic":"delay",' '"topics":["delay", 123],' '"tracking_numbers":[]}'
    )

    with pytest.raises(ParseError):
        parse_extraction(raw)


def test_valid_tracking_number_is_normalised():
    tracking_number = make_tracking_number(123)

    raw = (
        '{"primary_topic":"other",'
        '"topics":["other"],'
        f'"tracking_numbers":["{tracking_number.lower()}"]'
        "}"
    )

    result = parse_extraction(raw)

    assert result.tracking_numbers == (tracking_number,)


def test_tracking_numbers_must_be_a_list():
    raw = (
        '{"primary_topic":"other",'
        '"topics":["other"],'
        '"tracking_numbers":"BYL260411871"}'
    )

    with pytest.raises(ParseError):
        parse_extraction(raw)


def test_missing_primary_topic_raises_parse_error():
    raw = '{"topics":["delay"],"tracking_numbers":[]}'

    with pytest.raises(ParseError):
        parse_extraction(raw)


def test_wrong_check_digit_is_invalid():
    tracking_number = make_tracking_number(123)

    wrong_tracking_number = tracking_number[:-1] + str(
        (int(tracking_number[-1]) + 1) % 10
    )

    raw = (
        '{"primary_topic":"other",'
        '"topics":["other"],'
        f'"tracking_numbers":["{wrong_tracking_number}"]'
        "}"
    )

    result = parse_extraction(raw)

    assert result.tracking_numbers == ()
    assert result.invalid_tracking_mentions == (wrong_tracking_number,)
