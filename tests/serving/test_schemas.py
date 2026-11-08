from datetime import date

import pytest
from pydantic import ValidationError

from serving.schemas import ClassifyRequest, ClassifyResponse, FlightRecord

FLIGHT = {
    "FL_DATE": "2025-05-15",
    "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "JFK",
    "DEST": "LAX",
    "CRS_DEP_TIME": 830,
    "DISTANCE": 2475.0,
}


def test_flight_record_parses_bts_columns():
    flight = FlightRecord(**FLIGHT)

    assert flight.FL_DATE == date(2025, 5, 15)
    assert flight.ORIGIN == "JFK"
    assert flight.CRS_DEP_TIME == 830


@pytest.mark.parametrize(
    "value", ["2025-05-15", "5/15/2025 12:00:00 AM", "5/15/2025", "05/15/2025"]
)
def test_flight_date_accepts_iso_and_bts_formats(value):
    flight = FlightRecord(**{**FLIGHT, "FL_DATE": value})

    assert flight.FL_DATE == date(2025, 5, 15)


@pytest.mark.parametrize("value", ["15/05/2025", "not a date", "2025-13-01"])
def test_invalid_flight_date_is_rejected(value):
    with pytest.raises(ValidationError):
        FlightRecord(**{**FLIGHT, "FL_DATE": value})


def test_optional_fields_default_to_none():
    flight = FlightRecord(
        FL_DATE="2025-05-15", OP_UNIQUE_CARRIER="AA", ORIGIN="JFK", DEST="LAX"
    )

    assert flight.CRS_DEP_TIME is None
    assert flight.TAIL_NUM is None


def test_extra_fields_are_ignored():
    flight = FlightRecord(**FLIGHT, ARR_DELAY=42.0)

    assert "ARR_DELAY" not in flight.model_dump()


@pytest.mark.parametrize("field", ["FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST"])
def test_missing_required_field_is_rejected(field):
    flight = {k: v for k, v in FLIGHT.items() if k != field}

    with pytest.raises(ValidationError):
        FlightRecord(**flight)


def test_request_requires_instances():
    with pytest.raises(ValidationError):
        ClassifyRequest.model_validate({})


def test_request_rejects_empty_instances():
    with pytest.raises(ValidationError):
        ClassifyRequest(instances=[])


def test_response_only_accepts_known_classes():
    ClassifyResponse(classifications=["on_time", "moderate_delay", "severe_delay"])

    with pytest.raises(ValidationError):
        ClassifyResponse(classifications=["late"])
