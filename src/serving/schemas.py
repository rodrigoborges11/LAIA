from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DelaySeverity = Literal["on_time", "moderate_delay", "severe_delay"]

# Date formats with slashes, month first as in the BTS download,
# e.g. "1/1/2023 12:00:00 AM" or "05/15/2025"
BTS_DATE_FORMATS = ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y")


class FlightRecord(BaseModel):
    """One flight, with the original BTS column names.

    Only information known before the scheduled departure. Fields the model
    does not use are ignored.

    The leaderboard may send null in any field, so the four key fields must be
    present but can be null: one incomplete flight must not fail the whole
    batch. The model gets a missing value and still returns a class for it.
    """

    model_config = ConfigDict(extra="ignore")

    FL_DATE: date | None
    OP_UNIQUE_CARRIER: str | None
    ORIGIN: str | None
    DEST: str | None
    CRS_DEP_TIME: int | None = None
    CRS_ARR_TIME: int | None = None
    CRS_ELAPSED_TIME: float | None = None
    DISTANCE: float | None = None
    OP_CARRIER: str | None = None
    OP_CARRIER_FL_NUM: int | None = None
    TAIL_NUM: str | None = None

    @field_validator("FL_DATE", mode="before")
    @classmethod
    def parse_bts_date(cls, value: object) -> object:
        """Accept the BTS download format besides ISO dates (2025-05-15)."""
        if isinstance(value, str) and "/" in value:
            for date_format in BTS_DATE_FORMATS:
                try:
                    return datetime.strptime(value, date_format).date()
                except ValueError:
                    continue
        return value  # anything else is left for pydantic to validate


# The values the leaderboard documents. Anything else is still accepted, so an
# unexpected value never fails a scored batch, but it is not live traffic.
KNOWN_MODES = ("sandbox", "live")


class ClassifyRequest(BaseModel):
    """A batch from the leaderboard.

    request_id links the predictions to the labels that arrive later on
    /labels. mode tells test traffic (sandbox, January 2024, never scored)
    from scored traffic (live); only live may feed monitoring and drift.
    Both are optional so that manual requests without them still work, and
    mode takes any string: a value outside KNOWN_MODES is logged, not
    rejected, and only "live" may count as live traffic.
    """

    request_id: str | None = None
    mode: str | None = None
    instances: list[FlightRecord] = Field(min_length=1)


class ClassifyResponse(BaseModel):
    classifications: list[DelaySeverity]
