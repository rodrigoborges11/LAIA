from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DelaySeverity = Literal["on_time", "moderate_delay", "severe_delay"]

# Date formats with slashes, month first as in the BTS download,
# e.g. "1/1/2023 12:00:00 AM" or "05/15/2025"
BTS_DATE_FORMATS = ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y")


class FlightRecord(BaseModel):
    """One flight, with the original BTS column names.

    Only information known before the scheduled departure. The split between
    required and optional fields is provisional until the model features are
    defined. Fields the model does not use are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    FL_DATE: date
    OP_UNIQUE_CARRIER: str
    ORIGIN: str
    DEST: str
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


class ClassifyRequest(BaseModel):
    instances: list[FlightRecord] = Field(min_length=1)


class ClassifyResponse(BaseModel):
    classifications: list[DelaySeverity]
