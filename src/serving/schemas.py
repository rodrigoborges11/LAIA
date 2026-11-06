from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

DelaySeverity = Literal["on_time", "moderate_delay", "severe_delay"]

# Date format of the official BTS download, e.g. "1/1/2023 12:00:00 AM"
BTS_DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"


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
            try:
                return datetime.strptime(value, BTS_DATE_FORMAT).date()
            except ValueError:
                pass  # left for pydantic to reject as an invalid date
        return value


class ClassifyRequest(BaseModel):
    instances: list[FlightRecord]


class ClassifyResponse(BaseModel):
    classifications: list[DelaySeverity]
