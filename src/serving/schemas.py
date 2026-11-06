from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

DelaySeverity = Literal["on_time", "moderate_delay", "severe_delay"]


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


class ClassifyRequest(BaseModel):
    instances: list[FlightRecord]


class ClassifyResponse(BaseModel):
    classifications: list[DelaySeverity]
