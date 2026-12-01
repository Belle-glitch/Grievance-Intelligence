"""Entry point for the local Grievance Root-Cause Intelligence API."""

from sqlite3 import Error as SQLiteError
from typing import Literal

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi_offline import FastAPIOffline
from pydantic import BaseModel

from .dashboard import router as dashboard_router

app = FastAPIOffline(
    title="Grievance Root-Cause Intelligence",
    version="0.1.0",
    redoc_url=None,
    swagger_ui_parameters={"validatorUrl": None},
)
app.include_router(dashboard_router)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
    # The default error payload can include submitted complaint text.
    return JSONResponse(status_code=422, content={"detail": "Check the fields in the request."})


@app.exception_handler(SQLiteError)
async def database_error(_: Request, __: SQLiteError) -> JSONResponse:
    return JSONResponse(
        status_code=503, content={"detail": "The activity log is unavailable. Start with make api."}
    )


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


@app.get("/health", tags=["Health"])
async def health() -> HealthResponse:
    """Report whether the API process is responding."""
    return HealthResponse()
