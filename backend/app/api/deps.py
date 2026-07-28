"""Shared FastAPI dependencies."""

from __future__ import annotations

import duckdb
from fastapi import Request


def db(request: Request) -> duckdb.DuckDBPyConnection:
    """Per-request cursor on the process-wide in-memory DuckDB.

    Cursors are cheap clones sharing the same database; handlers run in the
    threadpool, so each request needs its own.
    """
    return request.app.state.con.cursor()
