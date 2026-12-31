"""Column types that SQLAlchemy does not ship."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy.types import UserDefinedType


def format_vector(values: Sequence[float]) -> str:
    """pgvector's text form: ``[0.1,0.2,...]``."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def parse_vector(text: str) -> list[float]:
    return [float(x) for x in text.strip("[]").split(",") if x]


class Vector(UserDefinedType[list[float]]):
    """pgvector's ``vector(n)``, sent and received in its text form.

    The pgvector Python package would do this too, but it pulls in numpy, which the
    serverless build does not otherwise need.
    """

    cache_ok = True

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def get_col_spec(self, **kw: Any) -> str:
        return f"vector({self.dim})"

    def bind_processor(self, dialect: Any) -> Any:
        def process(value: Sequence[float] | None) -> str | None:
            return None if value is None else format_vector(value)

        return process

    def result_processor(self, dialect: Any, coltype: Any) -> Any:
        def process(value: Any) -> list[float] | None:
            if value is None:
                return None
            return parse_vector(value) if isinstance(value, str) else [float(v) for v in value]

        return process
