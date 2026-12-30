"""Who may read a document, and which years it covers."""

from dataclasses import dataclass
from typing import Literal

Role = Literal["employee", "manager"]


@dataclass(frozen=True)
class DocumentMetadata:
    role: Role = "employee"  # "manager" hides the document from employees
    year_start: int | None = None
    year_end: int | None = None


@dataclass(frozen=True)
class Filters:
    """The role comes from the caller. The model chooses only the years."""

    role: Role = "employee"
    year_start: int | None = None
    year_end: int | None = None


PUBLIC = DocumentMetadata()
EMPLOYEE = Filters()
