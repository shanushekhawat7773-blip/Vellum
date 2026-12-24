"""CSV parser and validator for StudyRAG evaluation datasets."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

REQUIRED_COLUMNS = ("question", "expected_file", "expected_page", "answerable")

EVAL_CSV_TEMPLATE = (
    "question,expected_file,expected_page,answerable\n"
    '"What is the main topic introduced on page 1?",lecture_01.pdf,1,true\n'
    '"What is the instructor''s phone number?",,,false\n'
)


class DatasetValidationError(ValueError):
    """Raised when an uploaded evaluation CSV does not match the required schema."""


@dataclass(frozen=True)
class EvalQuestion:
    """One row from an evaluation CSV."""

    question: str
    expected_file: str
    expected_page: int | None
    answerable: bool


def _parse_bool(raw: str, row_num: int) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise DatasetValidationError(
        f"Row {row_num}: 'answerable' must be true/false (got '{raw}')."
    )


def parse_eval_csv(csv_text: str) -> list[EvalQuestion]:
    """Parse and strictly validate `question,expected_file,expected_page,answerable` CSV."""
    if not csv_text or not csv_text.strip():
        raise DatasetValidationError("Evaluation CSV is empty.")

    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise DatasetValidationError("Evaluation CSV is missing a header row.")

    header_set = {col.strip().lower() for col in reader.fieldnames if col}
    missing = [col for col in REQUIRED_COLUMNS if col not in header_set]
    if missing:
        raise DatasetValidationError(
            f"Evaluation CSV is missing required columns: {', '.join(missing)}. "
            f"Expected: {', '.join(REQUIRED_COLUMNS)}."
        )

    questions: list[EvalQuestion] = []
    for row_num, raw_row in enumerate(reader, start=2):
        row = {k.strip().lower(): (v or "").strip() for k, v in raw_row.items() if k}
        question = row.get("question", "")
        if not question:
            raise DatasetValidationError(f"Row {row_num}: 'question' cannot be empty.")

        answerable = _parse_bool(row.get("answerable", ""), row_num)
        expected_file = row.get("expected_file", "")
        raw_page = row.get("expected_page", "")
        expected_page: int | None = None

        if answerable:
            if not expected_file:
                raise DatasetValidationError(
                    f"Row {row_num}: answerable questions require 'expected_file'."
                )
            try:
                expected_page = int(raw_page)
            except ValueError as exc:
                raise DatasetValidationError(
                    f"Row {row_num}: answerable questions require an integer 'expected_page'."
                ) from exc
            if expected_page < 1:
                raise DatasetValidationError(f"Row {row_num}: 'expected_page' must be >= 1.")
        elif raw_page:
            try:
                expected_page = int(raw_page)
            except ValueError as exc:
                raise DatasetValidationError(
                    f"Row {row_num}: 'expected_page' must be blank or a positive integer."
                ) from exc

        questions.append(
            EvalQuestion(
                question=question,
                expected_file=expected_file,
                expected_page=expected_page,
                answerable=answerable,
            )
        )

    if not questions:
        raise DatasetValidationError("Evaluation CSV contains no question rows.")
    return questions
