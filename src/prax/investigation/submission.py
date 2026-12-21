"""Stable, tool-only view for independent graders. Keep the original audit trail."""

from __future__ import annotations


def submission(record: dict) -> dict:
    """Separate the loop's own events from measurements, including failed runs.

    Only recognized, single-field control events are removed. Malformed or
    unknown rows remain visible to the grader. Never rewrite a citation or
    choose between answers on the basis of the outcome.
    """
    rows = []
    for event in record.get("trace", []):
        if isinstance(event, dict) and len(event) == 1:
            if event.get("stage") in ("investigate", "review"):
                continue
            if event.get("correction") == "invalid_finding":
                continue
            assessment = event.get("assessment")
            if isinstance(assessment, dict) and assessment.keys() == {"finding", "status", "gaps"}:
                continue
        rows.append(event)
    return {**record, "schema": "prax-submission-v1", "trace": rows}
