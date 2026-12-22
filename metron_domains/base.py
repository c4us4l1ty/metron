"""Shared evidence-linked result construction for all scientific domains."""

from __future__ import annotations

import csv
import io
import math
from datetime import datetime
from typing import Any


class DomainError(ValueError):
    """A domain request, input table, or result violates the domain contract."""


def param_float(parameters: dict[str, Any], name: str, default: float) -> float:
    """Read a finite float request parameter.

    ``float(parameters.get(name, default))`` is the natural way to write this
    and it is wrong in both directions: ``dict.get`` only falls back when the
    key is *absent*, so an explicit JSON ``null`` (an emptied form field) reaches
    ``float(None)`` and raises ``TypeError`` whose message — ``... not
    'NoneType'`` — is shipped verbatim to the client. Conversely a mistyped
    value raises ``ValueError`` with Python's wording. Both are replaced here
    by one message that names the parameter.
    """
    value = parameters.get(name, default)
    if value is None:
        return default
    if isinstance(value, bool):
        raise DomainError(f"parameter '{name}' must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise DomainError(f"parameter '{name}' must be a number, got {value!r}") from error
    if not math.isfinite(number):
        raise DomainError(f"parameter '{name}' must be a finite number")
    return number


def param_optional_float(parameters: dict[str, Any], name: str) -> float | None:
    """Read an optional float parameter: absent or ``null`` means "unset"."""
    if parameters.get(name) is None:
        return None
    return param_float(parameters, name, float("nan"))


def param_int(parameters: dict[str, Any], name: str, default: int) -> int:
    """Read a whole-number request parameter; see :func:`param_float`."""
    value = parameters.get(name, default)
    if value is None:
        return default
    if isinstance(value, bool):
        raise DomainError(f"parameter '{name}' must be a whole number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise DomainError(f"parameter '{name}' must be a whole number, got {value!r}") from error
    if not math.isfinite(number) or not number.is_integer():
        raise DomainError(f"parameter '{name}' must be a whole number, got {value!r}")
    return int(number)


def normalize_name(value: str) -> str:
    return "_".join(str(value).strip().lower().replace("-", " ").split())


def parse_csv_rows(csv_text: str, *, notes: list[str] | None = None) -> tuple[list[str], list[list[str]]]:
    """Parse a CSV with a header into raw string rows, tolerating metadata columns.

    Blank header cells get stable ``column_<i>`` names and a UTF-8 BOM is
    stripped from the first header name. Only the selected x/y columns are
    converted to floats later, so real-world tables may carry text metadata
    columns alongside numeric measurements.
    """
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise DomainError("csv_text must be a non-empty string")
    lines = [
        line for line in csv_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) < 2:
        raise DomainError("CSV input requires a header and at least one data row")
    first_line = lines[0]
    if "," in first_line:
        delimiter: str | None = ","
    elif "\t" in first_line:
        delimiter = "\t"
    elif ";" in first_line:
        delimiter = ";"
    else:
        delimiter = None
    if delimiter is not None:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter))
    else:
        rows = [line.split() for line in lines]
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise DomainError("CSV input requires a header and at least one data row")
    # ---- decide which table this file actually contains -----------------
    # Real instrument exports pack several tables into one file: a one-row
    # summary, a free-text footer (``*** End of Summary ***``), a second
    # header, then the detail table. Reading the first row blindly makes every
    # later row look "ragged" and the whole upload fails. Instead take the
    # column count shared by the most numeric rows, tie-broken towards the row
    # the file declares first.
    def _is_numeric(row: list[str]) -> bool:
        if not row:
            return False
        for cell in row:
            try:
                float(cell.strip())
            except ValueError:
                return False
        return True

    numeric_widths: dict[int, int] = {}
    for row in rows:
        if _is_numeric(row):
            numeric_widths[len(row)] = numeric_widths.get(len(row), 0) + 1
    if numeric_widths:
        best_count = max(numeric_widths.values())
        candidates = [width for width, count in numeric_widths.items() if count == best_count]
        target_width = len(rows[0]) if len(rows[0]) in candidates else candidates[0]
    else:
        target_width = len(rows[0])

    header_index = next((index for index, row in enumerate(rows) if len(row) == target_width), 0)

    header = []
    for index, cell in enumerate(rows[header_index]):
        name = cell.strip()
        if index == 0:
            name = name.lstrip("\ufeff")
        header.append(name if name else f"column_{index}")

    data_rows: list[list[str]] = []
    skipped: list[str] = []
    for offset, row in enumerate(rows[header_index + 1 :], start=1):
        row_number = header_index + 1 + offset
        if len(row) == target_width:
            data_rows.append(row)
            continue
        # A row holding no number at all cannot be a measurement: it is a
        # footer, a section title or prose. Drop it and say so. A ragged row
        # that does contain numbers is a genuine data error and still fails.
        if not _is_numeric(row):
            skipped.append(f"row {row_number}: {' | '.join(cell.strip() for cell in row if cell.strip())[:80]}")
            continue
        raise DomainError(
            f"row {row_number} has {len(row)} columns but the table has {len(header)} "
            f"— the row reads {row!r}. Remove it, or prefix annotation lines with '#'."
        )
    if not data_rows:
        raise DomainError("CSV input requires at least one data row after removing annotations")
    if notes is not None:
        if header_index > 0:
            notes.append(
                f"this file holds more than one table; using the {len(header)}-column table that starts at "
                f"row {header_index + 1} ({', '.join(header)}) and ignoring the {header_index} line(s) above it"
            )
        if skipped:
            notes.append(
                f"ignored {len(skipped)} non-data line(s) that look like file annotations "
                f"({'; '.join(skipped[:3])}{'...' if len(skipped) > 3 else ''})"
            )
    return header, data_rows



def parse_csv_table(csv_text: str, *, notes: list[str] | None = None) -> tuple[list[str], list[list[float]]]:
    header, data_rows = parse_csv_rows(csv_text, notes=notes)
    parsed: list[list[float]] = []
    for line_number, row in enumerate(data_rows, start=2):
        try:
            values = [float(cell) for cell in row]
        except ValueError as error:
            raise DomainError(f"line {line_number}: invalid numeric value: {error}") from error
        if not all(math.isfinite(value) for value in values):
            raise DomainError(f"line {line_number}: values must be finite")
        parsed.append(values)
    return header, parsed


def _match_column(header: list[str], selector: Any, aliases: list[str], label: str) -> int:
    normalized = [normalize_name(name) for name in header]
    if isinstance(selector, bool):
        raise DomainError(f"{label} column selector must be a string or integer")
    if isinstance(selector, int):
        if selector < 0 or selector >= len(header):
            raise DomainError(f"{label} column index {selector} is out of range")
        return selector
    if isinstance(selector, str):
        target = normalize_name(selector)
        if target in normalized:
            return normalized.index(target)
        raise DomainError(f"{label} column {selector!r} not found in header {header}")
    normalized_aliases = [normalize_name(alias) for alias in aliases]
    for index, name in enumerate(normalized):
        if name in normalized_aliases:
            return index
    for index, name in enumerate(normalized):
        if any(name.startswith(alias + "_") or name.endswith("_" + alias) for alias in normalized_aliases):
            return index
    return -1



_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m",
)


def _parse_calendar_date(text: str) -> datetime | None:
    value = text.strip()
    if not value:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _decimal_year(moment: datetime) -> float:
    """Express a timestamp as a fraction of its calendar year.

    1 March 1958 -> 1958.164, so ``period: 1.0`` in :func:`resolve_xy`'s
    consumers means exactly one year — which is how every climate dataset
    wants to be read.
    """
    start = datetime(moment.year, 1, 1)
    end = datetime(moment.year + 1, 1, 1)
    return moment.year + (moment - start).total_seconds() / (end - start).total_seconds()


def _dates_to_decimal_years(cells: list[str], label: str) -> list[float]:
    """Convert a column of calendar dates to decimal years, or explain why not."""
    parsed: list[datetime] = []
    for cell in cells:
        moment = _parse_calendar_date(cell)
        if moment is None:
            raise DomainError(
                f"x column {label!r} is neither numeric nor a date: {cell!r}. "
                "Accepted dates look like 1958-03-01, 1958/03/01 or 1958-03-01 12:00:00."
            )
        parsed.append(moment)
    return [_decimal_year(moment) for moment in parsed]


def resolve_xy(
    input_spec: Any,
    parameters: dict[str, Any] | None,
    *,
    x_aliases: list[str],
    y_aliases: list[str],
    notes: list[str] | None = None,
) -> tuple[list[float], list[float], str, str]:
    """Normalize a CSV or series input into finite ``x``/``y`` lists and labels."""
    parameters = parameters or {}
    if not isinstance(parameters, dict):
        raise DomainError("parameters must be an object")
    if not isinstance(input_spec, dict):
        raise DomainError("input must be an object")
    input_type = input_spec.get("type")
    if input_type == "series" or ("x" in input_spec and "y" in input_spec and input_type is None):
        raw_x = input_spec.get("x")
        raw_y = input_spec.get("y")
        if not isinstance(raw_x, list) or not isinstance(raw_y, list):
            raise DomainError("series input requires x and y lists")
        if len(raw_x) != len(raw_y):
            raise DomainError("series x and y must have the same length")
        try:
            x = [float(value) for value in raw_x]
            y = [float(value) for value in raw_y]
        except (TypeError, ValueError) as error:
            raise DomainError(f"series values must be numeric: {error}") from error
        if not all(math.isfinite(value) for value in x + y):
            raise DomainError("series values must be finite")
        x_label = str(parameters.get("x_label") or x_aliases[0])
        y_label = str(parameters.get("y_label") or y_aliases[0])
        return x, y, x_label, y_label

    csv_text = input_spec.get("csv_text")
    if not isinstance(csv_text, str):
        raise DomainError("csv input requires csv_text (resolve local paths before calling the domain layer)")
    header, data_rows = parse_csv_rows(csv_text, notes=notes)
    if len(header) < 2:
        raise DomainError("CSV requires at least two numeric columns")
    x_index = _match_column(header, parameters.get("x_column"), x_aliases, "x")
    y_index = _match_column(header, parameters.get("y_column"), y_aliases, "y")
    if x_index < 0 and "x_column" not in parameters and "y_column" not in parameters:
        x_index = 0
    if y_index < 0 and "x_column" not in parameters and "y_column" not in parameters:
        y_index = 1 if x_index != 1 else 0
    if x_index < 0:
        raise DomainError(f"could not identify x column among {header}; pass parameters.x_column")
    if y_index < 0:
        raise DomainError(f"could not identify y column among {header}; pass parameters.y_column")
    if x_index == y_index:
        raise DomainError("x and y columns must be different")
    if len(data_rows) < 2:
        raise DomainError("at least two data rows are required")
    x_cells = [row[x_index] for row in data_rows]
    try:
        x = [float(cell) for cell in x_cells]
        x_was_dates = False
    except ValueError:
        # Calendar dates are the norm in earth and astronomy tables; refusing
        # them made every real climate dataset unusable.
        x = _dates_to_decimal_years(x_cells, header[x_index])
        x_was_dates = True
    y: list[float] = []
    for position, (line_number, row) in enumerate(zip(range(2, len(data_rows) + 2), data_rows)):
        try:
            y_value = float(row[y_index])
        except ValueError as error:
            raise DomainError(
                f"line {line_number}: selected columns ({header[x_index]!r}, {header[y_index]!r}) must be numeric: {error}"
            ) from error
        if not (math.isfinite(x[position]) and math.isfinite(y_value)):
            raise DomainError(f"line {line_number}: selected x/y values must be finite")
        y.append(y_value)
    if x_was_dates and notes is not None:
        notes.append(
            f"x column {header[x_index]!r} holds calendar dates, so values were converted to decimal years "
            f"({x[0]:.3f} to {x[-1]:.3f})"
        )
    # When the x column was calendar dates, the values are now decimal years,
    # so label them as such — otherwise a slope comes back in "CO2/Date".
    default_x_label = "year" if x_was_dates else header[x_index]
    x_label = str(parameters.get("x_label") or default_x_label)
    y_label = str(parameters.get("y_label") or header[y_index])
    return x, y, x_label, y_label


def quantified(method: str, confidence_level: float, assumptions: list[str]) -> dict[str, Any]:
    return {
        "status": "quantified",
        "method": method,
        "confidence_level": confidence_level,
        "assumptions": list(assumptions),
    }


def not_quantified(reason: str) -> dict[str, Any]:
    return {"status": "not_quantified", "reason": reason}


def make_observation(
    index: int,
    x: float,
    y: float,
    *,
    x_label: str,
    y_label: str,
    source_id: str = "input",
) -> dict[str, Any]:
    if not (math.isfinite(float(x)) and math.isfinite(float(y))):
        raise DomainError("observations must be finite")
    return {
        "id": f"obs-{index}",
        "source_id": source_id,
        "index": index,
        "x": float(x),
        "y": float(y),
        "x_label": x_label,
        "y_label": y_label,
    }


def make_measurement(
    measurement_id: str,
    quantity: str,
    value: list[float] | None,
    *,
    unit: str,
    method: str,
    evidence_ids: list[str],
    coordinate_frame: str = "domain_units",
    status: str = "estimated",
    event_status: str = "indeterminate",
    uncertainty: list[float] | None = None,
    uncertainty_status: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
    assumptions: list[str] | None = None,
    parameter_origins: dict[str, str] | None = None,
) -> dict[str, Any]:
    if status == "indeterminate" and value is not None:
        raise DomainError(f"indeterminate measurement {measurement_id!r} must have value null")
    if value is not None:
        if not isinstance(value, list) or not value:
            raise DomainError(f"measurement {measurement_id!r} value must be a non-empty list or null")
        cleaned = [float(item) for item in value]
        if not all(math.isfinite(item) for item in cleaned):
            raise DomainError(f"measurement {measurement_id!r} value must be finite")
        value = cleaned
    else:
        status = "indeterminate"
    if uncertainty_status is None:
        uncertainty_status = not_quantified("uncertainty was not computed for this domain estimate")
    if uncertainty_status.get("status") == "quantified":
        if uncertainty is None:
            raise DomainError(f"quantified measurement {measurement_id!r} requires uncertainty half-widths")
        if value is None or len(uncertainty) != len(value):
            raise DomainError(f"measurement {measurement_id!r} uncertainty shape does not match value")
        cleaned_uncertainty = [float(item) for item in uncertainty]
        if any(not math.isfinite(item) or item < 0.0 for item in cleaned_uncertainty):
            raise DomainError(f"measurement {measurement_id!r} uncertainty must be finite and non-negative")
        uncertainty = cleaned_uncertainty
    else:
        if uncertainty is not None:
            raise DomainError(f"not-quantified measurement {measurement_id!r} must have uncertainty null")
        uncertainty = None
    if status not in ("observed", "estimated", "calibrated_estimate", "validated", "indeterminate"):
        raise DomainError(f"measurement {measurement_id!r} has unsupported status {status!r}")
    if event_status not in ("confirmed", "provisional", "indeterminate"):
        raise DomainError(f"measurement {measurement_id!r} has unsupported event_status {event_status!r}")
    if event_status == "confirmed" and uncertainty_status.get("status") != "quantified":
        raise DomainError(f"confirmed event measurement {measurement_id!r} requires quantified uncertainty")
    if not isinstance(evidence_ids, list) or not evidence_ids:
        raise DomainError(f"measurement {measurement_id!r} requires at least one evidence reference")
    return {
        "id": measurement_id,
        "quantity": quantity,
        "value": value,
        "uncertainty": uncertainty,
        "unit": unit,
        "coordinate_frame": coordinate_frame,
        "status": status,
        "event_status": event_status,
        "method": method,
        "evidence_ids": list(evidence_ids),
        "limitations": list(limitations or [
            "domain estimate depends on the stated model and input assumptions",
        ]),
        "assumptions": list(assumptions or []),
        "parameter_origins": dict(parameter_origins or {
            "model_parameters": "estimated_from_observations",
        }),
        "uncertainty_status": uncertainty_status,
    }


def build_domain_result(
    *,
    analysis_id: str,
    domain: str,
    operation: str,
    x: list[float],
    y: list[float],
    x_label: str,
    y_label: str,
    parameters: dict[str, Any] | None,
    measurements: list[dict[str, Any]],
    models: list[dict[str, Any]],
    events: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
    provenance: dict[str, Any] | None = None,
    source: dict[str, Any] | None = None,
    calibrations: list[dict[str, Any]] | None = None,
    modality: str | None = None,
) -> dict[str, Any]:
    observations = [
        make_observation(index, x_value, y_value, x_label=x_label, y_label=y_label)
        for index, (x_value, y_value) in enumerate(zip(x, y))
    ]
    observation_ids = [item["id"] for item in observations]
    for model in models:
        if isinstance(model, dict) and not model.get("evidence_ids"):
            model["evidence_ids"] = list(observation_ids)
    result = {
        "schema_version": 1,
        "result_kind": "domain_analysis",
        "domain": domain,
        "operation": operation,
        "analysis_id": analysis_id,
        "modality": modality or "scalar_series",
        "source": source,
        "calibrations": list(calibrations or []),
        "input_summary": {
            "observation_count": len(observations),
            "x_label": x_label,
            "y_label": y_label,
            "x_range": [min(x), max(x)] if x else None,
            "y_range": [min(y), max(y)] if y else None,
            "parameters": dict(parameters or {}),
        },
        "observations": observations,
        "measurements": measurements,
        "models": list(models),
        "events": list(events or []),
        "warnings": list(warnings or []),
        "limitations": list(limitations or [
            "domain results are model-dependent estimates, not ground truth",
        ]),
        "provenance": {
            "module": f"metron_domains.{domain}",
            "method_version": "1",
            "kernel_contract_compatible": True,
            **dict(provenance or {}),
        },
    }
    validate_domain_result(result)
    from metron_evidence import attach_common_evidence
    attach_common_evidence(result)
    return result


def _validate_finite_json(value: Any, path: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise DomainError(f"domain result field {path} must be finite")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_finite_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise DomainError(f"domain result field {path} has a non-string key")
            _validate_finite_json(item, f"{path}.{key}")
        return
    raise DomainError(f"domain result field {path} is not JSON-serializable")


def validate_domain_result(result: Any) -> bool:
    if not isinstance(result, dict):
        raise DomainError("domain result must be an object")
    if result.get("schema_version") != 1 or result.get("result_kind") != "domain_analysis":
        raise DomainError("unsupported domain result contract")
    _validate_finite_json(result, "result")
    for field in ("domain", "operation", "analysis_id"):
        if not isinstance(result.get(field), str) or not result[field].strip():
            raise DomainError(f"domain result requires non-empty {field}")
    observations = result.get("observations")
    if not isinstance(observations, list):
        raise DomainError("domain result observations must be a list")
    observation_ids: set[str] = set()
    for item in observations:
        if not isinstance(item, dict):
            raise DomainError("observation must be an object")
        observation_id = item.get("id")
        if not isinstance(observation_id, str) or not observation_id or observation_id in observation_ids:
            raise DomainError("observation IDs must be unique non-empty strings")
        observation_ids.add(observation_id)
        for axis in ("x", "y"):
            value = item.get(axis)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise DomainError(f"observation {observation_id!r} {axis} must be finite")
    measurement_ids: set[str] = set()
    for item in result.get("measurements", []):
        if not isinstance(item, dict):
            raise DomainError("measurement must be an object")
        measurement_id = item.get("id")
        if not isinstance(measurement_id, str) or not measurement_id or measurement_id in measurement_ids:
            raise DomainError("measurement IDs must be unique non-empty strings")
        measurement_ids.add(measurement_id)
        evidence_ids = item.get("evidence_ids")
        if not isinstance(evidence_ids, list) or not evidence_ids:
            raise DomainError(f"measurement {measurement_id!r} requires evidence_ids")
        unknown = [evidence for evidence in evidence_ids if evidence not in observation_ids]
        if unknown:
            raise DomainError(f"measurement {measurement_id!r} cites unknown evidence {unknown}")
        value = item.get("value")
        uncertainty = item.get("uncertainty")
        status = item.get("uncertainty_status")
        if not isinstance(status, dict) or status.get("status") not in ("quantified", "not_quantified"):
            raise DomainError(f"measurement {measurement_id!r} has invalid uncertainty_status")
        if value is not None and (
            not isinstance(value, list)
            or any(
                isinstance(entry, bool)
                or not isinstance(entry, (int, float))
                or not math.isfinite(float(entry))
                for entry in value
            )
        ):
            raise DomainError(f"measurement {measurement_id!r} value must be a finite numeric list")
        if status.get("status") == "quantified":
            if not isinstance(value, list) or not isinstance(uncertainty, list) or len(value) != len(uncertainty):
                raise DomainError(f"measurement {measurement_id!r} uncertainty shape mismatch")
            if any(
                isinstance(entry, bool)
                or not isinstance(entry, (int, float))
                or not math.isfinite(float(entry))
                or float(entry) < 0
                for entry in uncertainty
            ):
                raise DomainError(f"measurement {measurement_id!r} has invalid uncertainty")
        elif uncertainty is not None:
            raise DomainError(f"measurement {measurement_id!r} not_quantified must have null uncertainty")
        if item.get("event_status") == "confirmed" and status.get("status") != "quantified":
            raise DomainError(f"confirmed event measurement {measurement_id!r} requires quantified uncertainty")
        for field in ("quantity", "unit", "coordinate_frame", "status", "event_status", "method"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise DomainError(f"measurement {measurement_id!r} missing {field}")
        if item.get("value") is None and item.get("status") != "indeterminate":
            raise DomainError(f"missing value measurement {measurement_id!r} must be indeterminate")
        if item.get("status") == "indeterminate" and item.get("value") is not None:
            raise DomainError(f"indeterminate measurement {measurement_id!r} must have null value")
        if not isinstance(item.get("limitations"), list) or not item["limitations"]:
            raise DomainError(f"measurement {measurement_id!r} requires limitations")
        if "parameter_origins" in item:
            origins = item.get("parameter_origins")
            if not isinstance(origins, dict):
                raise DomainError(f"measurement {measurement_id!r} parameter_origins must be an object")
            allowed_origins = {
                "observed", "user_supplied", "instrument_calibrated",
                "estimated_from_observations", "inferred_under_model",
                "assumed", "unidentifiable",
            }
            for key, origin in origins.items():
                if not isinstance(key, str) or origin not in allowed_origins:
                    raise DomainError(f"measurement {measurement_id!r} has invalid parameter origin {origin!r}")
        if "assumptions" in item and not isinstance(item.get("assumptions"), list):
            raise DomainError(f"measurement {measurement_id!r} assumptions must be a list")
    for event in result.get("events", []):
        if not isinstance(event, dict):
            raise DomainError("event must be an object")
        evidence_ids = event.get("evidence_observation_ids")
        if not isinstance(evidence_ids, list) or not evidence_ids:
            raise DomainError("domain events require evidence_observation_ids")
        unknown = [evidence for evidence in evidence_ids if evidence not in observation_ids]
        if unknown:
            raise DomainError(f"event cites unknown evidence {unknown}")
    return True


__all__ = [
    "DomainError",
    "build_domain_result",
    "make_measurement",
    "make_observation",
    "not_quantified",
    "parse_csv_rows",
    "parse_csv_table",
    "quantified",
    "resolve_xy",
    "validate_domain_result",
]
