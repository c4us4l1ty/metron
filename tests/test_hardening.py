"""Regressions for defects found by the real-data stress harness.

Each test here corresponds to something that actually broke when the API was
fed real scientific files and hostile input:

1. ``float(parameters.get(key, default))`` shipped Python's own
   ``... not 'NoneType'`` to the client for every domain operation.
2. A NUL byte in a ``path`` raised ``ValueError`` out of ``os.stat``, which no
   call site catches, producing HTTP 500.
3. Real instrument exports stack a one-row summary, a footer and a second
   header above the actual table, which the parser rejected as "ragged".
4. Climate datasets store time as calendar dates, which the x column could
   not read at all.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - extra not installed
    TestClient = None

from metron_domains.base import (
    DomainError,
    parse_csv_rows,
    param_float,
    param_int,
    param_optional_float,
    resolve_xy,
)
from metron_api.config import resolve_confined_path

ROOT = Path(__file__).resolve().parent.parent

# Message fragments that must never reach a client.
LEAK_PATTERNS = (
    "Traceback",
    'File "',
    "TypeError",
    "ValueError",
    "NoneType",
    "KeyError",
    "IndexError",
    "AttributeError",
)

DOMAIN_OPERATIONS = [
    ("chemistry", "spectrum"),
    ("chemistry", "calibration"),
    ("biology", "growth"),
    ("biology", "michaelis_menten"),
    ("physics", "decay"),
    ("physics", "oscillation"),
    ("astronomy", "periodicity"),
    ("materials", "stress_strain"),
    ("earth", "seasonal_trend"),
    ("neuroscience", "spike_rate"),
]


def _sample_csv(rows: int = 24) -> str:
    """A positive, decaying, gently wiggly series every domain can attempt."""
    lines = ["x,y"]
    for index in range(rows):
        x = index * 0.5
        y = 100.0 * pow(2.718281828, -x / 8.0) + 0.5 + 0.01 * x
        lines.append(f"{x},{y}")
    return "\n".join(lines)


class ParameterCoercionTests(unittest.TestCase):
    """The ``dict.get(key, default)`` trap: defaults must cover explicit null."""

    def test_null_falls_back_to_the_documented_default(self):
        self.assertEqual(param_float({"confidence_level": None}, "confidence_level", 0.95), 0.95)
        self.assertEqual(param_int({"seed": None}, "seed", 11), 11)
        self.assertIsNone(param_optional_float({"threshold": None}, "threshold"))

    def test_absent_key_also_falls_back(self):
        self.assertEqual(param_float({}, "confidence_level", 0.95), 0.95)
        self.assertEqual(param_int({}, "budget", 1), 1)

    def test_mistyped_values_name_the_parameter_not_python(self):
        for bad in ("abc", "", [1], {"a": 1}, True, float("nan"), float("inf")):
            with self.assertRaises(DomainError) as caught:
                param_float({"confidence_level": bad}, "confidence_level", 0.95)
            message = str(caught.exception)
            self.assertIn("confidence_level", message)
            for pattern in LEAK_PATTERNS:
                self.assertNotIn(pattern, message, f"{bad!r} leaked {pattern!r}: {message}")

    def test_integers_reject_fractional_and_boolean_values(self):
        with self.assertRaises(DomainError):
            param_int({"budget": 2.5}, "budget", 1)
        with self.assertRaises(DomainError):
            param_int({"budget": True}, "budget", 1)
        self.assertEqual(param_int({"budget": "7"}, "budget", 1), 7)

    def test_valid_values_pass_through(self):
        self.assertAlmostEqual(param_float({"confidence_level": 0.9}, "confidence_level", 0.95), 0.9)
        self.assertEqual(param_int({"seed": "3"}, "seed", 0), 3)


class NullBytePathTests(unittest.TestCase):
    """A crafted path must never reach ``os.stat`` and escape as a 500."""

    def test_nul_byte_is_rejected_as_permission_error(self):
        with self.assertRaises(PermissionError):
            resolve_confined_path("examples/ball-track.csv\x00.txt")

    def test_control_characters_are_rejected(self):
        for bad in ("a\x01b.csv", "x\x7f.csv", "\n/etc/passwd"):
            with self.assertRaises(PermissionError):
                resolve_confined_path(bad)

    def test_traversal_is_still_blocked(self):
        with self.assertRaises(PermissionError):
            resolve_confined_path("../../../../etc/passwd")

    def test_missing_file_is_still_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            resolve_confined_path("definitely/not/here.csv")

    def test_legitimate_repo_path_still_resolves(self):
        resolved = resolve_confined_path("examples/ball-track.csv")
        self.assertTrue(resolved.is_file())


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class NullByteAndLeakApiTests(unittest.TestCase):
    def setUp(self):
        from metron_api.app import create_app
        from metron_api.jobs import JobStore

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {
                "METRON_DATA_DIR": self.temp.name,
                "METRON_JOBS_DIR": str(Path(self.temp.name) / "jobs"),
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = TestClient(create_app(store=JobStore(Path(self.temp.name) / "jobs")))

    def test_nul_byte_in_csv_path_is_403_not_500(self):
        response = self.client.post(
            "/v1/domains/physics/decay",
            json={
                "analysis_id": "nul",
                "input": {"type": "csv", "path": "examples/ball-track.csv\x00.txt"},
            },
        )
        self.assertNotEqual(response.status_code, 500, response.text)
        self.assertIn(response.status_code, (403, 404, 422))
        body = response.json()
        self.assertIn("error", body)
        for pattern in LEAK_PATTERNS:
            self.assertNotIn(pattern, body["error"].get("message", ""))

    def test_every_domain_accepts_null_confidence_level_without_leaking(self):
        csv_text = _sample_csv()
        for domain, operation in DOMAIN_OPERATIONS:
            with self.subTest(domain=domain, operation=operation):
                response = self.client.post(
                    f"/v1/domains/{domain}/{operation}",
                    json={
                        "analysis_id": "null-conf",
                        "input": {"type": "csv", "csv_text": csv_text},
                        "parameters": {
                            "x_column": "x",
                            "y_column": "y",
                            "confidence_level": None,
                        },
                    },
                )
                self.assertNotEqual(response.status_code, 500, response.text)
                self.assertIn(response.status_code, (200, 422), response.text)
                payload = response.json()
                if response.status_code == 422:
                    message = payload["error"]["message"]
                    for pattern in LEAK_PATTERNS:
                        self.assertNotIn(
                            pattern, message, f"{domain}/{operation} leaked {pattern!r}: {message}"
                        )
                    self.assertTrue(message.strip(), "empty error message")

    def test_every_domain_accepts_garbage_confidence_level_with_a_named_error(self):
        csv_text = _sample_csv()
        for domain, operation in DOMAIN_OPERATIONS:
            with self.subTest(domain=domain, operation=operation):
                response = self.client.post(
                    f"/v1/domains/{domain}/{operation}",
                    json={
                        "analysis_id": "bad-conf",
                        "input": {"type": "csv", "csv_text": csv_text},
                        "parameters": {
                            "x_column": "x",
                            "y_column": "y",
                            "confidence_level": "not a number",
                        },
                    },
                )
                self.assertNotEqual(response.status_code, 500, response.text)
                if response.status_code == 422:
                    message = response.json()["error"]["message"]
                    self.assertIn("confidence_level", message)

    def test_routing_errors_use_the_documented_envelope(self):
        for path in ("/v1/nope", "/v1/domains/alchemy/spectrum", "/v1/ghost/endpoint"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertNotEqual(response.status_code, 500, response.text)
                body = response.json()
                self.assertIn("error", body)
                self.assertIn("code", body["error"])
                self.assertTrue(body["error"]["message"])


class TwoTableCsvTests(unittest.TestCase):
    """Instrument exports stack several tables into one file."""

    UTM_EXPORT = (
        "Ultimate Force(N),Ultimate Stress(MPa),Area(mm2),Strain(%)\r\n"
        "15700,466,33.6,15.0\r\n"
        "***********End of Summary***********\r\n"
        "Force (N),Position (mm),Stress (MPa)\r\n"
        "0.00,0.00,0.00\r\n"
        "481,0.0453,14.3\r\n"
        "1010,0.154,29.9\r\n"
        "1160,0.187,34.5\r\n"
        "********End***********\r\n"
    )

    def test_picks_the_dominant_table_and_explains_the_choice(self):
        notes = []
        header, rows = parse_csv_rows(self.UTM_EXPORT, notes=notes)
        self.assertEqual(header, ["Force (N)", "Position (mm)", "Stress (MPa)"])
        self.assertEqual(len(rows), 4)
        self.assertTrue(any("more than one table" in note for note in notes), notes)
        self.assertTrue(any("annotation" in note for note in notes), notes)

    def test_summary_row_is_not_mistaken_for_data(self):
        header, rows = parse_csv_rows(self.UTM_EXPORT)
        self.assertNotIn(["15700", "466", "33.6", "15.0"], rows)

    def test_ragged_row_containing_numbers_is_still_a_hard_error(self):
        with self.assertRaises(DomainError) as caught:
            parse_csv_rows("a,b,c\n1,2,3\n4,5\n")
        self.assertIn("row 3", str(caught.exception))
        self.assertIn("Remove it", str(caught.exception))

    def test_footer_only_rows_are_skipped(self):
        notes = []
        header, rows = parse_csv_rows("a,b\n1,2\n*** end ***\n", notes=notes)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(notes), 1)

    def test_plain_files_are_untouched(self):
        header, rows = parse_csv_rows("a,b,c\n1,2,3\n4,5,6\n")
        self.assertEqual(header, ["a", "b", "c"])
        self.assertEqual(len(rows), 2)

    def test_file_with_no_usable_data_is_rejected(self):
        with self.assertRaises(DomainError):
            parse_csv_rows("a,b,c\n*** end ***\n")


class CalendarDateColumnTests(unittest.TestCase):
    """Climate data is dated; the x column must be able to read it."""

    def test_dates_convert_to_decimal_years(self):
        csv_text = "Date,CO2\n1958-03-01,315.70\n1958-04-01,317.46\n1958-05-01,320.04\n1958-06-01,319.03"
        notes = []
        x, y, x_label, y_label = resolve_xy(
            {"type": "csv", "csv_text": csv_text},
            {"x_column": "Date", "y_column": "CO2"},
            x_aliases=["date", "time"],
            y_aliases=["co2", "value"],
            notes=notes,
        )
        self.assertEqual(len(x), 4)
        self.assertAlmostEqual(x[0], 1958.164, places=2)
        self.assertEqual(x_label, "year")
        self.assertEqual(y_label, "CO2")
        self.assertTrue(any("decimal years" in note for note in notes), notes)

    def test_numeric_x_columns_are_untouched(self):
        x, y, x_label, _ = resolve_xy(
            {"type": "csv", "csv_text": "year,temp\n2000,10\n2001,11\n"},
            {"x_column": "year", "y_column": "temp"},
            x_aliases=["year"],
            y_aliases=["temp"],
        )
        self.assertEqual(x, [2000.0, 2001.0])
        self.assertEqual(x_label, "year")

    def test_unparseable_x_column_explains_accepted_formats(self):
        with self.assertRaises(DomainError) as caught:
            resolve_xy(
                {"type": "csv", "csv_text": "when,value\nhello,1\nworld,2\n"},
                {"x_column": "when", "y_column": "value"},
                x_aliases=["when"],
                y_aliases=["value"],
            )
        message = str(caught.exception)
        self.assertIn("neither numeric nor a date", message)
        self.assertIn("1958-03-01", message)


class SeasonalTrendMessageTests(unittest.TestCase):
    """Annual data cannot resolve an annual cycle — say so in plain words."""

    def test_annual_sampling_explains_what_to_do_instead(self):
        from metron_domains.registry import analyze_domain

        csv_text = "year,temp\n" + "\n".join(f"{year},{10 + (year % 7)}" for year in range(1880, 2024))
        with self.assertRaises(DomainError) as caught:
            analyze_domain(
                "earth",
                "seasonal_trend",
                input_spec={"type": "csv", "csv_text": csv_text},
                parameters={"x_column": "year", "y_column": "temp", "period": 1.0},
                analysis_id="annual",
            )
        message = str(caught.exception)
        self.assertNotIn("rank-deficient", message)
        self.assertIn("distinct phase", message)
        self.assertIn("monthly or daily", message)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
