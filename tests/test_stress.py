"""Adversarial stress regressions: scaling, JSON safety, upload limits, concurrency."""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from metron_api.kernel import python_fallback, run_kernel
from metron_api.world_store import WorldStore, WorldStoreError
from metron_domains import DomainError, analyze_domain, validate_domain_result

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover
    TestClient = None


def _track_csv(count: int, *, bounce_at: float | None = None) -> str:
    rows = ["id,source_id,timestamp_s,x_px,y_px"]
    for index in range(count):
        timestamp = index * 0.01
        if bounce_at is None:
            y = 80.0 - 15.0 * timestamp
        elif timestamp <= bounce_at:
            y = 100.0 + 50.0 * timestamp + 0.5 * 980.0 * timestamp ** 2
        else:
            elapsed = timestamp - bounce_at
            y = (
                100.0 + 50.0 * bounce_at + 0.5 * 980.0 * bounce_at ** 2
                - 250.0 * elapsed + 0.5 * 980.0 * elapsed ** 2
            )
        rows.append(f"f{index},clip,{timestamp:.4f},{10.0 + 40.0 * timestamp:.4f},{y:.4f}")
    return "\n".join(rows) + "\n"


def _small_wav() -> bytes:
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        frames = [int(1000 * math.sin(2.0 * math.pi * 440.0 * i / 8000.0)) for i in range(800)]
        handle.writeframes(b"".join(struct.pack("<h", value) for value in frames))
    return buffer.getvalue()


class ScalingTests(unittest.TestCase):
    def test_long_tracks_remain_fast_and_localize_bounce(self):
        linear = _track_csv(1500)
        bounce = _track_csv(1500, bounce_at=3.0)
        fallback_linear = python_fallback(linear, analysis_id="linear-large")
        self.assertEqual(
            fallback_linear["world_model"]["event_hypotheses"][0]["event_status"],
            "indeterminate",
        )
        fallback_bounce = python_fallback(bounce, analysis_id="bounce-large")
        event = fallback_bounce["world_model"]["event_hypotheses"][0]
        self.assertIn(event["event_status"], ("confirmed", "provisional"))
        self.assertLessEqual(event["start_time_s"], 3.0)
        self.assertGreaterEqual(event["end_time_s"], 3.0)
        self.assertLess(event["end_time_s"] - event["start_time_s"], 0.05)

        invocation = run_kernel(bounce, analysis_id="bounce-large")
        rust_event = invocation.envelope["world_model"]["event_hypotheses"][0]
        self.assertIn(rust_event["event_status"], ("confirmed", "provisional"))
        self.assertLessEqual(rust_event["start_time_s"], 3.0)
        self.assertGreaterEqual(rust_event["end_time_s"], 3.0)

    def test_oversized_request_is_rejected(self):
        if TestClient is None:
            self.skipTest("fastapi/httpx not installed")
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(
                os.environ,
                {
                    "METRON_DATA_DIR": directory,
                    "METRON_JOBS_DIR": str(Path(directory) / "jobs"),
                    "METRON_MAX_REQUEST_BYTES": "1024",
                },
            ):
                from metron_api.app import create_app

                app = create_app()
                client = TestClient(app, raise_server_exceptions=False)
                response = client.post(
                    "/v1/analyses",
                    content=b'{"input":{"type":"csv","csv_text":"' + b"x" * 2048 + b'"}}',
                    headers={"content-type": "application/json"},
                )
                self.assertEqual(response.status_code, 413)
                app.state.world_store.close()


class JsonSafetyTests(unittest.TestCase):
    def test_domain_validation_rejects_non_finite_nested_values(self):
        result = {
            "schema_version": 1,
            "result_kind": "domain_analysis",
            "domain": "x",
            "operation": "y",
            "analysis_id": "a",
            "input_summary": {"parameters": {"threshold": float("inf")}},
            "observations": [{"id": "obs-0", "x": 0.0, "y": 1.0}],
            "measurements": [],
            "models": [],
            "events": [],
            "warnings": [],
            "limitations": ["x"],
            "provenance": {},
        }
        with self.assertRaises(DomainError):
            validate_domain_result(result)

    def test_extreme_magnitudes_raise_clean_domain_errors(self):
        huge_constant = "x,y\n" + "\n".join(f"{index},{1e308}" for index in range(10))
        huge_alt = "x,y\n" + "\n".join(
            f"{index},{1e308 if index % 2 else -1e308}" for index in range(10)
        )
        cases = [
            ("neuroscience", "spike_rate", huge_constant),
            ("astronomy", "periodicity", huge_alt),
            ("materials", "stress_strain", huge_constant),
        ]
        for domain, operation, csv_text in cases:
            with self.subTest(domain=domain):
                with self.assertRaises(DomainError):
                    analyze_domain(
                        domain,
                        operation,
                        input_spec={"type": "csv", "csv_text": csv_text},
                        analysis_id=f"{domain}-huge",
                    )

    def test_world_store_rejects_non_finite_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WorldStore(Path(directory) / "worlds.sqlite3")
            try:
                bad = {
                    "schema_version": 3,
                    "analysis_id": "w",
                    "world_model": {
                        "observations": [
                            {
                                "id": "o1",
                                "source_id": "s",
                                "timestamp_s": 0.0,
                                "coordinates": [1.0, float("nan")],
                            }
                        ]
                    },
                }
                with self.assertRaises(WorldStoreError):
                    store.save_analysis("w", bad)
            finally:
                store.close()

    def test_concurrent_world_saves_get_unique_revisions(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WorldStore(Path(directory) / "worlds.sqlite3")
            try:
                envelope = {
                    "schema_version": 3,
                    "analysis_id": "shared",
                    "world_model": {
                        "observations": [],
                        "entities": [],
                        "calibrations": [],
                        "measurements": [],
                        "relationships": [],
                        "event_hypotheses": [],
                    },
                }
                with ThreadPoolExecutor(max_workers=8) as pool:
                    saved = list(
                        pool.map(
                            lambda index: store.save_analysis(
                                "shared", envelope, reason=f"r{index}"
                            )["revision"],
                            range(24),
                        )
                    )
                self.assertEqual(sorted(saved), list(range(24)))
            finally:
                store.close()


class UploadLimitTests(unittest.TestCase):
    def test_chunked_body_limit_middleware(self):
        from metron_api.app import _ChunkedBodyLimitMiddleware

        async def scenario(body: bytes, limit: int):
            sent: list[dict] = []
            received: list[bytes] = []
            messages = [{"type": "http.request", "body": body, "more_body": False}]

            async def receive():
                if messages:
                    return messages.pop(0)
                await asyncio.sleep(3600)

            async def send(message):
                sent.append(message)

            async def inner(scope, inner_receive, inner_send):
                message = await inner_receive()
                received.append(message.get("body", b""))

            middleware = _ChunkedBodyLimitMiddleware(inner, lambda: limit)
            scope = {"type": "http", "path": "/v1/analyses", "headers": []}
            await middleware(scope, receive, send)
            return received, sent

        received, sent = asyncio.run(scenario(b"12345", 10))
        self.assertEqual(received, [b"12345"])
        self.assertEqual(sent, [])
        received, sent = asyncio.run(scenario(b"x" * 11, 10))
        self.assertEqual(received, [])
        self.assertTrue(sent)
        self.assertEqual(sent[0]["status"], 413)

    def test_audio_upload_not_blocked_by_json_body_limit(self):
        if TestClient is None:
            self.skipTest("fastapi/httpx not installed")
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(
                os.environ,
                {
                    "METRON_DATA_DIR": directory,
                    "METRON_JOBS_DIR": str(Path(directory) / "jobs"),
                    "METRON_MAX_REQUEST_BYTES": "64",
                },
            ):
                from metron_api.app import create_app

                app = create_app()
                client = TestClient(app, raise_server_exceptions=False)
                response = client.post(
                    "/v1/audio",
                    files={"file": ("tone.wav", _small_wav(), "audio/wav")},
                )
                self.assertEqual(response.status_code, 201, response.text)
                app.state.world_store.close()


if __name__ == "__main__":
    unittest.main()
