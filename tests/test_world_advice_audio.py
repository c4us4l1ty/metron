"""Tests for world-state revisions/corrections, advice, audio channels, and ground-truth benchmarks."""

import io
import json
import math
import os
import struct
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock


try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover
    TestClient = None


def _linear_csv() -> str:
    rows = ["id,source_id,timestamp_s,x_px,y_px"]
    for index in range(6):
        t = index * 0.1
        rows.append(f"f{index},clip,{t:.1f},{index * 1.0:.3f},{index * 1.0:.3f}")
    return "\n".join(rows) + "\n"


def _bounce_csv() -> str:
    rows = ["id,source_id,timestamp_s,x_px,y_px"]
    for index in range(15):
        timestamp = round(index * 0.1, 3)
        if timestamp <= 0.7:
            x = 20 + 45 * timestamp
            y = 60 + 250 * timestamp + 0.5 * 110 * timestamp ** 2
        else:
            elapsed = timestamp - 0.7
            x = 20 + 45 * timestamp
            y = 60 + 250 * 0.7 + 0.5 * 110 * 0.49 - 170 * elapsed + 0.5 * 110 * elapsed ** 2
        rows.append(f"frame-{index},clip,{timestamp},{x:.4f},{y:.4f}")
    return "\n".join(rows) + "\n"


def _write_test_wav(path: Path, *, duration_s: float = 1.5, sample_rate: int = 8000) -> Path:
    frames = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        values = []
        for index in range(frames):
            t = index / sample_rate
            envelope = 0.05 + (0.8 if abs(t - 0.7) < 0.03 else 0.0)
            sample = envelope * math.sin(2.0 * math.pi * 440.0 * t)
            values.append(int(max(-1.0, min(1.0, sample)) * 32767))
        handle.writeframes(b"".join(struct.pack("<h", value) for value in values))
    return path


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class WorldStateApiTests(unittest.TestCase):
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
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = JobStore(Path(self.temp.name) / "jobs")
        self.app = create_app(store=self.store)
        self.client = TestClient(self.app)

    def analyze(self, analysis_id: str, csv_text: str):
        response = self.client.post(
            "/v1/analyses",
            json={"analysis_id": analysis_id, "input": {"type": "csv", "csv_text": csv_text}},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_audio_upload_alignment_and_errors(self):
        wav_path = _write_test_wav(Path(self.temp.name) / "click.wav")
        upload = self.client.post(
            "/v1/audio",
            files={"file": ("click.wav", io.BytesIO(wav_path.read_bytes()), "audio/wav")},
        )
        self.assertEqual(upload.status_code, 201, upload.text)
        audio = upload.json()
        self.assertEqual(audio["sample_rate"], 8000)
        self.assertEqual(audio["channels"], 1)
        self.assertAlmostEqual(audio["duration_s"], 1.5, delta=0.01)
        audio_id = audio["audio_id"]

        listing = self.client.get("/v1/audio")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()["count"], 1)

        record = self.client.get(f"/v1/audio/{audio_id}")
        self.assertEqual(record.status_code, 200, record.text)
        self.assertEqual(record.json()["audio_id"], audio_id)
        self.assertAlmostEqual(record.json()["duration_s"], 1.5, delta=0.01)

        response = self.client.post(
            "/v1/analyses",
            json={
                "analysis_id": "audio-aligned",
                "input": {"type": "csv", "csv_text": _bounce_csv()},
                "align_channel": {
                    "type": "audio",
                    "audio_id": audio_id,
                    "window_s": 0.02,
                    "max_skew_s": 0.05,
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        alignment = response.json()["result"]["channel_alignment"]
        self.assertEqual(alignment["source"]["type"], "audio_wav")
        self.assertEqual(alignment["source"]["audio_id"], audio_id)
        self.assertEqual(alignment["matched_samples"], 15)
        self.assertIn("motion_correlation", alignment)
        self.assertIn("pearson_r_speed", alignment["motion_correlation"])

        bad_audio = self.client.post(
            "/v1/audio",
            files={"file": ("bad.wav", io.BytesIO(b"not a wav"), "audio/wav")},
        )
        self.assertEqual(bad_audio.status_code, 422)
        self.assertEqual(bad_audio.json()["error"]["code"], "undecodable_audio")
        empty_audio = self.client.post(
            "/v1/audio",
            files={"file": ("empty.wav", io.BytesIO(b""), "audio/wav")},
        )
        self.assertEqual(empty_audio.status_code, 422)
        self.assertEqual(empty_audio.json()["error"]["code"], "empty_audio")
        missing = self.client.post(
            "/v1/analyses",
            json={
                "analysis_id": "missing-audio",
                "input": {"type": "csv", "csv_text": _linear_csv()},
                "align_channel": {"type": "audio", "audio_id": "no-such-audio"},
            },
        )
        self.assertEqual(missing.status_code, 422)

        self.assertEqual(self.client.delete(f"/v1/audio/{audio_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/v1/audio/{audio_id}").status_code, 404)


