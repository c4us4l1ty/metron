"""Knowledge-store persistence regressions.

Two bugs this pins:

1. Calibrated envelopes cite ``user-scale-reference`` as measurement
   evidence; the evidence validator only resolved observation ids, so every
   calibrated analysis was silently skipped by knowledge persistence.
2. Claim ids are stable strings (e.g. ``claim-mechanics-video-kinematics``)
   shared across analyses; storing them as global primary keys made the
   *second* analysis fail with a UNIQUE constraint and never persist.
"""

import os
import tempfile
import unittest
from unittest import mock


def _track_csv(points: int = 8) -> str:
    rows = ["id,source_id,timestamp_s,x_px,y_px"]
    for index in range(points):
        t = index * 0.1
        y = 60.0 + 100.0 * t + 0.5 * 200.0 * t * t
        rows.append(f"f{index},clip,{t:.1f},{20 + 40 * t:.3f},{y:.3f}")
    return "\n".join(rows) + "\n"


class KnowledgePersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {"METRON_KNOWLEDGE_DB": os.path.join(self.temp.name, "knowledge.sqlite3")},
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        from metron_knowledge import KnowledgeStore

        self.store = KnowledgeStore(os.path.join(self.temp.name, "knowledge.sqlite3"))
        self.addCleanup(self.store.close)

    def test_calibrated_envelope_persists_with_calibration_evidence(self):
        from metron_api.kernel import python_fallback

        envelope = python_fallback(
            _track_csv(),
            analysis_id="cal-knowledge",
            calibration={"reference_px": 100.0, "reference_m": 1.0,
                         "origin_x": 0.0, "origin_y": 0.0},
        )
        record = self.store.save_result(envelope, metadata={"source": "test"})
        self.assertEqual(record["analysis_id"], "cal-knowledge")
        fetched = self.store.get_record("cal-knowledge")
        self.assertTrue(fetched["claims"])

    def test_same_claim_id_from_two_analyses_both_persist(self):
        from metron_api.kernel import python_fallback

        first = python_fallback(_track_csv(), analysis_id="first-analysis")
        second = python_fallback(_track_csv(10), analysis_id="second-analysis")
        self.store.save_result(first, metadata={"source": "test"})
        record = self.store.save_result(second, metadata={"source": "test"})

        self.assertEqual(record["analysis_id"], "second-analysis")
        # Both records keep their claims with the public (unscoped) ids.
        claims_one = self.store.get_record("first-analysis")["claims"]
        claims_two = self.store.get_record("second-analysis")["claims"]
        self.assertTrue(claims_one and claims_two)
        shared = {c["id"] for c in claims_one} & {c["id"] for c in claims_two}
        self.assertTrue(shared, "both analyses produce the same public claim ids")
        # Lookup by the public id resolves to a stored payload.
        payload = self.store.get_claim(sorted(shared)[0])
        self.assertEqual(payload["id"], sorted(shared)[0])

    def test_re_saving_same_analysis_still_works(self):
        from metron_api.kernel import python_fallback

        envelope = python_fallback(_track_csv(), analysis_id="resave")
        self.store.save_result(envelope, metadata={"source": "test"})
        record = self.store.save_result(envelope, metadata={"source": "test-again"})
        self.assertEqual(record["revision"], 1)
        self.assertEqual(len(self.store.get_record("resave")["claims"]), len(record["claims"]))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
