"""CPU-safe API contract checks; no development checkpoint is loaded."""

import unittest
from importlib.util import find_spec

if find_spec("fastapi") and find_spec("torch"):
    from fastapi.testclient import TestClient

    from mosaic_rec.serving import create_app
else:
    TestClient = None
    create_app = None


@unittest.skipIf(create_app is None, "Optional serving stack is not installed")
class ServingContractTests(unittest.TestCase):
    def test_unconfigured_service_is_explicit(self) -> None:
        with TestClient(create_app()) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "unconfigured")
            response = client.post("/recommend", json={"user_id": 1, "k": 20})
            self.assertEqual(response.status_code, 503)
            response = client.post("/diagnostics", json={"user_id": 1, "k": 20})
            self.assertEqual(response.status_code, 503)

    def test_recent_state_preserves_support_and_all_time_seen(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch

        import pyarrow as pa
        import pyarrow.parquet as pq
        import torch

        from mosaic_rec.serving import ServingBackend, _load_histories

        events = [(i, 2, i + 1) for i in range(21)] + [(0, 1, 7)]
        with TemporaryDirectory() as work:
            path = Path(work) / "events.parquet"
            reversed_events = list(reversed(events))
            pq.write_table(
                pa.table(
                    {
                        "timestamp": [ts for ts, _, _ in reversed_events],
                        "user_id": [u for _, u, _ in reversed_events],
                        "item_id": [item for _, _, item in reversed_events],
                    }
                ),
                path,
            )
            history, seen, counts = _load_histories(path)
        self.assertEqual(list(history[2]), [(i, int(i == 7)) for i in range(2, 22)])
        self.assertIn(1, seen[2])
        self.assertEqual(counts[7], 2)

        backend = object.__new__(ServingBackend)
        backend.histories, backend.device, backend.model = history, "cpu", Mock()
        backend.model.user_state.return_value = torch.ones(1, 1)
        with patch("mosaic_rec.serving.torch.autocast"):
            backend._state(1)
        seq, support, length = backend.model.user_state.call_args.args
        self.assertEqual(seq.tolist(), [[7] + [0] * 19])
        self.assertEqual(support.tolist(), [[0] * 20])
        self.assertEqual(length.tolist(), [1])
        with self.assertRaises(KeyError):
            backend._state(-1)

    def test_invalid_request_rejected(self) -> None:
        with TestClient(create_app()) as client:
            self.assertEqual(
                client.post("/recommend", json={"user_id": -1}).status_code, 422
            )
            self.assertEqual(
                client.post("/recommend", json={"user_id": 1, "k": 101}).status_code,
                422,
            )


if __name__ == "__main__":
    unittest.main()
