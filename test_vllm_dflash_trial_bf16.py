"""Offline regression tests for the DFlash2 download and its result event."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import vllm_dflash_trial_bf16 as trial


class DownloadTest(unittest.TestCase):
    def test_verified_files_are_published_and_logged(self):
        fixtures = {"config.json": b'{"architecture":"fixture"}',
                    "model.safetensors": b"weights" * 700_000}
        inventory = {name: (len(data), hashlib.sha256(data).hexdigest())
                     for name, data in fixtures.items()}
        journal = io.StringIO()
        with tempfile.TemporaryDirectory() as work, patch.object(trial, "DRAFT_FILES", inventory):
            folder = Path(work)
            for name, data in fixtures.items():
                reply = io.BytesIO(data)
                reply.status = 200
                with patch.object(trial.urllib.request, "urlopen", return_value=reply) as fetch:
                    with contextlib.redirect_stdout(journal):
                        trial.download_public_file(folder, name)
                request = fetch.call_args.args[0]
                self.assertEqual(request.full_url,
                                 f"https://huggingface.co/{trial.DRAFT_REPO}/resolve/{trial.DRAFT_REV}/{name}?download=true")
                self.assertFalse(request.has_header("Authorization"))
                self.assertEqual((folder / name).read_bytes(), data)
                self.assertFalse((folder / (name + ".part")).exists())
        expected = [{"schema": "qwen4-vllm/1", "event": "dflash_draft_verified_file",
                     "repo": trial.DRAFT_REPO, "revision": trial.DRAFT_REV, "name": name,
                     "bytes": size, "sha256": digest} for name, (size, digest) in inventory.items()]
        self.assertEqual([json.loads(line) for line in journal.getvalue().splitlines()], expected)

    def test_invalid_responses_cannot_publish_or_log_success(self):
        expected = b"good"
        inventory = {"config.json": (len(expected), hashlib.sha256(expected).hexdigest())}
        for status, data, error in ((206, expected, RuntimeError), (200, b"bad!", ValueError),
                                    (200, b"go", ValueError), (200, b"good!", ValueError)):
            with self.subTest(status=status, data=data), tempfile.TemporaryDirectory() as work:
                folder = Path(work)
                journal = io.StringIO()
                reply = io.BytesIO(data)
                reply.status = status
                with patch.object(trial, "DRAFT_FILES", inventory), \
                     patch.object(trial.urllib.request, "urlopen", return_value=reply), \
                     contextlib.redirect_stdout(journal), self.assertRaises(error):
                    trial.download_public_file(folder, "config.json")
                self.assertFalse((folder / "config.json").exists())
                self.assertEqual(journal.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
