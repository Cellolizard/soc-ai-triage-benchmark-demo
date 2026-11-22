"""Verify mounted environment reads finish before provider setup."""

import errno
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from soc_demo.provider_environment import ProviderEnvironmentError, load_provider_environment


class ProviderEnvironmentTest(unittest.TestCase):
    def test_unavailable_or_incomplete_pipe_times_out_without_loading_partial_values(self):
        for partial_write in (False, True):
            with self.subTest(partial_write=partial_write), TemporaryDirectory() as directory:
                path = Path(directory) / ".env"
                os.mkfifo(path)
                descriptor = os.open(path, os.O_RDWR | os.O_NONBLOCK) if partial_write else None
                try:
                    if descriptor is not None:
                        os.write(descriptor, b"GEMINI_API_KEY=partial-secret\n")
                    with patch.dict(os.environ, {}, clear=True):
                        started = time.monotonic()
                        with self.assertRaises(ProviderEnvironmentError) as raised:
                            load_provider_environment(path, timeout_seconds=0.1)
                        self.assertLess(time.monotonic() - started, 1)
                        self.assertNotIn("GEMINI_API_KEY", os.environ)
                    self.assertIn("1Password", str(raised.exception))
                    self.assertNotIn("partial-secret", str(raised.exception))
                finally:
                    if descriptor is not None:
                        os.close(descriptor)

    def test_empty_pipe_reports_no_data_instead_of_waiting_for_another_delivery(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            os.mkfifo(path)
            writer = subprocess.Popen([
                sys.executable, "-c", "import sys; open(sys.argv[1], 'wb').close()", str(path),
            ])
            try:
                with patch.dict(os.environ, {}, clear=True):
                    with self.assertRaises(ProviderEnvironmentError) as raised:
                        load_provider_environment(path, timeout_seconds=0.5)
                    self.assertNotIn("GEMINI_API_KEY", os.environ)
                self.assertIn("returned no data", str(raised.exception))
            finally:
                if writer.poll() is None:
                    writer.kill()
                writer.wait(timeout=1)

    def test_complete_pipe_loads_once_and_preserves_process_values(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            os.mkfifo(path)
            writer_errors = []

            def write_environment():
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    try:
                        descriptor = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                        break
                    except OSError as error:
                        if error.errno != errno.ENXIO:
                            writer_errors.append(error)
                            return
                        time.sleep(0.01)
                else:
                    writer_errors.append(TimeoutError("Environment reader did not open"))
                    return
                try:
                    os.write(descriptor, b"GEMINI_API_KEY=mounted-secret\n")
                    time.sleep(0.05)
                    os.write(descriptor, b"GEMINI_MODEL=mounted-model\n")
                finally:
                    os.close(descriptor)

            writer = threading.Thread(target=write_environment)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "process-secret"}, clear=True):
                writer.start()
                try:
                    load_provider_environment(path, timeout_seconds=2)
                    self.assertEqual(os.environ["GEMINI_API_KEY"], "process-secret")
                    self.assertEqual(os.environ["GEMINI_MODEL"], "mounted-model")
                finally:
                    writer.join(timeout=2)
            self.assertFalse(writer.is_alive())
            self.assertEqual(writer_errors, [])
