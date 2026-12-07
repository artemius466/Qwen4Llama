import io
import os
import re
import unittest
from unittest.mock import patch

from qwen_configurator.common import MIB
from qwen_configurator.progress import DownloadProgress


class Console(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


class DownloadProgressTests(unittest.TestCase):
    def test_resumed_bar_uses_only_new_bytes_for_speed(self):
        console = Console()
        with (patch("sys.stdout", console),
              patch.dict(os.environ, {"TERM": "xterm-256color", "WT_SESSION": "test"}, clear=True),
              patch("qwen_configurator.progress.shutil.get_terminal_size", return_value=os.terminal_size((88, 24))),
              patch("qwen_configurator.progress.time.monotonic", side_effect=[0, 2, 4, 4])):
            with DownloadProgress(100 * MIB, offset=50 * MIB) as progress:
                progress.advance(60 * MIB)
                progress.advance(100 * MIB)
        output = console.getvalue()
        self.assertIn("\x1b[96m", output)
        self.assertIn("50.0%", output)
        self.assertIn("60.00/100.00 MiB  |  5.00 MiB/s  |  ETA 00:08", output)
        self.assertEqual(output.count("\n"), 1)
        self.assertTrue(output.endswith("\n"))
        for line in output.split("\r"):
            plain = re.sub(r"\x1b\[[\d;]*m", "", line).rstrip("\n")
            self.assertLess(len(plain), 88)

    def test_redirected_output_prints_partial_progress_on_interrupt(self):
        output = io.StringIO()
        with (patch("sys.stdout", output),
              patch("qwen_configurator.progress.time.monotonic", side_effect=[0, 2, 3])):
            with self.assertRaises(KeyboardInterrupt):
                with DownloadProgress(100 * MIB, offset=10 * MIB) as progress:
                    progress.advance(25 * MIB)
                    raise KeyboardInterrupt
        self.assertIn("25.0%", output.getvalue())
        self.assertIn("25.00/100.00 MiB", output.getvalue())
        self.assertNotIn("\r", output.getvalue())
        self.assertNotIn("\x1b", output.getvalue())

    def test_legacy_console_uses_ascii_and_no_color(self):
        console = Console()
        console.encoding = "ascii"
        with (patch("sys.stdout", console), patch.dict(os.environ, {"NO_COLOR": "1"}, clear=True),
              patch("qwen_configurator.progress.shutil.get_terminal_size", return_value=os.terminal_size((88, 24)))):
            with DownloadProgress(100):
                pass
        self.assertTrue(console.getvalue().isascii())
        self.assertIn("----", console.getvalue())
        self.assertNotIn("\x1b", console.getvalue())
