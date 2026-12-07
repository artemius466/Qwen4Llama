import math
import os
import shutil
import sys
import time


def _format_eta(seconds):
    remaining = max(0, math.ceil(seconds))
    hours, remainder = divmod(remaining, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _bytes(value, unit_for=None):
    magnitude = value if unit_for is None else unit_for
    for divisor, unit in ((1024**3, "GiB"), (1024**2, "MiB"), (1024, "KiB")):
        if magnitude >= divisor:
            return f"{value / divisor:.2f}", unit
    return f"{value:.0f}", "B"


class DownloadProgress:
    def __init__(self, total, offset=0):
        self.total = total
        self.completed = offset
        self.stream = sys.stdout
        term = os.environ.get("TERM")
        self.live = self.stream.isatty() and term != "dumb"
        self.color = self.live and "NO_COLOR" not in os.environ
        self.console_mode = None
        self.blocks = " ▏▎▍▌▋▊▉█"
        try:
            (self.blocks + "░").encode(self.stream.encoding or "ascii")
            self.shade = "░"
        except UnicodeEncodeError:
            self.blocks = " #"
            self.shade = "-"
        self.interval = 0.2 if self.live else 10
        self.last_at = time.monotonic()
        self.last_size = offset
        self.rate = None
        self.previous_width = 0

    def __enter__(self):
        if self.color and os.name == "nt":
            self.color = self._enable_windows_color()
        if self.live:
            self._show()
        return self

    def __exit__(self, *_):
        try:
            self._sample(time.monotonic())
            self._show(finished=True)
        finally:
            if self.console_mode:
                set_mode, handle, original = self.console_mode
                set_mode(handle, original)

    def _enable_windows_color(self):
        import ctypes
        import msvcrt
        from ctypes import wintypes

        try:
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(self.stream.fileno()))
        except OSError:
            return bool(os.environ.get("WT_SESSION") or os.environ.get("TERM") in {"xterm", "xterm-256color"})
        kernel = ctypes.WinDLL("kernel32")
        original = wintypes.DWORD()
        if not kernel.GetConsoleMode(handle, ctypes.byref(original)):
            return False
        virtual_terminal = 0x0004
        if original.value & virtual_terminal:
            return True
        if kernel.SetConsoleMode(handle, original.value | virtual_terminal):
            self.console_mode = kernel.SetConsoleMode, handle, original
            return True
        return False

    def advance(self, completed):
        self.completed = completed
        now = time.monotonic()
        if completed < self.total and now - self.last_at >= self.interval:
            self._sample(now)
            self._show()

    def _sample(self, now):
        duration = now - self.last_at
        if duration > 0:
            instant = (self.completed - self.last_size) / duration
            self.rate = instant if self.rate is None else self.rate * 0.65 + instant * 0.35
        self.last_at = now
        self.last_size = self.completed

    def _show(self, finished=False):
        ratio = self.completed / self.total
        percent = f"{100 if ratio == 1 else min(ratio * 100, 99.9):5.1f}%"
        received, unit = _bytes(self.completed, self.total)
        total, _ = _bytes(self.total)
        remaining = self.total - self.completed
        eta = _format_eta(remaining / self.rate) if self.rate else "--:--"
        speed = "--"
        if self.rate is not None:
            per_second, rate_unit = _bytes(self.rate)
            speed = f"{per_second} {rate_unit}/s"
        detail = f"{received}/{total} {unit}  |  {speed}  |  ETA {eta}"
        if not self.live:
            print(f"  {percent}  {detail}", file=self.stream, flush=True)
            return

        columns = shutil.get_terminal_size(fallback=(88, 24)).columns
        reserved = f"{total}/{total} {unit}  |  999.99 MiB/s  |  ETA 99:59:59"
        width = min(36, columns - max(len(detail), len(reserved)) - len(percent) - 7)
        if width >= 5:
            fractions = len(self.blocks) - 1
            filled, edge = divmod(int(ratio * width * fractions), fractions)
            full = self.blocks[-1] * filled + (self.blocks[edge] if edge else "")
            empty = self.shade * (width - len(full))
            bar = f"\x1b[96m{full}\x1b[90m{empty}\x1b[0m" if self.color else full + empty
            line = f"  {percent}  {bar}  {detail}"
            visible_width = len(percent) + width + len(detail) + 6
        else:
            line = f"  {percent}  {detail}"[: max(columns - 1, 0)]
            visible_width = len(line)
        padding = " " * max(0, min(self.previous_width, columns - 1) - visible_width)
        self.stream.write(f"\r{line}{padding}" + ("\n" if finished else ""))
        self.stream.flush()
        self.previous_width = visible_width
