import time
from pathlib import Path

import psutil


def physical_cores(affinity):
    topology = Path("/sys/devices/system/cpu")
    try:
        siblings = {(topology / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip() for cpu in affinity}
    except OSError:
        return min(psutil.cpu_count(logical=False) or len(affinity), len(affinity))
    return len(siblings)


def commit_available(available_ram):
    if Path("/proc/sys/vm/overcommit_memory").read_text().strip() != "2":
        return available_ram
    counters = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"CommitLimit", "Committed_AS"}:
            counters[key] = int(value.split()[0]) * 1024
    return max(0, counters["CommitLimit"] - counters["Committed_AS"])


class LinuxCounters:
    def __init__(self):
        self.previous = None

    def collect(self, _pid, _adapter):
        # Model mmap reads also cause major faults. Count swap-ins to detect actual paging.
        with Path("/proc/vmstat").open() as counters:
            for line in counters:
                if line.startswith("pswpin "):
                    count = int(line.split()[1])
                    now = time.monotonic()
                    previous = self.previous
                    self.previous = count, now
                    if previous is not None:
                        previous_count, previous_time = previous
                        return None, max(0, count - previous_count) / (now - previous_time)
                    break
        return None, None

    def close(self):
        pass


def process_faults(pid):
    # The command name in field 2 can contain spaces or parentheses.
    fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    return int(fields[7]) + int(fields[9])
