import ctypes
import os
import platform
import re
import statistics
import struct
import threading
import time
from ctypes import wintypes
from contextlib import contextmanager
from dataclasses import dataclass

import psutil
import pynvml as nv

from .common import ConfigError, GIB, MIB


def pci_key(address):
    domain, bus, slot, function = re.split("[:.]", address)
    return tuple(int(part, 16) for part in (domain, bus, slot, function))


@contextmanager
def gpu_session(uuid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    mutex = kernel.CreateMutexW(None, False, f"Local\\Qwen4Llama-{uuid}")
    if not mutex:
        raise ConfigError("Windows could not create the CUDA adapter session lock.")
    acquired = False
    try:
        status = kernel.WaitForSingleObject(mutex, 0)
        if status == 0x102:
            raise ConfigError("Another Qwen4 launcher is using this CUDA adapter.")
        if status not in (0, 0x80):
            raise ConfigError("Windows could not acquire the CUDA adapter session lock.")
        acquired = True
        yield
    finally:
        if acquired:
            kernel.ReleaseMutex(mutex)
        kernel.CloseHandle(mutex)


def cuda_devices():
    cuda = ctypes.WinDLL("nvcuda.dll")
    count = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)):
        raise ConfigError("The NVIDIA CUDA driver could not enumerate visible devices.")
    devices = {}
    for ordinal in range(count.value):
        device = ctypes.c_int()
        address = ctypes.create_string_buffer(32)
        if cuda.cuDeviceGet(ctypes.byref(device), ordinal) or cuda.cuDeviceGetPCIBusId(address, len(address), device):
            raise ConfigError("The CUDA driver did not return PCI identity for its visible device.")
        luid = ctypes.create_string_buffer(8)
        node = ctypes.c_uint()
        get_luid = getattr(cuda, "cuDeviceGetLuid", None)
        adapter = None
        if get_luid and not get_luid(luid, ctypes.byref(node), device):
            low, high = struct.unpack("<II", luid.raw)
            adapter = f"luid_0x{high:08x}_0x{low:08x}"
        devices[pci_key(address.value.decode("ascii"))] = (ordinal, adapter)
    return devices


@dataclass(frozen=True)
class Cpu:
    physical: int
    logical: int
    performance: int | None
    performance_mask: str | None
    affinity: tuple[int, ...]


def topology():
    affinity = tuple(sorted(psutil.Process().cpu_affinity()))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    size = wintypes.DWORD()
    kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
    data = ctypes.create_string_buffer(size.value)
    if not kernel.GetLogicalProcessorInformationEx(0, data, ctypes.byref(size)):
        raise ConfigError("Windows could not enumerate physical processor cores.")
    groups = kernel.GetActiveProcessorGroupCount()
    cores = []
    offset = 0
    affinity_mask = sum(1 << cpu for cpu in affinity) if groups == 1 else 0
    while offset < size.value:
        relation, length = struct.unpack_from("<II", data, offset)
        if relation != 0 or length < 48 or offset + length > size.value:
            raise ConfigError("Unrecognized Windows processor core topology.")
        efficiency = data[offset + 9][0]
        mask, group = struct.unpack_from("<QH", data, offset + 32)
        if groups > 1 or (group == 0 and mask & affinity_mask):
            cores.append((efficiency, mask & affinity_mask))
        offset += length
    logical = len(affinity)
    physical = min(len(cores), logical)
    if not physical:
        raise ConfigError("No accessible CPU cores were found.")
    if groups == 1 and len({efficiency for efficiency, _ in cores}) > 1:
        fastest = max(efficiency for efficiency, _ in cores)
        masks = [mask for efficiency, mask in cores if efficiency == fastest]
        return Cpu(physical, logical, len(masks), hex(sum(masks)), affinity)
    return Cpu(physical, logical, None, None, affinity)


class PerformanceInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
        )
    ] + [(name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]


def commit_available():
    info = PerformanceInfo()
    info.cb = ctypes.sizeof(info)
    if not ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(info), info.cb):
        raise ConfigError("Windows did not report system commit headroom.")
    return (info.CommitLimit - info.CommitTotal) * info.PageSize


class CounterValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]


class CounterItem(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("data", CounterValue)]


class WindowsCounters:
    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh")
        self.query = wintypes.HANDLE()
        self.gpu = wintypes.HANDLE()
        self.pages = wintypes.HANDLE()
        if self.pdh.PdhOpenQueryW(None, ctypes.c_size_t(), ctypes.byref(self.query)):
            return
        for path, target in (
            (r"\GPU Process Memory(*)\Dedicated Usage", self.gpu),
            (r"\Memory\Page Reads/sec", self.pages),
        ):
            self.pdh.PdhAddEnglishCounterW(self.query, path, ctypes.c_size_t(), ctypes.byref(target))

    def collect(self, pid, adapter):
        if not self.query or self.pdh.PdhCollectQueryData(self.query):
            return None, None
        pages = CounterValue()
        page_rate = None
        if self.pages and not self.pdh.PdhGetFormattedCounterValue(self.pages, 0x200, None, ctypes.byref(pages)):
            if pages.status in (0, 1):
                page_rate = pages.value
        if not self.gpu or not pid or not adapter:
            return None, page_rate
        size = wintypes.DWORD()
        count = wintypes.DWORD()
        self.pdh.PdhGetFormattedCounterArrayW(self.gpu, 0x200, ctypes.byref(size), ctypes.byref(count), None)
        if not size.value:
            return None, page_rate
        buffer = ctypes.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(self.gpu, 0x200, ctypes.byref(size), ctypes.byref(count), buffer):
            return None, page_rate
        items = ctypes.cast(buffer, ctypes.POINTER(CounterItem))
        values = [items[i].data.value for i in range(count.value)
                  if items[i].name.lower().startswith(f"pid_{pid}_{adapter}_")
                  and items[i].data.status in (0, 1)]
        return int(sum(values)) if values else None, page_rate

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)


class Machine:
    def __init__(self, preferred_uuid=None):
        if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64") or struct.calcsize("P") != 8:
            raise ConfigError("This launcher requires Windows x64.")
        nv.nvmlInit()
        try:
            visible = cuda_devices()
            options = []
            for index in range(nv.nvmlDeviceGetCount()):
                handle = nv.nvmlDeviceGetHandleByIndex(index)
                address = _text(nv.nvmlDeviceGetPciInfo(handle).busId)
                uuid = _text(nv.nvmlDeviceGetUUID(handle))
                if pci_key(address) in visible and (preferred_uuid is None or preferred_uuid == uuid):
                    options.append((nv.nvmlDeviceGetMemoryInfo(handle).free, handle, address, uuid))
            if not options:
                raise ConfigError("No visible NVIDIA adapter matched the CUDA device and NVML identity.")
            _, self.handle, self.bus, self.uuid = max(options, key=lambda item: item[0])
            self.ordinal, self.adapter = visible[pci_key(self.bus)]
            self.name = _text(nv.nvmlDeviceGetName(self.handle))
            self.driver = _text(nv.nvmlSystemGetDriverVersion())
            self.cuda_driver = nv.nvmlSystemGetCudaDriverVersion_v2()
            self.compute = tuple(nv.nvmlDeviceGetCudaComputeCapability(self.handle))
            self.vram = nv.nvmlDeviceGetMemoryInfo(self.handle).total
            self.ram = psutil.virtual_memory().total
            self.cpu = topology()
            self.vram_reserve = max(512 * MIB, self.vram // 20)
            self.ram_reserve = max(2 * GIB, self.ram // 10)
        except BaseException:
            nv.nvmlShutdown()
            raise

    def close(self):
        nv.nvmlShutdown()

    def hardware(self):
        return {"gpu": self.name, "gpu_uuid": self.uuid, "pci": self.bus, "driver": self.driver,
                "compute": list(self.compute), "cpu": platform.processor(), "windows": platform.version(),
                "vram": self.vram, "ram": self.ram, "physical": self.cpu.physical, "logical": self.cpu.logical,
                "affinity": list(self.cpu.affinity), "performance_mask": self.cpu.performance_mask,
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "device_order": os.environ.get("CUDA_DEVICE_ORDER")}

    def check_cuda(self, version):
        if int(self.driver.split(".")[0]) < 580 or self.cuda_driver < 13000:
            raise ConfigError(f"Driver {self.driver} does not meet the minimum driver requirement for CUDA {version}.")
        if self.compute < (7, 5):
            raise ConfigError(f"{self.name} has compute capability {self.compute[0]}.{self.compute[1]}. CUDA 13 needs 7.5 or later.")

    def current(self):
        info = nv.nvmlDeviceGetMemoryInfo(self.handle)
        return {"used_vram": info.used, "free_vram": info.free, "free_ram": psutil.virtual_memory().available,
                "free_commit": commit_available()}

    def idle(self, seconds=10):
        start = time.monotonic()
        readings = []
        while time.monotonic() - start < seconds or not readings:
            readings.append(self.current())
            time.sleep(0.1)
        return {key: int(statistics.median(row[key] for row in readings)) for key in readings[0]}

    def process_vram(self, pid):
        if not pid:
            return None
        usages = []
        for query in (nv.nvmlDeviceGetComputeRunningProcesses, nv.nvmlDeviceGetGraphicsRunningProcesses):
            try:
                usages.extend(proc.usedGpuMemory for proc in query(self.handle)
                              if proc.pid == pid and isinstance(proc.usedGpuMemory, int)
                              and 0 <= proc.usedGpuMemory <= self.vram)
            except nv.NVMLError:
                continue
        return max(usages) if usages else None

    def wait_for_memory(self, baseline):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.current()["used_vram"] <= baseline + 256 * MIB:
                return
            time.sleep(0.2)


def _text(value):
    return value.decode("ascii", "replace") if isinstance(value, bytes) else value


class Monitor:
    def __init__(self, machine):
        self.machine = machine
        self.baseline = machine.current()
        self.process = None
        self.phase = "load"
        self.samples = []
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def _sample(self):
        counters = WindowsCounters()
        try:
            while not self.stop.is_set():
                row = self.machine.current()
                row.update(phase=self.phase, at=time.monotonic(), rss=0, read_bytes=0, page_faults=0)
                process = self.process
                vram, pages = counters.collect(process.pid if process else None, self.machine.adapter)
                if process:
                    try:
                        mem = process.memory_info()
                        row.update(rss=mem.rss, page_faults=getattr(mem, "num_page_faults", 0),
                                   read_bytes=process.io_counters().read_bytes)
                        vram = self.machine.process_vram(process.pid) if vram is None else vram
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                row.update(process_vram=vram, page_reads_per_s=pages)
                self.samples.append(row)
                self.stop.wait(0.1)
        except (OSError, nv.NVMLError, ConfigError) as exc:
            self.error = str(exc)
        finally:
            counters.close()

    def summary(self):
        rows = list(self.samples) or [dict(self.baseline, phase="load", rss=0, process_vram=None,
                                            read_bytes=0, page_faults=0, page_reads_per_s=None)]
        device_peak = max(row["used_vram"] for row in rows)
        process_peaks = [row["process_vram"] for row in rows if row["process_vram"] is not None]
        return {
            "ram": max(row["rss"] for row in rows), "vram": device_peak,
            "vram_idle": self.baseline["used_vram"], "vram_delta": device_peak - self.baseline["used_vram"],
            "process_vram": max(process_peaks, default=None), "free_ram": min(row["free_ram"] for row in rows),
            "free_commit": min(row["free_commit"] for row in rows), "free_vram": min(row["free_vram"] for row in rows),
            "read_bytes": max(row["read_bytes"] for row in rows), "page_faults": max(row["page_faults"] for row in rows),
            "page_reads_per_s": max((row["page_reads_per_s"] or 0 for row in rows), default=0),
            "paging_samples": sum((row["page_reads_per_s"] or 0) >= 500 for row in rows),
            "samples": len(rows), "error": self.error,
            "phases": {phase: {"ram": max(row["rss"] for row in rows if row["phase"] == phase),
                               "vram": max(row["used_vram"] for row in rows if row["phase"] == phase)}
                       for phase in {row["phase"] for row in rows}},
        }
