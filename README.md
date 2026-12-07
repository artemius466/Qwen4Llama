# Qwen4 llama.cpp configurator

Download and extract the [Windows release ZIP](https://github.com/artemius466/Qwen4Llama/releases/latest), then run `Qwen4Llama.exe` on Windows x64 with a CUDA 13-compatible NVIDIA GPU. Keep the executable and its `_internal` directory together. If you build from source, the launcher is in `dist\Qwen4Llama`. The launcher asks for a quantization and whether to enable vision.

On the first run, it displays download and cache-space requirements, installs the matching official llama.cpp and CUDA libraries, and checks that llama.cpp sees the NVIDIA adapter. It then verifies the model assets, tunes a single 131,072-token context, writes a PDF, and starts the highest-ranked validated profile. Open the localhost URL printed by the launcher. Ctrl+C stops the server or interrupts calibration. The next run can resume completed measurements and partial downloads.

Downloads show a live progress bar with the amount transferred, speed, and ETA. A resumed download starts at the saved byte count. Redirected output gets periodic log lines.

Launch with the same model choices to replay the cached winner. Use `--rank 3` to replay rank 3, or `--retune` to check current upstream releases and calibrate again. When a calibration finds no eligible configuration, its PDF reports the closest attempt and the reason it could not qualify.

## Preflight

```powershell
& .\dist\Qwen4Llama\Qwen4Llama.exe --quant IQ2_S --no-vision --check
```

Preflight verifies the native runtime and displays the model download size. It can download the runtime archives and uses the model repository only for metadata. The default cache is `%LOCALAPPDATA%\Qwen4Llama`. Use `--cache D:\Qwen4Cache` to select another volume. The shared Q8_0 n-gram shard is about 21.76 GB, plus the selected quantization and optional projector.

Calibrating 128K can take several hours, depending on prefill throughput. The report path appears in the console. The matching run directory contains the runtime option inventory, diagnostics, and machine-readable measurements. The cache also contains SQLite trial data and ranked launch profiles.

## Run from source or rebuild

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe launcher.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\build.ps1 -Python .\.venv\Scripts\python.exe
```

Source execution and building require Python 3.11 or later. The packaged launcher includes Python and its dependencies. The NVIDIA driver must already be installed.
