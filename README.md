# Qwen4 llama.cpp configurator

The launcher supports Windows x64 and Ubuntu Server x64 (24.04 or newer) with a CUDA 13-compatible NVIDIA GPU. It asks for a quantization and whether to enable vision.

On the first run, it displays download and cache-space requirements, installs the matching official llama.cpp and CUDA libraries, and checks that llama.cpp sees the NVIDIA adapter. It then verifies the model assets, tunes a single 131,072-token context, writes a PDF, and starts the highest-ranked validated profile. Open the localhost URL printed by the launcher. Ctrl+C stops the server or interrupts calibration. The next run can resume completed measurements and partial downloads.

Downloads show a live progress bar with the amount transferred, speed, and ETA. A resumed download starts at the saved byte count. Redirected output gets periodic log lines.

Launch with the same model choices to replay the cached winner. Use `--rank 3` to replay rank 3, or `--retune` to check current upstream releases and calibrate again. When a calibration finds no eligible configuration, its PDF reports the closest attempt and the reason it could not qualify.

## Ubuntu Server x64

Run the launcher from a regular user account. On a fresh server, use Ubuntu’s supported driver packages for your GPU. Select a CUDA 13-compatible driver from the R580 series or newer, then verify it with `nvidia-smi`. The launcher downloads llama.cpp and the matching CUDA user-space libraries into its cache. See the [Ubuntu Server NVIDIA driver guide](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/) and [NVIDIA’s CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).

Download `Qwen4Llama-linux-x64.tar.gz` from the [latest release](https://github.com/artemius466/Qwen4Llama/releases/latest), then extract it and run preflight.

```bash
sudo apt update
sudo apt install libgomp1 libssl3t64
nvidia-smi
tar -xzf Qwen4Llama-linux-x64.tar.gz
./Qwen4Llama/Qwen4Llama --quant IQ2_S --no-vision --check
```

Keep the launcher and its `_internal` directory together. To run from the project source instead, install `python3-venv` and run the following from the project directory.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python launcher.py --quant IQ2_S --no-vision --check
```

Preflight checks that the driver and GPU work together, runs the downloaded `llama-server` with `--version`, `--help`, and `--list-devices`, and reports the required model space. Remove `--check` to download the model, tune it, and start the server. The default cache is `~/.cache/Qwen4Llama`, or `$XDG_CACHE_HOME/Qwen4Llama` when `XDG_CACHE_HOME` is absolute. Use `--cache /path/to/cache` to select another volume.

For remote access, forward the port that the launcher prints. For example, if the server prints port `49152`, run `ssh -N -L 8080:127.0.0.1:49152 user@server` on your workstation and open `http://127.0.0.1:8080/` there.

To package the launcher on Ubuntu, install `binutils` with APT and `requirements-build.txt` in the virtual environment. Run `.venv/bin/python -m PyInstaller --noconfirm --clean --onedir --console --name Qwen4Llama launcher.py`. Run `dist/Qwen4Llama/Qwen4Llama` and keep its `_internal` directory alongside it.

## Windows x64

Download and extract the [Windows release ZIP](https://github.com/artemius466/Qwen4Llama/releases/latest), then run `Qwen4Llama.exe`. Keep the executable and its `_internal` directory together. If you build from source, the launcher is in `dist\Qwen4Llama`.

```powershell
& .\dist\Qwen4Llama\Qwen4Llama.exe --quant IQ2_S --no-vision --check
```

The default cache is `%LOCALAPPDATA%\Qwen4Llama`. Use `--cache D:\Qwen4Cache` to select another volume.

### Run from source or rebuild on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe launcher.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\build.ps1 -Python .\.venv\Scripts\python.exe
```

Source execution and building require Python 3.11 or later. The packaged launcher includes Python and its dependencies. The NVIDIA driver must already be installed.

## Calibration and disk space

Preflight can download the runtime archives and reads model repository metadata. The shared Q8_0 n-gram shard is about 21.76 GB, plus the selected quantization and optional projector.

Calibrating 128K can take several hours, depending on prefill throughput. The report path appears in the console. The matching run directory contains the runtime option inventory, diagnostics, and machine-readable measurements. The cache also contains SQLite trial data and ranked launch profiles.
