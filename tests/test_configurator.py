import hashlib
import io
import json
import math
import os
import tarfile
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qwen_configurator import assets, cli, machine, machine_linux, policy, workload
from qwen_configurator.common import ConfigError, atomic_json
from qwen_configurator.report import create_report
from qwen_configurator.server import TrialError, audit_placement, runtime_probe, timing_metrics
from qwen_configurator.store import Store
from qwen_configurator.tune import Tuner, quality_summary, rank


class Response(io.BytesIO):
    def __init__(self, value, status=200, headers=None):
        super().__init__(value)
        self.status = status
        self.headers = headers or {}


def published(name, data=b"123", identity=1):
    return {"name": name, "size": len(data), "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "id": identity, "browser_download_url": "https://example.test/" + name}


class AssetTests(unittest.TestCase):
    def test_all_selections_pin_a_revision_and_share_table(self):
        revision = "f" * 40
        card = b"Committed card"
        card_blob = hashlib.sha1(f"blob {len(card)}\0".encode() + card).hexdigest()
        names = [*(assets.MODEL.format(quant=q) for q in assets.QUANTS), assets.TABLE, assets.PROJECTOR]
        siblings = [{"rfilename": name, "size": i + 2, "lfs": {"sha256": f"{i:064x}"}}
                    for i, name in enumerate(names)]
        siblings.append({"rfilename": "README.md", "size": len(card), "blobId": card_blob})
        digests = set()

        def metadata(url):
            if url.endswith("/main"):
                return {"sha": revision}
            self.assertTrue(url.endswith(f"/{revision}?blobs=true"))
            return {"sha": revision, "siblings": siblings}

        for quant in assets.QUANTS:
            for vision in (False, True):
                result, text = assets.resolve_manifest(quant, vision, metadata, lambda _: Response(card))
                self.assertEqual(len(result.files()), 3 if vision else 2)
                self.assertIn(quant, result.weights.name)
                self.assertTrue(all(f"/{revision}/" in file.url for file in result.files()))
                self.assertEqual(text, card.decode())
                digests.add(result.table.digest)
        self.assertEqual(len(digests), 1)

    def test_linked_tag_and_matched_cuda_minor(self):
        stable = {"tag_name": "v1", "published_at": "2026-03-19",
                  "assets": [published("nightly-tag.txt", b"b309\n")]}
        nightly = {"tag_name": "b309", "published_at": "2026-03-18",
                   "assets": [published("llama-b309-bin-win-cuda-13.2-x64.zip"),
                              published("llama-b309-bin-win-cuda-13.1-x64.zip"),
                              published("cudart-llama-bin-win-cuda-13.2-x64.zip"),
                              published("cudart-llama-bin-win-cuda-13.1-arm64.zip"),
                              published("llama-b309-bin-win-cuda-13.3-x64.zip")]}
        release = assets.resolve_release(lambda url: nightly if "/tags/" in url else [stable],
                                         lambda _: Response(b"b309\n"))
        self.assertEqual((release.tag, release.cuda), ("b309", "13.2"))

    def test_resume_rechecks_digest_and_validated_files_are_reusable(self):
        data = b"abcdefghij"
        item = assets.github_asset(published("test.gguf", data))
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / item.name
            partial = target.with_suffix(".gguf.part")
            partial.write_bytes(data[:3])
            atomic_json(partial.with_suffix(".identity.json"), [item.identity, item.size, item.digest])

            def transfer(url, headers):
                self.assertEqual(url, item.url)
                self.assertEqual(headers["Range"], "bytes=3-")
                return Response(data[3:], 206, {"Content-Range": "bytes 3-9/10"})

            self.assertEqual(assets.remaining(item, target), 7)
            self.assertEqual(assets.download(item, target, transfer).read_bytes(), data)
            self.assertEqual(assets.remaining(item, target), 0)
            target.write_bytes(b"X" * len(data))
            with self.assertRaisesRegex(ConfigError, "SHA-256 mismatch"):
                assets.download(item, target, lambda *_: Response(b"Z" * len(data)))
            self.assertFalse(assets.verified(item, target))
            self.assertFalse(partial.exists())

    def test_verification_rehashes_when_marker_shares_asset_timestamp(self):
        item = assets.github_asset(published("test.gguf", b"good"))
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / item.name
            target.write_bytes(b"bad!")
            identity = assets._file_identity(target)
            marker = target.with_suffix(".gguf.verified.json")
            atomic_json(marker, {"sha256": item.digest, "stat": identity})
            os.utime(marker, ns=(identity[1], identity[1]))
            self.assertFalse(assets.verified(item, target))

    def test_short_transfer_and_wrong_identity(self):
        data = b"01234567"
        item = assets.github_asset(published("archive.zip", data))
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / item.name
            with self.assertRaisesRegex(ConfigError, "Incomplete transfer"):
                assets.download(item, target, lambda *_: Response(data[:6]))
            self.assertEqual(assets.remaining(item, target), 2)
            replaced = replace(item, identity="another-release")
            self.assertEqual(assets.remaining(replaced, target), item.size)
            assets.download(replaced, target, lambda _, headers: Response(data) if "Range" not in headers else None)
            self.assertFalse(target.with_suffix(".zip.part").exists())

    def test_missing_dll_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "llama-server.exe").write_bytes(b"exe")
            (path / "ggml-cuda.dll").write_bytes(b"cuda")
            with self.assertRaisesRegex(ConfigError, "cudart64_13.dll"):
                assets.runtime_inventory(path)
            zip_path = path / "assets.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("../escaped.dll", b"data")
            with self.assertRaisesRegex(ConfigError, "Invalid runtime ZIP member"):
                assets._extract(zip_path, path)

    def test_extract_budget_reads_zip_index_ranges(self):
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("a.dll", b"x" * 1234)
            archive.writestr("b.dll", b"y" * 999)
        package = blob.getvalue()
        item = assets.github_asset(published("test.zip", package))

        def ranged(_, headers):
            low, high = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            return Response(package[low:high+1], 206, {"Content-Range": f"bytes {low}-{high}/{len(package)}"})

        with patch.object(assets, "request", ranged), zipfile.ZipFile(assets.RemoteZip(item)) as archive:
            self.assertEqual(sum(f.file_size for f in archive.infolist()), 2233)

    def test_same_volume_companion_is_reused(self):
        data = b"mock table"
        item = assets.github_asset(published("ngram.gguf", data))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            table = root / "ngram.gguf"
            table.write_bytes(data)
            for quant in assets.QUANTS:
                weights = root / assets.MODEL.format(quant=quant)
                companion = assets.place_companion(weights, table, item, root)
                self.assertEqual(companion.read_bytes(), data)
                self.assertTrue(assets.verified(item, companion))
                self.assertEqual(assets.place_companion(weights, table, item, root), companion)


class UbuntuTests(unittest.TestCase):
    def test_selects_matched_ubuntu_x64_cuda_archives(self):
        names = ["llama-b13029-bin-ubuntu-cuda-13.5-x64.tar.gz",
                 "cudart-llama-b13029-bin-ubuntu-cuda-13.5-x64.tar.gz",
                 "llama-b13029-bin-ubuntu-cuda-13.6-x64.tar.gz",
                 "cudart-llama-b13028-bin-ubuntu-cuda-13.6-x64.tar.gz",
                 "llama-b13029-bin-ubuntu-cuda-13.6-arm64.tar.gz",
                 "cudart-llama-b13029-bin-ubuntu-cuda-13.6-arm64.tar.gz",
                 "llama-b13029-bin-win-cuda-13.6-x64.zip",
                 "cudart-llama-bin-win-cuda-13.6-x64.zip"]
        payload = {"tag_name": "b13029", "published_at": "2026-12-06", "assets": [published(name) for name in names]}
        release = assets.resolve_release(lambda _: [payload], linux=True)
        self.assertEqual((release.cuda, release.runtime.name, release.libraries.name, release.executable),
                         ("13.5", names[0], names[1], "llama-server"))
        self.assertEqual(assets.binary_pair(payload).runtime.name, names[-2])
        self.assertIsNone(assets.binary_pair(dict(payload, assets=payload["assets"][2:]), linux=True))

    @unittest.skipIf(os.name == "nt", "Linux archive executable permissions and symlinks")
    def test_installs_linux_runtime_with_executable_and_library_links(self):
        def pack(name, files):
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w:gz") as archive:
                for filename, mode in files.items():
                    member = tarfile.TarInfo(f"{name}/{filename}")
                    if isinstance(mode, str):
                        member.type = tarfile.SYMTYPE
                        member.linkname = mode
                        archive.addfile(member)
                    else:
                        member.size = 3
                        member.mode = mode
                        archive.addfile(member, io.BytesIO(b"ELF"))
            return data.getvalue()

        native = pack("llama-b13029", {"llama-server": 0o755, "libggml-cuda.so": 0o644,
                                       "libllama.so.0": "libllama.so.0.1", "libllama.so.0.1": 0o644})
        cuda = pack("cudart-llama-b13029-bin-ubuntu-cuda-13.5-x64",
                    dict.fromkeys(("libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"), 0o644))
        release = assets.Release("b13029", "2026-12-06", "13.5",
                                 assets.github_asset(published("llama.tar.gz", native)),
                                 assets.github_asset(published("cudart.tar.gz", cuda)))
        with tempfile.TemporaryDirectory() as work:
            cache = Path(work)
            directory, archives = assets.runtime_paths(cache, release)
            for path, data in zip(archives, (native, cuda)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            self.assertEqual(assets.runtime_budget(cache, release), (0, 18))
            executable = assets.install_runtime(cache, release)
            self.assertEqual(executable, directory / "llama-server")
            self.assertTrue(os.access(executable, os.X_OK))
            self.assertTrue((directory / "libllama.so.0").is_symlink())
            self.assertTrue(assets.verify_runtime(directory, release.executable))
            self.assertEqual(assets.runtime_budget(cache, release), (0, 0))
            executable.chmod(0o644)
            self.assertFalse(assets.verify_runtime(directory, release.executable))

            unsafe = cache / "unsafe.tar.gz"
            for name, mode in (("../../escaped", 0o755), ("link", "../../escaped"), ("link", "/")):
                with self.subTest(name=name, mode=mode):
                    unsafe.write_bytes(pack("llama-b13029", {name: mode}))
                    with self.assertRaisesRegex(ConfigError, "Invalid runtime TAR"):
                        assets._extract(unsafe, directory)

    def test_driver_preflight_fails_before_network_lookup(self):
        adapter = Mock(driver="570.86", cuda_driver=12080)
        adapter.check_cuda.side_effect = lambda: machine.Machine.check_cuda(adapter)
        with tempfile.TemporaryDirectory() as work, patch.object(cli, "Machine", return_value=adapter), \
                patch.object(cli, "resolve_release") as find_release, patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(cli.main(["--check", "--quant", "IQ2_S", "--no-vision", "--cache", work]), 1)
            self.assertIn("R580 series or newer", stderr.getvalue())
        find_release.assert_not_called()
        adapter.close.assert_called_once()

    def test_linux_reports_missing_cuda_driver_library(self):
        with patch("sys.platform", "linux"), patch.object(machine.ctypes, "CDLL", side_effect=OSError("missing")):
            with self.assertRaisesRegex(ConfigError, r"libcuda\.so\.1.*nvidia-smi"):
                machine.cuda_devices()

    def test_linux_arm_is_rejected_before_driver_checks(self):
        with patch("sys.platform", "linux"), patch.object(machine.platform, "machine", return_value="aarch64"), \
                patch.object(machine.nv, "nvmlInit") as initialize_driver:
            with self.assertRaisesRegex(ConfigError, "Ubuntu Server x64"):
                machine.Machine()
        initialize_driver.assert_not_called()

    @unittest.skipIf(os.name == "nt", "POSIX native process fixture")
    def test_frozen_linux_probes_preserve_runtime_library_and_gpu_paths(self):
        with tempfile.TemporaryDirectory() as work, patch("sys.platform", "linux"), \
                patch("sys._MEIPASS", "/bundled", create=True), patch.dict(os.environ, {
                    "LD_LIBRARY_PATH": "/bundled:/drivers", "LD_LIBRARY_PATH_ORIG": "/drivers", "CUDA_VISIBLE_DEVICES": "3",
                }):
            executable = Path(work).resolve() / "llama-server"
            executable.write_text('''#!/bin/sh
[ "$LD_LIBRARY_PATH" = "$PWD:/drivers" ] && [ "$CUDA_VISIBLE_DEVICES" = 3 ] || exit 1
case "$1" in
  --version) echo 'llama.cpp x64 fixture' ;;
  --help) echo '--device DEV' ;;
  --list-devices) echo '  CUDA0: NVIDIA test adapter' ;;
esac
''')
            executable.chmod(0o755)
            device, version, inventory, _ = runtime_probe(executable, SimpleNamespace(name="NVIDIA test adapter", ordinal=0))
            self.assertEqual((device, version), ("CUDA0", "llama.cpp x64 fixture"))
            self.assertEqual(inventory.flag("device"), "--device")

    def test_linux_memory_budget_respects_strict_overcommit(self):
        with patch.object(Path, "read_text", return_value="0\n"):
            self.assertEqual(machine_linux.commit_available(51200), 51200)
        with patch.object(Path, "read_text", side_effect=["2\n", "CommitLimit: 100 kB\nCommitted_AS: 99 kB\n"]):
            self.assertEqual(machine_linux.commit_available(51200), 1024)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.cpu = SimpleNamespace(physical=8, logical=16, performance_mask=None, affinity=tuple(range(16)))
        self.base = policy.Settings(0, 8, 8)

    def test_help_aliases_and_unknown_default(self):
        a = policy.Inventory("-b, --batch-size N   prompt batch\n--mystery X       new runtime option")
        b = policy.Inventory("-b N     prompt batch\n--unrelated")
        self.assertEqual(a.flag("batch"), "--batch-size")
        self.assertEqual(b.flag("batch"), "-b")
        self.assertEqual(a.describe()[1]["disposition"][0]["owner"], "runtime")

    def test_invalid_profiles_cannot_reach_the_child(self):
        for invalid in (replace(self.base, ubatch=1024), replace(self.base, experts=41),
                        replace(self.base, cpu_share=.5), replace(self.base, image_batch=256),
                        replace(self.base, key="q8_0", value="q8_0", flash="off")):
            with self.assertRaises(ConfigError):
                invalid.validate(40, self.cpu, False)

    def test_command_pins_and_excludes_timing(self):
        help_text = "\n".join(f"{rule.aliases[0]} N    choices 'all'" for rule in policy.RULES.values())
        command = policy.Command(Path("llama-server.exe"), policy.Inventory(help_text), Path("model.gguf"),
                                 Path("table.gguf"), None, "CUDA0", 40, 42, self.cpu,
                                 {"temperature": 1.0, "top_p": .95, "top_k": 20, "effort": "high"})
        argv = command.args(self.base, 8080)
        self.assertIn("131072", argv)
        self.assertIn("table.gguf", argv)
        self.assertIn("all", argv)
        self.assertEqual(argv[argv.index("--verbosity") + 1], "4")
        audit_argv = command.args(self.base, 8080, audit=True)
        self.assertEqual(audit_argv[audit_argv.index("--verbosity") + 1], "5")
        for forbidden in ("--seed", "--ignore-eos", "--no-cache-prompt", "--n-cpu-ffn", "--no-kv-offload", "--verbose"):
            self.assertNotIn(forbidden, argv)


class MeasurementTests(unittest.TestCase):
    def test_placement_audit_accepts_host_memory_and_rejects_gpu_buffers(self):
        tensor = "blk.0.ffn_down_exps.weight"
        model = SimpleNamespace(blocks=1, expert_tensors=(tensor,))
        runtime = SimpleNamespace(command=SimpleNamespace(device="CUDA0"), profile=SimpleNamespace(experts=1))
        layers = ["layer 0 assigned to device CUDA0\n", "layer 1 assigned to device CUDA0\n"]
        for buffer in ("CPU", "CPU_Mapped", "CUDA_Host", "CUDA0"):
            with self.subTest(buffer=buffer):
                runtime.startup = [*layers, f"tensor {tensor} (110 MiB iq3_s) buffer type overridden to {buffer}\n"]
                if buffer == "CUDA0":
                    with self.assertRaisesRegex(TrialError, "unexpected CPU tensor overrides"):
                        audit_placement(runtime, model)
                else:
                    self.assertEqual(audit_placement(runtime, model)["experts"], 1)

    def test_trial_dedup_and_recovery(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "trials.sqlite3"
            recipe = {"profile": {"flash": "auto"}, "seed": 9}
            other = {"profile": {"flash": "on"}, "seed": 9}
            effective = {"flash": "on"}
            with Store(path, {"test": 1}) as store:
                key, existing = store.effective(recipe, effective)
                self.assertIsNone(existing)
                store.record(recipe, "ok", {"prefill": 17}, key, effective)
                self.assertEqual(store.effective(other, effective), (key, {"prefill": 17}))
                store.record(other, "running", {})
            with Store(path, {"test": 1}) as store:
                self.assertEqual(store.lookup(other)["outcome"], "interrupted")

    def test_fit_probes_boundary_and_stops_on_host_memory(self):
        tuner = Tuner(None, None, SimpleNamespace(blocks=40), None, None, {})
        examined = []

        def probe(profile, *_args, **_kwargs):
            examined.append(profile.experts)
            return {"outcome": "ok"} if profile.experts >= 27 else {"outcome": "oom"}

        tuner.measure = probe
        self.assertEqual(tuner.fit(policy.Settings(8, 4, 4)).profile.experts, 27)
        self.assertIn(26, examined)
        tuner.measure = lambda *_a, **_kw: {"outcome": "host-memory"}
        self.assertIsNone(tuner.fit(policy.Settings(12, 4, 4)))

    def test_timing_rejects_reuse_and_count_mismatch(self):
        sampler = {"temperature": 1, "top_p": .95, "top_k": 20}
        result = {"tokens_evaluated": 130816, "tokens_predicted": 256, "wall_seconds": 2, "stop_type": "limit",
                  "tokens_cached": 131071, "truncated": True, "generation_settings": sampler,
                  "timings": {"cache_n": 0, "prompt_n": 130816, "predicted_n": 256, "prompt_ms": 1000, "predicted_ms": 400}}
        measured = timing_metrics(result, 130816, 256, 131072, sampler)
        self.assertEqual(measured["prefill"], 130816)
        self.assertTrue(measured["boundary_stop"])
        result["timings"]["cache_n"] = 1
        with self.assertRaises(TrialError) as err:
            timing_metrics(result, 130816, 256, 131072, sampler)
        self.assertEqual(err.exception.outcome, "cache-reuse")
        result["timings"].update(cache_n=0, prompt_n=130815)
        with self.assertRaises(TrialError) as err:
            timing_metrics(result, 130816, 256, 131072, sampler)
        self.assertEqual(err.exception.outcome, "token-count")

    def test_rank_separate_leaders_tie_breaks_and_fewer_than_ten(self):
        def row(n, pre, dec, vram, eligible=True):
            return {"effective": {"N": n}, "summary": {"prefill": pre, "decode": dec, "vram": vram, "ram": 2,
                                                        "repeats": 3}, "eligible": eligible}
        ordered = rank([row(0, 100, 8, 7), row(1, 80, 10, 5), row(2, 900, 900, 1, False), row(3, 80, 10, 5, False)])
        self.assertEqual([x["effective"]["N"] for x in ordered], [1, 0])
        self.assertAlmostEqual(ordered[0]["score"], 100 * math.sqrt(.8))
        self.assertTrue(ordered[0]["decode_leader"])
        self.assertTrue(ordered[1]["prefill_leader"])

    def test_quality_uses_matched_seeds(self):
        names = ("boundary", "cross-file", "lookup-early", "lookup-alternate")
        reference = [{"quality": {name: {"pass": True} for name in names}} for _ in range(3)]
        results = [{"quality": {name: {"pass": name != "boundary" or i == 2} for name in names}} for i in range(3)]
        summary = quality_summary(results, reference)
        self.assertEqual(summary["regressions"], ["boundary"])
        self.assertFalse(summary["eligible"])

    def test_quality_oracles(self):
        self.assertTrue(workload.check_boundary("def lookup(items, index):\n    return items[index] if 0 <= index < len(items) else None"))
        self.assertFalse(workload.check_boundary("def lookup(items, index):\n    return items[index] if 0 <= index < len(items) else 0"))
        files = {
            "rates.py": "def quote(cents, fee, discount):\n    return cents + fee - discount\n"
                        "def quote_legacy(cents, fee):\n    return cents * 2 + fee",
            "retail.py": "from rates import quote\ndef total(cents):\n    return quote(cents, 9, discount=5)",
            "wholesale.py": "from rates import quote\ndef total(cents):\n    return quote(cents, 3, 11)",
        }
        self.assertTrue(workload.check_cross_file(json.dumps(files)))
        files["wholesale.py"] = files["wholesale.py"].replace("11", "1")
        self.assertFalse(workload.check_cross_file(json.dumps(files)))
        self.assertFalse(workload.checked(workload.check_boundary, "import os\ndef lookup(items, index):\n    return None"))

    def test_diagnostic_pdf(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "report.pdf"
            create_report(output, {"quant": "IQ2_S", "vision": False, "runtime": "b13043", "revision": "f" * 40,
                                  "policy": 1, "fixture": 1, "experiment": "e" * 64, "ranked": [], "final": [],
                                  "attempts": [], "effects": [], "notes": [], "closest": None, "reference": None,
                                  "hardware": {"gpu": "RTX", "driver": "621.40", "vram": 6 * 1024**3,
                                               "ram": 16 * 1024**3, "cpu": "AMD", "physical": 6, "logical": 12},
                                  "idle": {"used_vram": 0, "free_ram": 0, "free_commit": 0},
                                  "reserve": {"vram": 0, "ram": 0}})
            self.assertTrue(output.read_bytes().startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
