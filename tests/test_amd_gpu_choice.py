import os
import subprocess
import sys

import pytest

import kukkiri
from kukkiri import device

GB = 2**30
IGPU = {"name": "AMD Radeon(TM) Graphics", "memory": 30 * GB, "integrated": None}
CARD = {"name": "AMD Radeon RX 7800 XT", "memory": 16 * GB, "integrated": None}
BIG = {"name": "AMD Radeon RX 7900 XTX", "memory": 24 * GB, "integrated": None}


@pytest.fixture
def amd(monkeypatch):
    calls = []
    for name in (*device.GPU_CHOICE_VARS, "KUKKIRI_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(kukkiri, "_rocm_torch", lambda: True)

    def listed(gpus):
        monkeypatch.setattr(device, "_amd_gpus", lambda: calls.append(1) or gpus)
        return calls

    return listed


def test_the_card_is_used_when_the_integrated_gpu_is_first(amd):
    amd([IGPU, CARD])
    line = device.use_discrete_amd_gpu()
    assert os.environ["HIP_VISIBLE_DEVICES"] == "1"
    assert "using GPU 1 (AMD Radeon RX 7800 XT, 16 GB)" in line and "GPU 0 (AMD Radeon(TM) Graphics) is integrated" in line


@pytest.mark.parametrize("gpus, use", [
    ([IGPU, CARD, BIG], 2),
    ([IGPU, BIG, BIG], 1),
    ([{**CARD, "integrated": 1}, {**BIG, "integrated": 0}], 1),
    ([{**IGPU, "name": "AMD Radeon 780M Graphics"}, CARD], 1),
    ([{**IGPU, "name": "AMD Radeon(TM) 8060S Graphics", "integrated": 0}, CARD], 1),
    ([{**IGPU, "integrated": 0}, {**CARD, "integrated": 0}], 1),
    ([CARD, IGPU], None),
    ([CARD, BIG], None),
    ([IGPU, IGPU], None),
    ([IGPU], None),
    ([CARD], None),
    ([], None),
    ([{**IGPU, "name": "AMD Radeon Graphics Pro X"}, CARD], None),
    ([{**IGPU, "name": "AMD Radeon RX Graphics 7600"}, CARD], None),
])
def test_which_gpu(gpus, use):
    assert device.discrete_gpu(gpus) == use


@pytest.mark.parametrize("gpus", [[CARD, IGPU], [CARD, BIG], [IGPU], []])
def test_nothing_changes_when_it_cannot_tell_or_need_not(amd, gpus):
    amd(gpus)
    assert device.use_discrete_amd_gpu() is None and "HIP_VISIBLE_DEVICES" not in os.environ


@pytest.mark.parametrize("name", device.GPU_CHOICE_VARS)
def test_a_gpu_the_user_chose_is_kept(amd, monkeypatch, name):
    calls = amd([IGPU, CARD])
    monkeypatch.setenv(name, "0")
    assert device.use_discrete_amd_gpu() is None and not calls
    assert {v: os.environ.get(v) for v in device.GPU_CHOICE_VARS if v in os.environ} == {name: "0"}


def test_only_a_rocm_build_lists_its_gpus(amd, monkeypatch):
    calls = amd([IGPU, CARD])
    monkeypatch.setattr(kukkiri, "_rocm_torch", lambda: False)
    assert device.use_discrete_amd_gpu() is None and not calls and "HIP_VISIBLE_DEVICES" not in os.environ
    monkeypatch.setattr(kukkiri, "_rocm_torch", lambda: True)
    monkeypatch.setenv("KUKKIRI_DEVICE", "cpu")
    assert device.use_discrete_amd_gpu() is None and not calls


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("python", 60), OSError("cannot start"), StopIteration(),
                                     ValueError("not json"), KeyError("name")])
def test_nothing_changes_when_the_gpus_cannot_be_listed(amd, monkeypatch, failure):
    amd([IGPU, CARD])

    def fail():
        raise failure

    monkeypatch.setattr(device, "_amd_gpus", fail)
    assert device.use_discrete_amd_gpu() is None and "HIP_VISIBLE_DEVICES" not in os.environ


def _answering(monkeypatch, tmp_path, body):
    script = tmp_path / "python"
    script.write_text(f"#!/bin/sh\n{body}\n")
    script.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(script))


@pytest.mark.skipif(os.name == "nt", reason="a shell script stands in for Python")
def test_the_listing_is_read_past_other_output_and_a_broken_one_changes_nothing(monkeypatch, tmp_path):
    for name in (*device.GPU_CHOICE_VARS, "KUKKIRI_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(kukkiri, "_rocm_torch", lambda: True)
    _answering(monkeypatch, tmp_path, "echo a warning; echo 'KUKKIRI_GPUS=[{\"name\": \"AMD Radeon(TM) Graphics\", "
               "\"memory\": 1, \"integrated\": 1}, {\"name\": \"AMD Radeon RX 9070 XT\", \"memory\": 17179869184, "
               "\"integrated\": 0}]'")
    assert "using GPU 1 (AMD Radeon RX 9070 XT, 16 GB)" in device.use_discrete_amd_gpu()
    listing = ("echo 'KUKKIRI_GPUS=[{\"name\": \"AMD Radeon(TM) Graphics\", \"memory\": 1, \"integrated\": 1}, "
               "{\"name\": \"AMD Radeon RX 9070 XT\", \"memory\": 2, \"integrated\": 0}]'")
    for body in ("exit 3", "echo KUKKIRI_GPUS=nonsense", "echo 'KUKKIRI_GPUS=[{}]'", "sleep 30", listing + "; exit 1"):
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(device, "GPU_LIST_TIMEOUT_S", 1)
        _answering(monkeypatch, tmp_path, body)
        assert device.use_discrete_amd_gpu() is None and "HIP_VISIBLE_DEVICES" not in os.environ


def test_the_listing_runs_in_this_python_and_says_nothing_without_rocm():
    out = subprocess.run([sys.executable, "-c", device.GPU_LIST_CODE], capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).stdout
    assert out.strip().splitlines()[-1] == "KUKKIRI_GPUS=[]"


def test_the_card_is_chosen_before_this_process_loads_pytorch(tmp_path):
    code = (
        "import os, sys\n"
        "import kukkiri, kukkiri.cli as cli\n"
        "from kukkiri import device\n"
        "kukkiri._rocm_torch = lambda: True\n"
        "device._amd_gpus = lambda: [{'name': 'AMD Radeon(TM) Graphics', 'memory': 1, 'integrated': None},\n"
        "                            {'name': 'AMD Radeon RX 7800 XT', 'memory': 2**34, 'integrated': None}]\n"
        "def check(args):\n"
        "    print('torch' in sys.modules, os.environ.get('HIP_VISIBLE_DEVICES'))\n"
        "    return 0\n"
        "cli._check = check\n"
        "cli.main(['check'])\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in (*device.GPU_CHOICE_VARS, "KUKKIRI_DEVICE")}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.stdout.split() == ["False", "1"], r.stderr[-2000:]
    r = subprocess.run([sys.executable, "-c", code.replace("['check']", "['check', '--gpu', '0']")], capture_output=True,
                       text=True, env=env)
    assert r.stdout.split()[1] == "None", r.stderr[-2000:]
