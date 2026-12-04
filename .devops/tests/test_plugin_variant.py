###############################################################################
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

import ctypes
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

# Loaded by path: importing habana_frameworks.torch would load the plugin
_spec = importlib.util.spec_from_file_location(
    "plugin_variant",
    Path(__file__).resolve().parents[2] / "python_packages/habana_frameworks/torch/utils/plugin_variant.py",
)
pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pv)

FORK_SIZE = 280
UPSTREAM_SIZE = 272
RECORDED = {pv.FORK: FORK_SIZE, pv.UPSTREAM: UPSTREAM_SIZE}


def libs(*variants, lazy=False):
    return {pv.plugin_lib_name(variant, lazy) for variant in variants}


BOTH = libs(pv.FORK, pv.UPSTREAM)


def select(version, runtime_size, recorded=None, existing=None, lazy=False):
    return pv.select_plugin_variant(
        version,
        lazy,
        runtime_size,
        RECORDED if recorded is None else recorded,
        BOTH if existing is None else existing,
    )


def test_fork_with_hpu_marker():
    assert select("2.14.1a0+hpu.git8c00d1d", FORK_SIZE) == (pv.FORK, None)


@pytest.mark.parametrize("existing", [BOTH, libs(pv.FORK)])
def test_fork_with_old_git_marker(existing):
    # Fork wheels released before "+hpu", and presubmit, which builds only the fork variant
    assert select("2.14.1a0+git8c00d1d", FORK_SIZE, {pv.FORK: FORK_SIZE}, existing) == (pv.FORK, None)
    assert select("2.13.0a0+git44faf71", FORK_SIZE, existing=existing) == (pv.FORK, None)


def test_fork_with_old_git_marker_in_lazy_mode():
    existing = libs(pv.FORK, pv.UPSTREAM, lazy=True)
    assert select("2.14.1a0+git8c00d1d", FORK_SIZE, existing=existing, lazy=True) == (pv.FORK, None)


@pytest.mark.parametrize(
    "version",
    [
        "2.13.0a0+git976d8bf",  # Red Hat source build
        "2.14.1+cpu",
        "2.14.1+cpu.cxx11.abi",
        "2.14.1",
    ],
)
def test_upstream(version):
    assert select(version, UPSTREAM_SIZE) == (pv.UPSTREAM, None)


@pytest.mark.parametrize(
    ("version", "runtime_size", "expected"),
    [
        ("2.14.1a0+hpu.git8c00d1d", UPSTREAM_SIZE, pv.UPSTREAM),
        ("2.14.1+cpu", FORK_SIZE, pv.FORK),
        ("2.14.1", FORK_SIZE, pv.FORK),
    ],
)
def test_marker_contradicted_by_layout_warns(version, runtime_size, expected):
    variant, warning = select(version, runtime_size)
    assert variant == expected
    assert version in warning
    assert f"loading the {expected} plugin" in warning


def test_without_recorded_sizes_marker_decides():
    # Without layout information "+git" keeps meaning the fork, as before the layout check
    assert select("2.14.1a0+hpu.git8c00d1d", FORK_SIZE, {}) == (pv.FORK, None)
    assert select("2.14.1a0+git8c00d1d", FORK_SIZE, {}) == (pv.FORK, None)
    assert select("2.14.1a0+git8c00d1d", FORK_SIZE, {}, libs(pv.FORK)) == (pv.FORK, None)
    assert select("2.14.1+cpu", UPSTREAM_SIZE, {}) == (pv.UPSTREAM, None)
    with pytest.raises(AssertionError, match="only supports PyTorch upstream"):
        select("2.14.1a0+git8c00d1d", FORK_SIZE, {}, libs(pv.UPSTREAM))
    with pytest.raises(AssertionError, match="only supports PyTorch upstream"):
        select("2.14.1a0+hpu.git8c00d1d", FORK_SIZE, {}, libs(pv.UPSTREAM))


def test_without_runtime_size_marker_decides_and_warns():
    for version, expected in (
        ("2.14.1a0+hpu.git8c00d1d", pv.FORK),
        ("2.14.1a0+git8c00d1d", pv.FORK),
        ("2.14.1+cpu", pv.UPSTREAM),
    ):
        variant, warning = select(version, None)
        assert variant == expected
        assert "Cannot read the c10::TensorImpl layout" in warning


def test_layout_matching_no_variant_raises():
    with pytest.raises(RuntimeError) as error:
        select("2.15.0a0+gitabcdef0", 288)
    assert all(text in str(error.value) for text in ("2.15.0a0+gitabcdef0", "288", "280", "272"))


def test_upstream_layout_with_fork_only_plugin_raises():
    with pytest.raises(RuntimeError, match=r"272 bytes.*fork PyTorch \(280 bytes\)"):
        select("2.13.0a0+git976d8bf", UPSTREAM_SIZE, {pv.FORK: FORK_SIZE}, libs(pv.FORK))


def test_no_plugin_raises():
    with pytest.raises(AssertionError, match=re.escape(f"{pv.plugin_lib_name(pv.FORK, False)} not found.")):
        select("2.14.1a0+hpu.git8c00d1d", FORK_SIZE, existing=set())


@pytest.mark.parametrize("version", ["2.14.1+cu126", "2.14.1+rocm6.4", "2.14.1+xpu"])
def test_gpu_builds_rejected(version):
    with pytest.raises(AssertionError, match="GPU build"):
        pv.check_cpu_build(version)


@pytest.mark.parametrize("version", ["2.14.1+cpu", "2.14.1a0+hpu.git8c00d1d", "2.13.0a0+git976d8bf", "2.14.1"])
def test_cpu_builds_accepted(version):
    pv.check_cpu_build(version)


@pytest.mark.parametrize("version", ["2.14.1+cpu", "2.13.0a0+git976d8bf"])
@pytest.mark.parametrize("variants", [(pv.FORK, pv.UPSTREAM), (pv.FORK,)])
def test_upstream_rejected_in_lazy_mode(version, variants):
    with pytest.raises(AssertionError, match="not supported in Lazy mode"):
        select(version, UPSTREAM_SIZE, existing=libs(*variants, lazy=True), lazy=True)


def test_lazy_fork_hint_only_when_layout_allows_fork():
    existing = libs(pv.FORK, pv.UPSTREAM, lazy=True)
    with pytest.raises(AssertionError, match=r"Lazy mode\.$"):
        select("2.14.1a0+gitcafe123", UPSTREAM_SIZE, existing=existing, lazy=True)
    # Unknown layout: "+git" keeps its old meaning, so lazy mode loads the fork plugin
    variant, warning = select("2.14.1a0+gitcafe123", None, existing=existing, lazy=True)
    assert variant == pv.FORK
    assert "Cannot read the c10::TensorImpl layout" in warning


def test_read_recorded_vtable_sizes(tmp_path):
    assert pv.read_recorded_vtable_sizes(tmp_path) == {}
    (tmp_path / "tensorimpl_vtable_size.txt").write_text("280\n")
    (tmp_path / "tensorimpl_vtable_size.upstream.txt").write_text("272\n")
    assert pv.read_recorded_vtable_sizes(tmp_path) == RECORDED
    (tmp_path / "tensorimpl_vtable_size.upstream.txt").write_text("")
    assert pv.read_recorded_vtable_sizes(tmp_path) == {pv.FORK: FORK_SIZE}


def test_vtable_size_unknown():
    assert pv.get_tensorimpl_vtable_size("libc10_not_loaded.so") is None
    assert pv.get_tensorimpl_vtable_size("libc.so.6") is None  # loaded, but has no TensorImpl vtable


def test_vtable_size_matches_nm():
    torch_spec = importlib.util.find_spec("torch")
    nm = shutil.which("nm")
    if torch_spec is None or nm is None:
        pytest.skip("needs torch and nm")
    libc10 = Path(torch_spec.submodule_search_locations[0]) / "lib" / "libc10.so"
    ctypes.CDLL(str(libc10))
    symbols = subprocess.run([nm, "-D", "-S", "--defined-only", libc10], capture_output=True, text=True, check=True)
    nm_size = re.search(r"[0-9a-f]+ ([0-9a-f]+) \w _ZTVN3c1010TensorImplE$", symbols.stdout, re.MULTILINE)
    assert pv.get_tensorimpl_vtable_size() == int(nm_size.group(1), 16)
