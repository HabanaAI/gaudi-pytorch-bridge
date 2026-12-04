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

"""Chooses the plugin variant (Habana PyTorch fork or upstream PyTorch) that matches the running torch.

The fork makes c10::TensorImpl::set_storage_keep_dtype virtual, so its TensorImpl vtable is one slot larger and a
plugin built for one layout crashes on the other. Each variant records, at build time, the size of the vtable it was
compiled against (tensorimpl_vtable_size[.upstream].txt next to the plugin libraries); it is compared here with the
running libc10. Must not import torch or habana_frameworks: unit tests load this file directly.
"""

import contextlib
import ctypes
import os

from packaging.version import Version

FORK = "fork"
UPSTREAM = "upstream"
_LIB_SUFFIXES = {FORK: "", UPSTREAM: ".upstream"}

_TENSORIMPL_VTABLE = "_ZTVN3c1010TensorImplE"
_RTLD_DL_SYMENT = 1


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


class _Elf64Sym(ctypes.Structure):
    _fields_ = [
        ("st_name", ctypes.c_uint32),
        ("st_info", ctypes.c_ubyte),
        ("st_other", ctypes.c_ubyte),
        ("st_shndx", ctypes.c_uint16),
        ("st_value", ctypes.c_uint64),
        ("st_size", ctypes.c_uint64),
    ]


def plugin_lib_name(variant, lazy):
    return "libhabana_pytorch{}_plugin{}.so".format("" if lazy else "2", _LIB_SUFFIXES[variant])


def get_tensorimpl_vtable_size(libc10="libc10.so"):
    """Returns the size of c10::TensorImpl's vtable in the already loaded libc10, or None if it cannot be read."""
    try:
        lib = ctypes.CDLL(libc10, mode=os.RTLD_NOLOAD)
        address = ctypes.addressof(ctypes.c_char.in_dll(lib, _TENSORIMPL_VTABLE))
        dladdr1 = ctypes.CDLL("libdl.so.2").dladdr1
    except (OSError, ValueError, AttributeError):
        return None
    dladdr1.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo), ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    info, symbol = _DlInfo(), ctypes.c_void_p()
    if not dladdr1(address, ctypes.byref(info), ctypes.byref(symbol), _RTLD_DL_SYMENT) or not symbol.value:
        return None
    return ctypes.cast(symbol, ctypes.POINTER(_Elf64Sym)).contents.st_size


def read_recorded_vtable_sizes(libdir):
    """Returns {variant: vtable size} for the variants that recorded one at build time."""
    sizes = {}
    for variant, suffix in _LIB_SUFFIXES.items():
        path = os.path.join(libdir, f"tensorimpl_vtable_size{suffix}.txt")
        with contextlib.suppress(OSError, ValueError), open(path) as size_file:
            sizes[variant] = int(size_file.read())
    return sizes


def check_cpu_build(torch_version):
    version = Version(torch_version)
    if (version.local or "").startswith(("cu", "rocm", "xpu")):
        raise AssertionError(
            f"Current PyTorch version {version} is a GPU build; HPU requires the CPU build of PyTorch."
        )


def select_plugin_variant(torch_version, lazy, runtime_vtable_size, recorded_vtable_sizes, existing_files):
    """Returns (variant, warning or None) of the plugin to load for torch_version.

    The version marker ("+hpu" = fork) picks the variant unless the recorded vtable sizes contradict it. Without
    recorded sizes (older wheels, binaries collected outside a wheel) or a readable runtime size, the marker alone
    decides, and "+git" still counts as the fork, as it did before the layout check.
    """
    version = Version(torch_version)
    local = version.local or ""
    available = {variant for variant in _LIB_SUFFIXES if plugin_lib_name(variant, lazy) in existing_files}
    layout_known = runtime_vtable_size is not None and any(
        recorded_vtable_sizes.get(variant) is not None for variant in available
    )
    fork_marker = ("hpu",) if layout_known else ("hpu", "git")
    preferred = FORK if local.startswith(fork_marker) else UPSTREAM
    other = UPSTREAM if preferred == FORK else FORK

    def recorded_size(variant):
        return recorded_vtable_sizes.get(variant) if variant in available else None

    def matches(variant):
        return runtime_vtable_size is not None and recorded_size(variant) == runtime_vtable_size

    def contradicted(variant):
        return None not in (runtime_vtable_size, recorded_size(variant)) and not matches(variant)

    variant, warning, mismatch = preferred, None, False
    if runtime_vtable_size is None and any(recorded_size(v) is not None for v in available):
        warning = f"Cannot read the c10::TensorImpl layout of PyTorch {version}; choosing the plugin by version only."
    elif matches(other) and not matches(preferred):
        variant = other
        # "+git<sha>" is the default local version of any PyTorch source build (and of the fork before "+hpu"), so it
        # does not say which variant to expect
        if not local.startswith("git"):
            warning = (
                f"PyTorch {version} looks like {preferred} PyTorch by its version, but its c10::TensorImpl "
                f"layout matches {other} PyTorch; loading the {other} plugin."
            )
    else:
        mismatch = contradicted(preferred) or (preferred not in available and contradicted(other))

    if lazy and variant == UPSTREAM:
        fork_hint = ""
        if local.startswith("git") and not contradicted(FORK):
            fork_hint = " If this is the Habana PyTorch fork, it must be built with PYTORCH_BUILD_VERSION=<version>+hpu.<suffix>."
        raise AssertionError(f"Upstream PyTorch version {version} is not supported in Lazy mode.{fork_hint}")

    if mismatch:
        built_for = " and ".join(
            f"{v} PyTorch ({recorded_size(v)} bytes)" for v in (FORK, UPSTREAM) if recorded_size(v) is not None
        )
        raise RuntimeError(
            f"PyTorch {version} has a c10::TensorImpl vtable of {runtime_vtable_size} bytes, but this "
            f"habana-torch-plugin was built for {built_for}. Install a PyTorch build that matches the plugin."
        )

    if variant not in available:
        lib = plugin_lib_name(variant, lazy)
        if other in available:
            raise AssertionError(
                f"{lib} not found. This version of habana-torch-plugin only supports PyTorch {other} but {version} is installed."
            )
        raise AssertionError(f"{lib} not found.")

    return variant, warning
