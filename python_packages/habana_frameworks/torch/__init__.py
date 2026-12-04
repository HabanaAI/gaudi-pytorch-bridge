###############################################################################
# Copyright (c) 2021-2026 Intel Corporation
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
import os
import warnings

# This is to ensure we don't start torch.inductor codecache process pool
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

# This is to prevent torch autoload mechanism from causing circular imports
import habana_frameworks.autoload

habana_frameworks.autoload.is_loaded = True

from habana_frameworks.torch.utils import plugin_variant
from habana_frameworks.torch.utils.internal import is_lazy
from packaging.version import Version

import torch
import torch._functorch.config

# Disable guess_tangent_strides_as_outputs to avoid expand operations with
# non-standard stride patterns that cause runtime errors with channels_last.
# This affects both CPU reference generation and HPU compilation.
# See: https://github.com/pytorch/pytorch/pull/173668
torch._functorch.config.guess_tangent_strides_as_outputs = False

REQUIRED_VERSION_FILE = "required_version.txt"
REQUIRED_VERSION_FILE_PATH = os.path.join(os.path.dirname(__file__), REQUIRED_VERSION_FILE)

with open(REQUIRED_VERSION_FILE_PATH) as req_ver_file:
    compile_time_ver = Version(req_ver_file.read())

run_time_ver = Version(torch.__version__)
plugin_variant.check_cpu_build(torch.__version__)

if not (run_time_ver.major == compile_time_ver.major and run_time_ver.minor == compile_time_ver.minor):
    raise AssertionError(
        f"Compile-time major/minor PyTorch version {compile_time_ver} differs from run-time {run_time_ver}."
    )

# A "+hpu" local version marks the Habana PyTorch fork; otherwise the TensorImpl layout of the running torch
# tells the fork and upstream PyTorch apart (see plugin_variant)
libdir = os.path.join(os.path.dirname(__file__), "lib")
recorded_vtable_sizes = plugin_variant.read_recorded_vtable_sizes(libdir)
selected_variant, variant_warning = plugin_variant.select_plugin_variant(
    torch.__version__,
    is_lazy(),
    plugin_variant.get_tensorimpl_vtable_size() if recorded_vtable_sizes else None,
    recorded_vtable_sizes,
    set(os.listdir(libdir)) if os.path.isdir(libdir) else set(),
)
if variant_warning:
    warnings.warn(variant_warning)
is_torch_fork = selected_variant == plugin_variant.FORK
is_upstream_cpu = not is_torch_fork

lib_to_load = plugin_variant.plugin_lib_name(selected_variant, is_lazy())
libpath = os.path.join(libdir, lib_to_load)
ctypes.CDLL(libpath, ctypes.RTLD_GLOBAL)

import habana_frameworks.torch.activity_profiler
import habana_frameworks.torch.core
import habana_frameworks.torch.distributed.hccl
import habana_frameworks.torch.hpu
import habana_frameworks.torch.hw_utilization_metric

try:
    from habana_frameworks.torch.version import __version__, version
except ImportError:
    warnings.warn(
        "Failed loading version info for habana_frameworks.torch. You are probably importing directly from repository. The version info will not be available."
    )
