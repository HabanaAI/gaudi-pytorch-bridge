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

# Sets out_var to the size of c10::TensorImpl's vtable in libc10, or to "" if it cannot be read. The Habana PyTorch fork
# makes TensorImpl::set_storage_keep_dtype virtual, so the size tells its TensorImpl layout from upstream's.
function(get_tensorimpl_vtable_size libc10 out_var)
  execute_process(
    COMMAND ${CMAKE_NM} -D -S --defined-only "${libc10}"
    OUTPUT_VARIABLE dynamic_symbols
    ERROR_QUIET
    RESULT_VARIABLE nm_result)
  set(size "")
  if(nm_result EQUAL 0 AND dynamic_symbols MATCHES "[0-9a-f]+ ([0-9a-f]+) [A-Za-z] _ZTVN3c1010TensorImplE\n")
    math(EXPR size "0x${CMAKE_MATCH_1}" OUTPUT_FORMAT DECIMAL)
  endif()
  set(${out_var}
      "${size}"
      PARENT_SCOPE)
endfunction()
