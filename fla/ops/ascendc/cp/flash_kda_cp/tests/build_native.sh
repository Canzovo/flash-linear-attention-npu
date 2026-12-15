#!/usr/bin/env bash
# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
# Build in the same output directory as build_transport.sh bridge.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
test -f libkda_cp.so
python3 -B - "$here/native.cpp" <<'PY'
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import torch

torch_dir = Path(torch.__file__).parent
npu_dir = Path(find_spec("torch_npu").origin).parent
includes = [sysconfig.get_path("include"), torch_dir / "include", torch_dir / "include/torch/csrc/api/include",
            npu_dir / "include", npu_dir / "include/third_party/acl/inc"]
abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-fPIC", "-shared", "-fvisibility=hidden",
                f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *[f"-I{x}" for x in includes], sys.argv[1],
                f"-L{torch_dir / 'lib'}", f"-L{npu_dir / 'lib'}", "-L.", "-ltorch_python", "-ltorch_npu",
                "-ltorch_cpu", "-lc10", "-lkda_cp", "-Wl,-rpath,$ORIGIN", "-o", "kda_native.so"], check=True)
PY
