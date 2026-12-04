# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Print the exports that keep vLLM's compile and autotune caches in one directory.

Set before `vllm serve`, they make a fresh container or machine reuse the caches
a previous start built (Triton, Inductor, FlashInfer JIT and autotune, CUDA
ComputeCache), next to the weight snapshot:

    eval "$(vllm-weight-snapshot-env /path/to/snapshots)"
"""

import shlex
import sys
from pathlib import Path


def exports(root: str) -> dict[str, str]:
    base = Path(root).resolve() / "caches"
    return {
        "VLLM_WEIGHT_SNAPSHOT_DIR": str(Path(root).resolve()),
        "VLLM_CACHE_ROOT": str(base / "vllm"),  # torch.compile, FlashInfer autotune
        "TORCHINDUCTOR_CACHE_DIR": str(base / "inductor"),
        "TRITON_CACHE_DIR": str(base / "triton"),
        "FLASHINFER_WORKSPACE_BASE": str(base / "flashinfer"),  # JIT, CuTe-DSL
        "CUDA_CACHE_PATH": str(base / "nv"),  # PTX JIT ComputeCache
        "CUDA_CACHE_MAXSIZE": str(4 << 30),
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: vllm-weight-snapshot-env <snapshot dir>")
    for k, v in exports(sys.argv[1]).items():
        print(f"export {k}={shlex.quote(v)}")


if __name__ == "__main__":
    main()
