# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight snapshot for vLLM as an installable plugin.

Save each rank's post-processed model state on the first start, then rebuild
the model with dummy weights and copy the saved bytes back on later starts.
Enable it with VLLM_WEIGHT_SNAPSHOT_DIR=<dir>; no other change is needed.
"""

__version__ = "0.2.0"
