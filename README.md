# vllm-weight-snapshot

Fast vLLM restarts without root. The first start saves each rank's post-processed model state (weights after repacking, scales, drafter weights) to one file per rank. Later starts build the model with dummy weights and copy the saved bytes back with O_DIRECT reads, skipping checkpoint reads and weight preparation.

It is the same code as the vLLM pull requests vllm-project/vllm#68495 to #68500, packaged as a vLLM plugin so it works with released vLLM images today. When vLLM ships the snapshot itself, the plugin stays inactive.

## Use

```bash
pip install vllm-weight-snapshot          # inside the vLLM environment or image
export VLLM_WEIGHT_SNAPSHOT_DIR=/path/to/snapshots
vllm serve <model> ...                    # unchanged command
```

The first start loads normally and saves the snapshot; later starts with the same configuration restore it.

| Variable | Effect |
| --- | --- |
| `VLLM_WEIGHT_SNAPSHOT_DIR` | Enables the snapshot; one file per rank, `<dir>/<config hash>-rank<N>.bin` |
| `VLLM_WEIGHT_SNAPSHOT_REBUILD=1` | Deletes this configuration's file and saves a fresh one |
| `VLLM_WEIGHT_SNAPSHOT_CLEAR=1` | Deletes every snapshot of this rank and loads normally |
| `VLLM_WEIGHT_SNAPSHOT_AUDIT=1` | Lists CUDA tensors the snapshot does not cover |
| `VLLM_WEIGHT_SNAPSHOT_SKIP_FUNCS` | `module:function` list of pure weight-preparation functions to skip on restore |

vLLM logs `Unknown vLLM environment variable detected: VLLM_WEIGHT_SNAPSHOT_DIR` at startup: the variables keep the names used in the vLLM pull requests, which vLLM itself does not list yet. The warning is harmless.

## Tested

vLLM 0.34.0 official image (`vllm/vllm-openai:v0.34.0`, unmodified), DGX Spark (GB10), Qwen3.8 27B NVFP4 with MTP, plugin installed with `pip install --no-deps`: the first start saved a 21 GB snapshot; the warm-up and three restarts restored it (no checkpoint shard reads, model build 3.4 s) and reached ready in 39.5 s each, with identical greedy output across all five starts. The first start took 255.8 s, but it also built compile caches from scratch, so the difference is not the snapshot's alone.

## Reuse and integrity

The hash covers the checkpoint (repo@commit), quantization, dtypes, parallel layout, speculative config, GPU and software versions, so any change makes a restart load normally. The checkpoint's location is not part of it, so the directory can be copied to another machine with the same GPU and image.

Every tensor carries a checksum computed on the GPU. The save reads the file back from disk and publishes it only if every tensor matches; the restore checks the restored tensors and refuses a mismatch.

## Requirements

NVIDIA GPU, vLLM V1 (tested with 0.32 and 0.34 hook points), safetensors checkpoints. No privileges, no Kubernetes, no driver floor beyond what vLLM needs.

## License

Apache-2.0, like vLLM.
