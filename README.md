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
| `VLLM_WEIGHT_SNAPSHOT_GDN_CACHE` | On by default with a snapshot directory (`0` turns it off, `1` turns it on without one): on FlashInfer < 0.7.5 keeps the compiled GDN prefill kernels on disk, a backport of flashinfer-ai/flashinfer#9357. Qwen3.8 27B restart on vLLM 0.34.0, GB10: 41.8-42.4 s without, 31.5-32.0 s with, same text |
| `VLLM_FLASHINFER_MOE_FUSED_FINALIZE` | `0`: FlashInfer CUTLASS MoE uses its deterministic finalize; `1`: allows the fused (atomic) one; unset: FlashInfer's default. Works without a snapshot too |

vLLM logs `Unknown vLLM environment variable detected: VLLM_WEIGHT_SNAPSHOT_DIR` at startup: the variables keep the names used in the vLLM pull requests, which vLLM itself does not list yet. The warning is harmless.

## Tested

Unmodified `vllm/vllm-openai:v0.34.0` on DGX Spark (GB10), plugin installed with `pip install --no-deps`, one exclusive node per model, warm compile caches, three starts after a discarded warm-up, page cache dropped before every start:

| Model | Plain restart | With the snapshot | Restore |
|---|---|---|---|
| Qwen3.8 27B NVFP4 + MTP | 57.4-59.9 s | 40.3-41.3 s | 19.6 GiB in 3.0-3.2 s |
| Qwen3.8 Flash-Next NVFP4 + MTP | 125.1-134.2 s | 69.2-71.3 s | 98.4 GiB in 9.2-9.4 s |
| Nemotron 3.5 Super VL NVFP4 + DFlash | 67.8-68.9 s | 42.9-44.0 s | 68.3 GiB in 7.2-7.5 s |
| Nemotron 3.5 Bolt 24GB + DFlash | 169.3-176.9 s | 69.3-72.7 s | 21.9 GiB in 3.1-3.4 s |
| Qwen3.8 27B, TP=2 across two Sparks | 48.1-69.4 s | 42.6-47.0 s | 9.8 GiB per rank in 2.6-2.7 s |

Greedy output matches between plain and snapshot starts. Flash-Next and Super VL vary from start to start in both arms, because of FlashInfer's fused MoE finalize; with `VLLM_FLASHINFER_MOE_FUSED_FINALIZE=0` Super VL gave the same text in all eight requests over four starts.

## Where a restart's time goes

Qwen3.8 27B NVFP4 + MTP, same setup as above, three starts after a warm-up per row, identical greedy text throughout:

| Configuration | Restart |
| --- | --- |
| Plain vLLM 0.34.0 | 57.4-59.9 s |
| Weight snapshot | 40.3-41.3 s |
| Weight snapshot + GDN kernel disk cache (0.4.0, default) | 30.9-31.5 s |

The table above (per model) was measured with 0.3.0, before the GDN cache. Of the remaining ~31 s, roughly 8 s are process start and imports, 5 s building the model with dummy weights, 3-5 s reading the snapshot, and 3 s autotune (already read from vLLM's on-disk cache) and CUDA graph capture. None of these can be saved to disk the way the weights and compiled kernels are: forcing `fork` instead of `spawn` gave 30.5-31.4 s, and the imports that look avoidable mostly load modules `vllm serve` needs anyway.

## Fresh containers: keep the compile caches too

A snapshot skips weight loading; a fresh container or machine still rebuilds Triton, Inductor, FlashInfer JIT/autotune and CUDA ComputeCache caches, which dominate its first start. `vllm-weight-snapshot-env` prints the exports that put them next to the snapshot:

```bash
eval "$(vllm-weight-snapshot-env /path/to/snapshots)"   # also sets VLLM_WEIGHT_SNAPSHOT_DIR
vllm serve <model> ...
```

Measured on DGX Spark (GB10), unmodified `vllm/vllm-openai:v0.34.0`, Qwen3.8 27B NVFP4 with MTP, every start in a new container with a private `HOME`: with an empty directory the first start took 251.7-257.8 s (n=3); reusing the directory filled by a previous container it took 44.1-50.2 s (n=3), greedy output identical. The caches take 169 MB.

## Compared with vLLM Fast Start

vLLM ships "Fast Start" (`vllm preload` plus `--load-format ipc_cache`, [docs](https://docs.vllm.ai/en/latest/features/preload.html)): a daemon per GPU keeps the prepared weights in GPU memory and restarting engines map them zero-copy. When it applies, it avoids even the disk read. The two differ in scope:

| | Weight snapshot (this plugin) | vLLM Fast Start |
|---|---|---|
| Survives a reboot or a new container | Yes, the snapshot is a file | No, the weights live in a running daemon |
| Copy to another machine | Yes, same GPU and image | No |
| Extra process holding GPU memory | No | Yes, the daemon |
| Quantization methods | Any: it saves the state after preparation | Only methods that declare support for pre-processed weights |

On DGX Spark with Qwen3.8 27B NVFP4 + MTP (same node, warm compile caches, n=3 after a warm-up, identical greedy output):

| vLLM | Plain restart | Weight snapshot | Fast Start |
|---|---|---|---|
| 0.34.0 | 46.0-47.6 s | 39.3-39.8 s | not usable: falls back to disk, 46.1-47.6 s |
| nightly 0.35.0rc1.dev208 | 46.6-49.2 s (one 88.3 s outlier) | 29.5-30.5 s | not usable: falls back to disk, 43.0-49.6 s |

`vllm preload` stops with `UnsupportedQuantForIPCError` on `linear_attn.in_proj_qkvz` (`ModelOptLinearMethod does not support loading from pre-processed weights`) in both versions. For models and quantizations that Fast Start supports, and while the machine stays up, it is the better choice.

## Reuse and integrity

The hash covers the checkpoint (repo@commit), quantization, dtypes, parallel layout, speculative config, GPU and software versions, so any change makes a restart load normally. The checkpoint's location is not part of it, so the directory can be copied to another machine with the same GPU and image.

Every tensor carries a checksum computed on the GPU. The save reads the file back from disk and publishes it only if every tensor matches; the restore checks the restored tensors and refuses a mismatch.

## Requirements

NVIDIA GPU, vLLM V1 (tested with 0.32 and 0.34 hook points), safetensors checkpoints. No privileges, no Kubernetes, no driver floor beyond what vLLM needs.

## License

Apache-2.0, like vLLM.
