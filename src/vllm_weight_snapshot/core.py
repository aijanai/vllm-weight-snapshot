# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot of post-processed model state.

The first start saves every CUDA tensor and Python scalar reachable from the
model modules after process_weights_after_loading. Later starts build the model
with dummy weights, which gives the same structure, and copy the saved bytes
back, skipping checkpoint reads and weight conversion.

Enabled with VLLM_WEIGHT_SNAPSHOT_DIR; see load_model().
"""

import contextlib
import json
import logging
import mmap
import os
import time
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import regex as re
import torch
from torch import nn

from vllm_weight_snapshot import _env as envs

try:  # the CUDA checksum kernel; without Triton only the CPU path is available
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

logger = logging.getLogger(
    "vllm.weight_snapshot"
)  # under vLLM's configured "vllm" logger

_ALIGN = 4096
_CHUNK = 256 << 20
_MAGIC = "vllm-weight-snapshot-v6"
_SCALARS = (bool, int, float)
_DEPTH = 6
_SUM_BLOCK = 4096  # uint32 words per checksum program


def snapshot_path(root: str, config_hash: str, rank: int) -> Path:
    return Path(root) / f"{config_hash}-rank{rank}.bin"


def resolve(root: str, config_hash: str, rank: int, clear: bool, rebuild: bool):
    """Snapshot path to use, after the one-shot CLEAR / REBUILD requests.

    CLEAR deletes every snapshot file of this rank in `root` (all keys) and
    returns None, so the model loads normally without saving. REBUILD deletes
    this rank's file for the current key and returns its path, so the model
    loads normally and saves a fresh snapshot. Both flags apply on every start
    while set."""
    if clear and rebuild:
        raise ValueError(
            "VLLM_WEIGHT_SNAPSHOT_CLEAR and VLLM_WEIGHT_SNAPSHOT_REBUILD are "
            "mutually exclusive"
        )
    path = snapshot_path(root, config_hash, rank)
    if clear:
        stale = [
            *Path(root).glob(f"*-rank{rank}.bin"),
            *Path(root).glob(f"*-rank{rank}.tmp*"),
        ]
        for f in stale:
            f.unlink(missing_ok=True)
        logger.info(
            "Weight snapshot: cleared %d file(s) of rank %d in %s",
            len(stale),
            rank,
            root,
        )
        return None
    if rebuild:
        path.unlink(missing_ok=True)
        logger.info("Weight snapshot: rebuilding %s", path)
    return path


def _checkpoint_id(path) -> object:
    """Location-independent identity of a checkpoint.

    For an HF cache snapshot, repo@commit already pins the files, so the weights
    need not be present when restoring; elsewhere use weight file names/sizes."""
    import hashlib

    if path is None or not os.path.isdir(str(path)):
        return path
    p = Path(path).resolve()
    cfg = p / "config.json"
    digest = hashlib.sha256(cfg.read_bytes()).hexdigest()[:16] if cfg.exists() else None
    if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        repo = p.parent.parent.name[len("models--") :].replace("--", "/")
        return [f"{repo}@{p.name}", digest]
    files = sorted(
        (f.name, f.stat().st_size)
        for f in p.iterdir()
        if f.suffix in (".safetensors", ".bin", ".pt", ".gguf")
    )
    return [p.name, files, digest]


def weights_key(vllm_config) -> str:
    """Hash of the settings that shape post-processed weights.

    compute_hash() is not stable across processes for some configs (seen with
    dflash), so the key is built from model, quantization and parallel layout.
    It is independent of where the checkpoint lives, so snapshots can be copied
    between servers with the same GPU and software stack."""
    import hashlib

    import vllm

    m, p, s = vllm_config.model_config, vllm_config.parallel_config, None
    spec = vllm_config.speculative_config
    if spec is not None:
        s = [
            getattr(spec, "method", None),
            getattr(spec, "num_speculative_tokens", None),
        ]
        draft = getattr(spec, "draft_model_config", None)
        s.append(_checkpoint_id(draft.model) if draft is not None else spec.model)
    overrides = (
        m.hf_overrides if not callable(m.hf_overrides) else repr(type(m.hf_overrides))
    )
    eplb = getattr(p, "eplb_config", None)
    parts = [
        _checkpoint_id(m.model),
        m.revision,
        str(m.dtype),
        m.quantization,
        overrides,
        getattr(vllm_config.cache_config, "cache_dtype", None),
        p.tensor_parallel_size,
        p.pipeline_parallel_size,
        # Which experts each rank holds: EP size and placement (same shapes,
        # different experts for a different placement), redundant experts.
        getattr(p, "data_parallel_size", None),
        getattr(p, "prefill_context_parallel_size", None),
        getattr(p, "enable_expert_parallel", None),
        getattr(p, "expert_placement_strategy", None),
        getattr(p, "enable_eplb", None),
        getattr(eplb, "num_redundant_experts", None),
        s,
        getattr(m.multimodal_config, "language_model_only", None),
        torch.__version__,
        torch.version.cuda,
        vllm.__version__,
        torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
        _MAGIC,
    ]
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:10]


def _round_up(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def _walk(value, key: str, depth: int, seen: set[int]) -> Iterator[tuple[str, object]]:
    """Yield (key, tensor or scalar) found in an attribute value.

    Non-module objects are followed several levels deep (e.g. MoE quant descriptors
    hold per-expert scales); each object is visited once to cut cycles."""
    if isinstance(value, (torch.Tensor, *_SCALARS)):
        yield key, value
        return
    if depth == 0 or isinstance(value, (nn.Module, type, str, bytes)):
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _walk(v, f"{key}[{i}]", depth - 1, seen)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, (str, int)):
                yield from _walk(v, f"{key}[{k!r}]", depth - 1, seen)
    elif hasattr(value, "__dict__"):
        for k, v in vars(value).items():
            yield from _walk(v, f"{key}.{k}", depth - 1, seen)


def collect_state(
    roots: dict[str, nn.Module],
) -> tuple[list[tuple[str, torch.Tensor]], dict[str, object], dict[str, list[str]]]:
    """CUDA and pinned host tensors (deduplicated by view), scalars, and the other
    keys each tensor was reached under, in a stable order keyed by module path and
    attribute name. Pinned host tensors hold offloaded tables (e.g. embeddings)."""
    tensors: list[tuple[str, torch.Tensor]] = []
    scalars: dict[str, object] = {}
    aliases: dict[str, list[str]] = {}
    seen: dict[tuple, str] = {}
    visited: set[int] = set()
    for root_name, root in roots.items():
        for mod_name, module in root.named_modules():
            for attr, value in vars(module).items():
                if attr in ("_modules", "training") or attr.startswith("__"):
                    continue
                base = f"{root_name}/{mod_name}/{attr}"
                for key, v in _walk(value, base, _DEPTH, visited):
                    if isinstance(v, torch.Tensor):
                        if not (v.is_cuda or v.is_pinned()) or v.numel() == 0:
                            continue
                        ident = (v.data_ptr(), v.nbytes, tuple(v.shape), v.dtype)
                        if ident in seen:
                            aliases.setdefault(seen[ident], []).append(key)
                            continue
                        seen[ident] = key
                        tensors.append((key, v))
                    else:
                        scalars[key] = v
    return tensors, scalars, aliases


def _describe(tensors, aliases) -> list[dict]:
    return [
        {
            "key": k,
            "dtype": str(t.dtype),
            "shape": list(t.shape),
            "nbytes": t.nbytes,
            "aliases": aliases.get(k, []),
        }
        for k, t in tensors
    ]


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


if triton is not None:

    @triton.jit
    def _checksum_kernel(words, n, start, acc, BLOCK: tl.constexpr):
        # a += x, b += (start + i + 1) * x over uint32 words, wrapping mod 2^64.
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(words + offs, mask=mask, other=0).to(tl.int64) & 0xFFFFFFFF
        tl.atomic_add(acc, tl.sum(x, axis=0))
        tl.atomic_add(acc + 1, tl.sum(x * (start + offs + 1), axis=0))


_MASK64 = (1 << 64) - 1


class _Checksum:
    """Position-weighted checksum over uint32 words, wrapping mod 2^64:
    a = sum x, b = sum (i+1) x. A flipped bit changes a; a misplaced block
    changes b. Wrapping addition makes it independent of summation order, so a
    single fused GPU pass gives the same value as the CPU path. It can be fed
    in chunks; every chunk but the last must be a multiple of 4 bytes."""

    def __init__(self, acc: torch.Tensor):
        self.acc = acc  # int64[2], on the device of the data

    def update(self, chunk: torch.Tensor, byte_off: int) -> None:
        if chunk.numel() % 4 or chunk.storage_offset() % 4:
            pad = torch.zeros(
                _round_up4(chunk.numel()), dtype=torch.uint8, device=chunk.device
            )
            pad[: chunk.numel()] = chunk
            chunk = pad
        words = chunk.view(torch.int32)
        n, start = words.numel(), byte_off // 4
        if n == 0:
            return
        if words.is_cuda and triton is not None:
            grid = (triton.cdiv(n, _SUM_BLOCK),)
            _checksum_kernel[grid](words, n, start, self.acc, BLOCK=_SUM_BLOCK)
            return
        x = words.numpy().view(np.uint32).astype(np.uint64)
        pos = np.arange(start + 1, start + 1 + n, dtype=np.uint64)
        a = int(x.sum(dtype=np.uint64))
        b = int((x * pos).sum(dtype=np.uint64))
        old = [v & _MASK64 for v in self.acc.tolist()]
        self.acc.copy_(torch.tensor([_signed(old[0] + a), _signed(old[1] + b)]))


def _signed(v: int) -> int:
    v &= _MASK64
    return v - (1 << 64) if v >> 63 else v


def _round_up4(n: int) -> int:
    return (n + 3) // 4 * 4


def _checksums(tensors) -> list[list[int]]:
    """Checksums of many tensors with one device sync. Host tensors are staged
    through a GPU buffer, which is far faster than summing them on the CPU."""
    gpu = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else None
    )
    dev = gpu or torch.device("cpu")
    acc = torch.zeros(len(tensors), 2, dtype=torch.int64, device=dev)
    scratch = None
    host = 0
    for i, t in enumerate(tensors):
        src = _as_bytes(t)
        c = _Checksum(acc[i])
        if src.device == dev:
            c.update(src, 0)
            continue
        host += src.numel()
        if scratch is None:
            scratch = torch.empty(_CHUNK, dtype=torch.uint8, device=dev)
        for off in range(0, src.numel(), _CHUNK):
            n = min(_CHUNK, src.numel() - off)
            scratch[:n].copy_(src[off : off + n])
            c.update(scratch[:n], off)
    if host:
        logger.info(
            "Weight snapshot checksums staged %.2f GiB of host tensors", host / 2**30
        )
    return acc.tolist()


def _checksum(t: torch.Tensor) -> list[int]:
    return _checksums([t])[0]


def _pinned() -> torch.Tensor:
    return torch.empty(_CHUNK, dtype=torch.uint8, pin_memory=True)


def save(roots: dict[str, nn.Module], path: Path) -> None:
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    tensors, scalars, aliases = collect_state(roots)
    described = _describe(tensors, aliases)
    for e, chk in zip(described, _checksums([t for _, t in tensors])):
        e["sum"] = chk
    header = json.dumps(
        {
            "magic": _MAGIC,
            "tensors": described,
            "scalars": scalars,
            "skipped_funcs": {k: v for k, v in _recorded.items() if v},
        }
    ).encode()
    data_off = _round_up(len(header) + 12)
    tmp = path.with_suffix(f".tmp{os.getpid()}")  # concurrent cold starts on one node
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = _pinned()
    with open(tmp, "wb") as f:
        f.write(len(header).to_bytes(8, "little"))
        f.write(zlib.crc32(header).to_bytes(4, "little") + header)
        f.write(b"\0" * (data_off - 12 - len(header)))
        for _, t in tensors:
            src = _as_bytes(t)
            for off in range(0, src.numel(), _CHUNK):
                n = min(_CHUNK, src.numel() - off)
                buf[:n].copy_(src[off : off + n])
                f.write(memoryview(buf.numpy())[:n])
            f.write(b"\0" * (_round_up(src.numel()) - src.numel()))
        f.flush()
        os.fsync(f.fileno())
    try:
        _verify_written(tmp, described, [t for _, t in tensors], data_off)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    total = sum(t.nbytes for _, t in tensors)
    logger.info(
        "Weight snapshot saved: %d tensors, %d scalars, %.2f GiB in %.1f s to %s",
        len(tensors),
        len(scalars),
        total / 2**30,
        time.perf_counter() - t0,
        path,
    )


def _verify_written(path: Path, described, tensors, data_off: int) -> None:
    """Read the file back from disk and check every tensor against its checksum,
    so a snapshot is only published once its bytes are known to be on disk."""
    fd = _open_direct(path)
    buf = _pinned()
    view = memoryview(buf.numpy())
    try:
        off = data_off
        for e, t in zip(described, tensors):
            n = e["nbytes"]
            scratch = torch.empty(min(n, _CHUNK), dtype=torch.uint8, device=t.device)
            c = _Checksum(torch.zeros(2, dtype=torch.int64, device=t.device))
            for pos in range(0, n, _CHUNK):
                k = min(_CHUNK, n - pos)
                _pread_exact(fd, view[: _round_up(k)], off + pos, k)
                scratch[:k].copy_(buf[:k])
                c.update(scratch[:k], pos)
            if c.acc.tolist() != e["sum"]:
                raise RuntimeError(
                    f"weight snapshot {path}: {e['key']} differs on disk from memory"
                )
            off += _round_up(n)
    finally:
        os.close(fd)


def _pread_exact(fd: int, buf, pos: int, need: int) -> None:
    """Read at least `need` bytes into `buf` at `pos`; short reads raise."""
    view = memoryview(buf)
    got = 0
    while got < need:
        n = os.preadv(fd, [view[got:]], pos + got)
        if n <= 0:
            raise RuntimeError(
                f"weight snapshot is truncated: needed {need} bytes at offset "
                f"{pos}, read {got}; delete it to rebuild"
            )
        got += n


def _read_header(fd: int) -> tuple[dict, int]:
    head = mmap.mmap(-1, _ALIGN)
    _pread_exact(fd, head, 0, 12)
    hlen = int.from_bytes(head[:8], "little")
    crc = int.from_bytes(head[8:12], "little")
    hbuf = mmap.mmap(-1, _round_up(hlen + 12))
    _pread_exact(fd, hbuf, 0, hlen + 12)
    raw = bytes(hbuf[12 : 12 + hlen])
    if zlib.crc32(raw) != crc:
        raise RuntimeError("weight snapshot header is corrupt; delete it to rebuild")
    return json.loads(raw), _round_up(hlen + 12)


def _check_size(fd: int, header: dict, data_off: int, path: Path) -> None:
    """Reject a file shorter than its header says, before touching the model."""
    end = data_off + sum(_round_up(e["nbytes"]) for e in header.get("tensors", []))
    size = os.fstat(fd).st_size
    if size < end:
        raise RuntimeError(
            f"weight snapshot {path} is truncated ({size} of {end} bytes); "
            "delete it to rebuild"
        )


def _open_direct(path: Path) -> int:
    """O_DIRECT bypasses the page cache; tmpfs and some overlay setups reject it."""
    try:
        return os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
    except OSError:
        return os.open(path, os.O_RDONLY)


def restore(roots: dict[str, nn.Module], path: Path) -> None:
    """Copy the snapshot into the dummy-initialized model state."""
    tensors, scalars, aliases = collect_state(roots)
    fd = _open_direct(path)
    try:
        header, offset = _read_header(fd)
        if header.get("magic") != _MAGIC:
            raise RuntimeError(f"weight snapshot {path} has an old format; delete it")
        _check_size(fd, header, offset, path)
        plan = _plan(roots, header.get("tensors", []), tensors, aliases, offset, path)
        # Two pinned buffers: the disk read of one overlaps the H2D copy of the other.
        bufs = [_pinned(), _pinned()]
        views = [memoryview(b.numpy()) for b in bufs]
        events = [torch.cuda.Event(), torch.cuda.Event()]
        torch.accelerator.synchronize()
        t0 = time.perf_counter()
        i = 0
        for t, offset in plan:
            dst = t.detach()
            if dst.is_contiguous():
                target = dst.reshape(-1).view(torch.uint8)
            else:
                target = torch.empty(t.nbytes, dtype=torch.uint8, device=t.device)
            for off in range(0, t.nbytes, _CHUNK):
                n = min(_CHUNK, t.nbytes - off)
                events[i].synchronize()
                _pread_exact(fd, views[i][: _round_up(n)], offset + off, n)
                target[off : off + n].copy_(bufs[i][:n], non_blocking=True)
                events[i].record()
                i ^= 1
            if not dst.is_contiguous():
                dst.copy_(target.view(t.dtype).view(t.shape))
        torch.accelerator.synchronize()
        t_load = time.perf_counter() - t0
        got = _checksums([t for t, _ in plan])
        for chk, e in zip(got, header.get("tensors", [])):
            if chk != e["sum"]:
                raise RuntimeError(
                    f"weight snapshot {path}: restored {e['key']} does not match "
                    "its checksum; delete it to rebuild"
                )
    finally:
        os.close(fd)
    _restore_scalars(roots, header.get("scalars", {}), scalars)
    if envs.VLLM_WEIGHT_SNAPSHOT_AUDIT:
        _audit(roots, tensors)
    total = sum(t.nbytes for _, t in tensors)
    elapsed = time.perf_counter() - t0
    logger.info(
        "Weight snapshot restored: %.2f GiB in %.1f s (%.2f GB/s, checksums "
        "%.2f s) from %s",
        total / 2**30,
        elapsed,
        total / t_load / 1e9,
        elapsed - t_load,
        path,
    )


def _plan(roots, saved: list[dict], tensors, aliases, offset: int, path) -> list:
    """Match saved entries to live tensors by key or alias; return (tensor, offset).

    Attributes the real load created but the dummy build did not (e.g. fused
    drafter weights) are allocated, or bound to the live tensor they aliased.
    Anything else that does not match is an error: never restore partially."""
    now = dict(tensors)
    for k, others in list(aliases.items()):
        for o in others:
            now.setdefault(o, now.get(k))
    live_keys = set(now)
    plan, problems = [], []
    for e in saved:
        keys = [e["key"], *e.get("aliases", [])]
        found = [now.pop(k) for k in keys if now.get(k) is not None]
        t = found[0] if found else _create(roots, e["key"], e)
        at = offset
        offset += _round_up(e["nbytes"])
        if t is None or str(t.dtype) != e["dtype"] or list(t.shape) != e["shape"]:
            problems.append(e["key"])
            continue
        for k in keys:
            if k not in live_keys and not _bind(roots, k, t):
                problems.append(f"{k} (cannot bind alias)")
        plan.append((t, at))
    live = {id(t) for t, _ in plan}
    problems += [f"{k} (not in snapshot)" for k, t in now.items() if id(t) not in live]
    if problems:
        raise RuntimeError(
            f"weight snapshot {path} does not match the model: {problems[:6]} "
            f"({len(problems)} total); delete it to rebuild"
        )
    return plan


def _audit(roots, tensors) -> None:
    """Log live CUDA tensors whose storage the snapshot does not cover."""
    import gc

    covered = {t.untyped_storage().data_ptr() for _, t in tensors}
    seen, missed = set(), []
    for obj in gc.get_objects():
        if isinstance(obj, torch.Tensor) and obj.is_cuda and obj.numel():
            ptr = obj.untyped_storage().data_ptr()
            if ptr in covered or ptr in seen:
                continue
            seen.add(ptr)
            owners = [type(r).__name__ for r in gc.get_referrers(obj)][:4]
            missed.append(
                (obj.untyped_storage().nbytes(), obj.dtype, tuple(obj.shape), owners)
            )
    missed.sort(key=lambda m: -m[0])
    logger.warning(
        "Weight snapshot audit: %d uncovered CUDA storages, %.2f GiB",
        len(missed),
        sum(m[0] for m in missed) / 2**30,
    )
    for m in missed[:40]:
        logger.warning("  uncovered %.1f MiB %s %s via %s", m[0] / 2**20, *m[1:])


def _bind(roots, key: str, t) -> bool:
    """Point the attribute path `key` at tensor t if it is missing or None."""
    root_name, mod_name, path = key.split("/", 2)
    obj = roots[root_name].get_submodule(mod_name)
    # A plain view: binding a Parameter would register it on the module.
    if isinstance(t, nn.Parameter) and not path.startswith("_parameters"):
        t = t.detach()
    try:
        _set_path(obj, path, t, create=True)
        return True
    except (AttributeError, IndexError, KeyError, TypeError):
        return False


def _create(roots, key: str, e: dict):
    root_name, mod_name, _path = key.split("/", 2)
    module = roots[root_name].get_submodule(mod_name)
    device = next(module.parameters(), torch.empty(0, device="cuda")).device
    dtype = getattr(torch, e["dtype"].removeprefix("torch."))
    t = torch.empty(e["shape"], dtype=dtype, device=device)
    return t if _bind(roots, key, t) else None


_TOKEN = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)|\[(\d+|'[^']*')\]")


def _set_path(obj, path: str, value, create: bool = False) -> None:
    """Set a value at an attribute/index path such as `a.b[0]['k']`.

    With create, missing attributes and list or tuple slots on the way are
    added; a tuple is rebuilt and stored back in its parent."""
    steps = [(m[1], m[2]) for m in _TOKEN.finditer("." + path)]
    parent = key = None
    for i, (attr, idx) in enumerate(steps):
        last = i == len(steps) - 1
        nxt_is_index = not last and steps[i + 1][0] is None
        if attr is not None:
            if last:
                setattr(obj, attr, value)
            else:
                if create and getattr(obj, attr, None) is None:
                    setattr(obj, attr, [] if nxt_is_index else None)
                parent, key = obj, ("attr", attr)
                obj = getattr(obj, attr)
        else:
            k = idx[1:-1] if idx.startswith("'") else int(idx)
            if create and isinstance(obj, tuple) and isinstance(k, int) and parent:
                obj = list(obj)
                _put(parent, key, obj)
                frozen = (parent, key)
            else:
                frozen = None
            if create and isinstance(obj, list) and isinstance(k, int):
                obj.extend([None] * (k + 1 - len(obj)))
            if last:
                obj[k] = value
            if frozen:
                _put(*frozen, tuple(obj))
            if not last:
                parent, key = obj, ("item", k)
                obj = obj[k]


def _put(parent, key, value) -> None:
    kind, k = key
    if kind == "attr":
        setattr(parent, k, value)
    else:
        parent[k] = value


def _restore_scalars(roots, saved: dict, now: dict) -> None:
    """Data-dependent scalars (e.g. global scales) come from the real weights."""
    changed = [k for k, v in saved.items() if k in now and now[k] != v]
    for key in changed:
        root_name, mod_name, path = key.split("/", 2)
        try:
            _set_path(roots[root_name].get_submodule(mod_name), path, saved[key])
        except (AttributeError, IndexError, KeyError, TypeError) as e:
            logger.warning("Weight snapshot: scalar %s not restored (%s)", key, e)
    if changed:
        logger.info("Weight snapshot: restored %d data-dependent scalars", len(changed))


def _roots(model_runner) -> dict[str, nn.Module]:
    """The model plus any drafter modules (field names differ across versions)."""
    roots = {"model": model_runner.model}
    for holder in ("speculator", "drafter"):
        obj = getattr(model_runner, holder, None)
        for name, value in vars(obj).items() if obj is not None else ():
            if isinstance(value, nn.Module):
                roots[f"{holder}.{name}"] = value
    return roots


def _plausible_dummy_weights():
    """Fill dummy floats and packed bytes with 0x3C: finite and positive in fp32,
    bf16, fp16 and fp8, so quantization checks on the dummy build pass."""
    try:
        from vllm.model_executor.model_loader import dummy_loader
    except ImportError:
        return None
    orig = dummy_loader.initialize_single_dummy_weight

    def fill(param, *args, **kwargs):
        plausible = param.is_floating_point() or param.dtype == torch.uint8
        if plausible and param.is_contiguous():
            with torch.no_grad():
                param.reshape(-1).view(torch.uint8).fill_(0x3C)
        else:
            orig(param, *args, **kwargs)

    dummy_loader.initialize_single_dummy_weight = fill
    return lambda: setattr(dummy_loader, "initialize_single_dummy_weight", orig)


# Output structure of skip-listed calls during a save, written to the header.
_recorded: dict[str, list] = {}


def _spec(x):
    if isinstance(x, torch.Tensor):
        return {"t": [list(x.shape), str(x.dtype), str(x.device)]}
    if isinstance(x, (list, tuple)):
        return {"seq": [_spec(v) for v in x], "tuple": isinstance(x, tuple)}
    if isinstance(x, dict):
        return {"map": {k: _spec(v) for k, v in x.items()}}
    raise TypeError(type(x))


def _empty(spec):
    if "t" in spec:
        shape, dtype, device = spec["t"]
        return torch.empty(shape, dtype=getattr(torch, dtype[6:]), device=device)
    if "seq" in spec:
        out = [_empty(v) for v in spec["seq"]]
        return tuple(out) if spec["tuple"] else out
    return {k: _empty(v) for k, v in spec["map"].items()}


def _shapes(args) -> list:
    return [list(a.shape) for a in args if isinstance(a, torch.Tensor)]


def _patch_skip_funcs(replay: dict | None):
    """Record output structure of listed functions (save) or replay empty outputs
    with that structure (restore), falling back when input shapes differ."""
    import importlib

    names = [n for n in envs.VLLM_WEIGHT_SNAPSHOT_SKIP_FUNCS.split(",") if n]
    undo = []
    for name in names:
        mod_name, fn_name = name.split(":")
        try:
            mod = importlib.import_module(mod_name)
            orig = getattr(mod, fn_name)
        except (ImportError, AttributeError):
            continue
        calls = list((replay or {}).get(name, []))
        _recorded[name] = []

        def wrapper(*args, _o=orig, _n=name, _c=calls, **kwargs):
            if replay is not None and _c and _c[0]["in"] == _shapes(args):
                return _empty(_c.pop(0)["out"])
            out = _o(*args, **kwargs)
            with contextlib.suppress(TypeError):
                _recorded[_n].append({"in": _shapes(args), "out": _spec(out)})
            return out

        setattr(mod, fn_name, wrapper)
        undo.append(lambda m=mod, f=fn_name, o=orig: setattr(m, f, o))
    return lambda: [u() for u in undo]


_restoring = False


def is_restoring() -> bool:
    """True while a restore builds the model with dummy weights. Model code that
    validates checkpoint coverage in its weight loader should skip that check."""
    return _restoring


def load_model(model_runner, path: Path, load=None) -> None:
    """Load the model through the snapshot at `path`.

    If it exists, build the model with dummy weights and restore the saved state
    into it; otherwise load normally and save the post-processed state."""
    global _restoring
    restore_ = path.exists()
    replay = None
    if restore_:
        fd = os.open(path, os.O_RDONLY)
        try:
            replay = _read_header(fd)[0].get("skipped_funcs", {})
        finally:
            os.close(fd)
    undo = [_patch_skip_funcs(replay)]
    if restore_:
        undo.append(_plausible_dummy_weights())
    _restoring = restore_
    try:
        (load or model_runner.load_model)(load_dummy_weights=restore_)
    finally:
        _restoring = False
        for u in undo:
            if u is not None:
                u()
    roots = _roots(model_runner)
    (restore if restore_ else save)(roots, path)
