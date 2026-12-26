"""Experimental FLIC y stream headers and per-slice range coding."""
from dataclasses import dataclass
import struct
from time import perf_counter

import numpy as np
import torch


# Mode indices are stored on the wire; append new formats after existing ones.
THREE_LEVEL_MODES = ("skip3", "skip3_local")
FIXED_FIRSTMISS_MODES = ("firstmiss16_local", "firstmiss16_zero_local", "firstmiss16_q85_local")
FIRSTMISS_MODES = (*FIXED_FIRSTMISS_MODES, "adaptive16_local")
MODES = ("batch", "skip", "skip_local", *THREE_LEVEL_MODES, *FIRSTMISS_MODES)
PARENT = 1024
CHILD = 256
LEAF = 64


@dataclass
class Plan:
    low: int
    high: int
    shape: tuple
    indices: object  # Active HWC scan positions, or None for the dense mode

    @property
    def active_count(self):
        return int(np.prod(self.shape)) if self.indices is None else len(self.indices)


def _signed_varint(n):
    v = 2 * n if n >= 0 else -2 * n - 1
    encoded = bytearray()
    while v >= 128:
        encoded.append((v & 127) | 128)
        v >>= 7
    encoded.append(v)
    return encoded


def _read_bound(header, pos):
    value = 0
    for shift in range(0, 35, 7):
        if pos == len(header):
            raise ValueError("Truncated symbol bound")
        octet = header[pos]
        pos += 1
        value |= (octet & 127) << shift
        if octet < 128:
            sign = -1 if value & 1 else 1
            return sign * ((value + 1) // 2), pos
    raise ValueError("Symbol bound is too large")


def _slice_shape(shape, num_slices):
    if len(shape) == 4 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) != 3 or min(shape) < 1 or shape[0] % num_slices:
        raise ValueError("Single-image CHW shape must split evenly along channels")
    return (shape[0] // num_slices, shape[1], shape[2])


def prepare_header(y_hat, mode, num_slices=5):
    """Serialize all y-specific information required by the decoder."""
    shape = _slice_shape(y_hat.shape, num_slices)
    if isinstance(y_hat, torch.Tensor):
        y_hat = y_hat.detach().cpu().numpy()
    slices = np.asarray(y_hat).reshape(num_slices, *shape)
    header = bytearray([MODES.index(mode)])
    if mode.endswith("_local"):
        for values in slices:
            header.extend(_signed_varint(int(values.min())))
            header.extend(_signed_varint(int(values.max())))
    else:
        absmax = max(1, -int(slices.min()), int(slices.max()))
        header.extend(struct.pack("<I", absmax))
    if mode != "batch":
        flags = []
        for values in slices:
            values = values.reshape(-1)
            nonzero = values != 0
            live = np.logical_or.reduceat(nonzero, np.arange(0, values.size, CHILD))
            for i in range(0, len(live), PARENT // CHILD):
                children = live[i:i + PARENT // CHILD]
                present = children.any()
                flags.append(present)
                if present:
                    flags.extend(children)
            # Each slice stores its parent/child flags first, then leaf flags
            # in CHW order for the children marked live in that slice.
            if mode in THREE_LEVEL_MODES:
                leaves = np.logical_or.reduceat(nonzero, np.arange(0, values.size, LEAF))
                signaled = np.repeat(live, CHILD // LEAF)[:len(leaves)]
                flags.extend(leaves[signaled])
        header.extend(np.packbits(flags, bitorder="little").tobytes())
    return bytes(header)


def parse_header(header, shape, mode=None, num_slices=5):
    """Reconstruct the HWC active symbol order using transmitted bytes only."""
    slice_shape = _slice_shape(shape, num_slices)
    if not header or header[0] >= len(MODES):
        raise ValueError("Unknown y coding mode")
    stored_mode = MODES[header[0]]
    if mode is not None and mode != stored_mode:
        raise ValueError("Unexpected y coding mode")
    if stored_mode.endswith("_local"):
        pos, ranges = 1, []
        for _ in range(num_slices):
            low, pos = _read_bound(header, pos)
            high, pos = _read_bound(header, pos)
            if low > high:
                raise ValueError("Reversed bounds")
            ranges.append((low, high))
    else:
        pos = 5
        if len(header) < pos:
            raise ValueError("Truncated global bound")
        absmax, = struct.unpack_from("<I", header, 1)
        ranges = [(-absmax, absmax)] * num_slices
    if stored_mode == "batch":
        if len(header) != pos:
            raise ValueError("Extra bytes after global bound")
        return [Plan(low, high, slice_shape, None) for low, high in ranges]
    flags = np.unpackbits(np.frombuffer(header[pos:], dtype=np.uint8), bitorder="little")
    size = int(np.prod(slice_shape))
    cursor, plans = 0, []
    for low, high in ranges:
        active = np.zeros((size + CHILD - 1) // CHILD, dtype=np.bool_)
        for i in range(0, len(active), PARENT // CHILD):
            if cursor >= len(flags):
                raise ValueError("Truncated block mask")
            present = flags[cursor]
            cursor += 1
            if present:
                children = min(PARENT // CHILD, len(active) - i)
                if cursor + children > len(flags):
                    raise ValueError("Truncated child mask")
                active[i:i + children] = flags[cursor:cursor + children]
                cursor += children
        block_size = CHILD
        if stored_mode in THREE_LEVEL_MODES:
            block_size = LEAF
            num_leaves = (size + LEAF - 1) // LEAF
            signaled = np.repeat(active, CHILD // LEAF)[:num_leaves]
            end = cursor + int(signaled.sum())
            if end > len(flags):
                raise ValueError("Truncated leaf mask")
            leaves = np.zeros(num_leaves, dtype=np.bool_)
            leaves[signaled] = flags[cursor:end]
            child_live = np.logical_or.reduceat(leaves, np.arange(0, num_leaves, CHILD // LEAF))
            if not np.array_equal(child_live, active):
                raise ValueError("Active child has no active leaf")
            cursor = end
            active = leaves
        mask_chw = np.repeat(active, block_size)[:size].reshape(slice_shape)
        positions = np.flatnonzero(mask_chw.transpose(1, 2, 0).ravel())
        plans.append(Plan(low, high, slice_shape, positions))
    if len(flags) - cursor >= 8 or flags[cursor:].any():
        raise ValueError("Invalid trailing mask bits")
    return plans


def _scan(x):
    return x[0].permute(1, 2, 0).reshape(-1)


def _rows(net, mu, scale, plan):
    """Vectorize Gaussian PMFs, retaining the original shifted coordinates."""
    means, scales = _scan(mu), _scan(scale)
    if plan.indices is not None:
        idx = torch.as_tensor(plan.indices, device=mu.device)
        means = means.index_select(0, idx)
        scales = scales.index_select(0, idx)
    width = plan.high - plan.low + 1
    samples = torch.arange(width, dtype=torch.int64, device=mu.device)
    chunk = min(2048, max(1, 524288 // width))
    for start in range(0, means.numel(), chunk):
        end = min(start + chunk, means.numel())
        shifted = means[start:end, None] + (-plan.low)
        pmf = net._likelihood(samples, scales[start:end, None], means=shifted)
        # The legacy 1e-9 floor is superseded by the subsequent 1 / 65536 floor.
        pmf = np.clip(pmf.detach().cpu().numpy(), 1.0 / 65536, 1.0)
        counts = np.round(pmf / np.sum(pmf, axis=1, keepdims=True) * 65536)
        cdf = np.empty((len(pmf), width + 1), dtype=np.int32)
        cdf[:, 0] = 0
        np.cumsum(counts, axis=1, dtype=np.int32, out=cdf[:, 1:])
        yield start, end, cdf


def _run_rows(net, mu, scale, plan, code):
    start_time = perf_counter()
    range_time = 0.0
    for start, end, rows in _rows(net, mu, scale, plan):
        t = perf_counter()
        code(start, end, rows)
        range_time += perf_counter() - t
    return {"cdf_s": perf_counter() - start_time - range_time, "range_s": range_time}


def encode_slice(net, encoder, y_slice, mu, scale, plan):
    if not plan.active_count or plan.low == plan.high:
        return {"cdf_s": 0.0, "range_s": 0.0}
    start_time = perf_counter()
    values = _scan(y_slice).detach().cpu().numpy()
    if plan.indices is not None:
        values = values[plan.indices]
    native = hasattr(encoder, "encode_rows")
    if native:
        symbols = values.astype(np.int32) - plan.low
    else:
        symbols = (values.astype(np.int64) - plan.low).tolist()
    stage_time = perf_counter() - start_time

    def encode_rows(start, end, rows):
        if native:
            encoder.encode_rows(symbols[start:end], rows)
            return
        for value, row in zip(symbols[start:end], rows):
            encoder.encode([value], row.tolist())

    times = _run_rows(net, mu, scale, plan, encode_rows)
    times["range_s"] += stage_time
    return times


def decode_slice(net, decoder, mu, scale, plan):
    total = int(np.prod(plan.shape))
    count = plan.active_count
    values = np.empty(count, dtype=np.int32)
    times = {"cdf_s": 0.0, "range_s": 0.0}
    if count and plan.low != plan.high:
        def decode_rows(start, end, rows):
            if hasattr(decoder, "decode_rows"):
                decoder.decode_rows(values[start:end], rows)
            else:
                values[start:end] = [decoder.decode(1, row.tolist())[0] for row in rows]

        times = _run_rows(net, mu, scale, plan, decode_rows)
        values += plan.low
    else:
        values.fill(plan.low)
    start_time = perf_counter()
    if plan.indices is not None:
        dense = np.zeros(total, dtype=np.int32)
        dense[plan.indices] = values
        values = dense
    c, h, w = plan.shape
    y_cpu = torch.from_numpy(values.reshape(h, w, c).transpose(2, 0, 1).copy())
    y_hat = y_cpu.unsqueeze(0).to(device=mu.device, dtype=mu.dtype)
    times["range_s"] += perf_counter() - start_time
    return y_hat, times
