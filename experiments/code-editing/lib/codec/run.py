"""Paired real-bitstream benchmark for the temporary FLIC sparsity experiment."""

import argparse
from collections import Counter
import csv
import hashlib
import importlib
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image
from range_coder import RangeDecoder, RangeEncoder

from coder import decode_slice, encode_slice, parse_header, prepare_header
from coder import FIRSTMISS_MODES, MODES as STREAM_MODES


# Magic, original H/W, hyperlatent H/W, y-header length, z-payload length.
# A y header already identifies the decoding method. The range stream ends at EOF.
FRAME = struct.Struct('>4s6I')
MODES = ('legacy', *STREAM_MODES)


def frame_pack(hw, zshape, header, z, y):
    return FRAME.pack(b'FLX1', *hw, *zshape, len(header), len(z)) + header + z + y


def frame_unpack(frame):
    magic, h, w, zh, zw, nhead, nz = FRAME.unpack_from(frame)
    start = FRAME.size
    if magic != b'FLX1' or nhead + nz + start > len(frame):
        raise ValueError('Invalid experimental FLIC frame')
    return ((h, w), (zh, zw), frame[start:start+nhead],
            frame[start+nhead:start+nhead+nz], frame[start+nhead+nz:])


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensor_hash(tensor):
    return digest(tensor.detach().contiguous().cpu().numpy().tobytes())


def hyper_features(net, zhat):
    scales = net.h_scale_s(zhat)
    means = net.h_mean_s(zhat)
    return torch.cat((means, scales), dim=1)


def encode(net, x, hw, mode, scratch, *, native_range=False):
    if native_range:
        from native_range import BatchEncoder
        if mode in FIRSTMISS_MODES:
            raise ValueError('Batch range interface requires a CDF-row mode')
    start = now()
    y = net.g_a(x)
    enc_a = now()
    z = net.h_a(y)
    zshape = tuple(z.shape[-2:])
    zstrings = net.entropy_bottleneck.compress(z)
    zhat = net.entropy_bottleneck.decompress(zstrings, zshape)
    hyper = hyper_features(net, zhat)
    target = torch.round(y)
    means, scales, _ = net.tca(hyper, target)
    enc_model = now()
    header = prepare_header(target, mode, net.num_slices)
    plans = parse_header(header, target.shape, mode, net.num_slices)
    encoder = (BatchEncoder if native_range else RangeEncoder)(str(scratch))
    enc_cdf = enc_range = 0.0
    event_counts = Counter()
    chunks = zip(target.chunk(net.num_slices, 1), means.chunk(net.num_slices, 1),
                 scales.chunk(net.num_slices, 1), plans)
    for y_slice, mu, scale, plan in chunks:
        if mode in FIRSTMISS_MODES:
            from firstmiss import code_slice
            _, counts = code_slice(net, encoder, mu, scale, plan, y_slice, mode)
            event_counts.update(counts)
            continue
        times = encode_slice(net, encoder, y_slice, mu, scale, plan)
        enc_cdf += times['cdf_s']
        enc_range += times['range_s']
    encoder.close()
    frame = frame_pack(hw, zshape, header, zstrings[0], scratch.read_bytes())
    finish = now()
    stats = dict(enc_ms=(finish-start)*1000, enc_analysis_ms=(enc_a-start)*1000,
                 enc_entropy_network_and_z_ms=(enc_model-enc_a)*1000,
                 enc_y_and_frame_ms=(finish-enc_model)*1000,
                 enc_cdf_ms=enc_cdf*1000, enc_range_ms=enc_range*1000,
                 active=sum(plan.active_count for plan in plans), numel=target.numel())
    if mode in FIRSTMISS_MODES:
        stats.update(event_counts, enc_cdf_ms=None, enc_range_ms=None)
    return frame, target, stats


def decode(net, frame, mode, scratch, *, native_range=False, cache_context=False):
    if native_range:
        from native_range import BatchDecoder
        if mode in FIRSTMISS_MODES:
            raise ValueError('Batch range interface requires a CDF-row mode')
    start = now()
    hw, zshape, header, zbytes, ybytes = frame_unpack(frame)
    scratch.write_bytes(ybytes)
    before_hyper = now()
    zhat = net.entropy_bottleneck.decompress([zbytes], zshape)
    hyper = hyper_features(net, zhat)
    hyper_time = now() - before_hyper
    shape = (1, net.M, zshape[0]*4, zshape[1]*4)
    recovered = hyper.new_zeros(shape)
    correction = torch.zeros_like(recovered)
    plans = parse_header(header, shape, mode, net.num_slices)
    decoder = (BatchDecoder if native_range else RangeDecoder)(str(scratch))
    dec_cdf = dec_range = tca_s = 0.0
    for index, plan in enumerate(plans):
        start_tca = now()
        if cache_context:
            if index == 0:
                context = net.tca.prepare_decode_context(hyper)
            means, scales, lrps = net.tca(hyper, recovered, context)
        else:
            means, scales, lrps = net.tca(hyper, recovered)
        tca_s += now() - start_tca
        width = net.M // net.num_slices
        sl = slice(index*width, (index+1)*width)
        if mode in FIRSTMISS_MODES:
            from firstmiss import code_slice
            block, _ = code_slice(net, decoder, means[:, sl], scales[:, sl], plan, mode=mode)
        else:
            block, times = decode_slice(net, decoder, means[:, sl], scales[:, sl], plan)
            dec_cdf += times['cdf_s']
            dec_range += times['range_s']
        recovered[:, sl] = block
        correction[:, sl] = lrps[:, sl]
    del decoder
    before_synthesis = now()
    xhat = net.g_s(recovered + 0.5*torch.tanh(correction)).clamp_(0, 1)
    finish = now()
    return recovered, xhat, dict(dec_ms=(finish-start)*1000, dec_tca_ms=tca_s*1000,
                                 dec_pre_synthesis_ms=(before_synthesis-start)*1000,
                                 dec_y_and_frame_ms=(before_synthesis-start-hyper_time-tca_s)*1000,
                                 dec_synthesis_ms=(finish-before_synthesis)*1000,
                                 dec_cdf_ms=None if mode in FIRSTMISS_MODES else dec_cdf*1000,
                                 dec_range_ms=None if mode in FIRSTMISS_MODES else dec_range*1000)


def legacy(net, x, hw, scratch):
    # The reference API leaves range bytes in a file and side data in a dictionary.
    start = now()
    encoded = net.compress(x, str(scratch))
    finish_original = now()
    zshape = tuple(encoded['z_shape'])
    # The legacy global range header uses the same representation as mode 'batch'.
    # Its sole parameter is already supplied by the reference encoder.
    maxval = int(encoded['minmax'])
    header = prepare_header(torch.tensor([[[[-maxval, maxval]]]]), 'batch', 1)
    frame = frame_pack(hw, zshape, header, encoded['z_strings'][0], scratch.read_bytes())
    finish = now()
    dec_start = now()
    _, rzshape, rheader, rz, ry = frame_unpack(frame)
    plan = parse_header(rheader, (1, net.M, rzshape[0]*4, rzshape[1]*4), 'batch', net.num_slices)[0]
    scratch.write_bytes(ry)
    out = net.decompress([rz], plan.high, rzshape, str(scratch))['x_hat']
    dec_end = now()
    return frame, out, dict(enc_ms=(finish-start)*1000,
                            enc_original_api_ms=(finish_original-start)*1000,
                            dec_ms=(dec_end-dec_start)*1000, latent_exact=None)


def read_results(path):
    if not path.exists():
        return {}
    with path.open() as f:
        rows = [json.loads(x) for x in f if x.strip()]
    return {(r['dataset'], r['image'], r['mode']): r for r in rows}


def verify_record(row, prior):
    for other_mode in MODES:
        other = prior.get((row['dataset'], row['image'], other_mode))
        if not other:
            continue
        for field in ('x_sha256', 'z_sha256'):
            if row[field] != other[field]:
                raise ValueError(f"{field} differs: {row['dataset']}/{row['image']} {row['mode']} vs {other_mode}")
        if {row['mode'], other_mode} == {'legacy', 'batch'} and row['y_sha256'] != other['y_sha256']:
            raise ValueError('Batched CDF range bytes differ from serial original')


def run_one(net, x, hw, item, mode, tmp, out, prior):
    dataset, name = item['dataset'], item['image']
    scratch = tmp / 'range.y'
    if mode == 'legacy':
        frame, recon, stats = legacy(net, x, hw, scratch)
    else:
        frame, target, stats = encode(net, x, hw, mode, scratch)
        recovered, recon, decstats = decode(net, frame, mode, scratch)
        if not torch.equal(recovered, target):
            count = int((recovered != target).sum().item())
            raise ValueError(f'Latent mismatch at {count} positions on {dataset}/{name} {mode}')
        stats.update(decstats, latent_exact=True)
    _, _, header, zbytes, ybytes = frame_unpack(frame)
    h, w = hw
    row = dict(dataset=dataset, image=name, mode=mode, h=h, w=w, y_bytes=len(ybytes),
               z_bytes=len(zbytes), method_header_bytes=len(header), common_bytes=FRAME.size,
               total_bytes=len(frame), bpp=8*len(frame)/(h*w), y_sha256=digest(ybytes),
               z_sha256=digest(zbytes), x_sha256=tensor_hash(recon), **stats)
    if int(item['z_bytes']) != len(zbytes):
        raise ValueError(f'Historical z length differs on {dataset}/{name} {mode}')
    # Historical reference lengths are available for every paired source image.
    if mode in ('batch', 'legacy') and int(item['y_bytes']) != len(ybytes):
        raise ValueError(f"Historical y length differs on {dataset}/{name} {mode}: {item['y_bytes']} vs {len(ybytes)}")
    verify_record(row, prior)
    smoke = (dataset, name) == ('IRSTD-1K', '0.png')
    if smoke or mode == 'batch':
        dest = out / 'frames' / dataset
        dest.mkdir(exist_ok=True, parents=True)
        base = dest / f'{name}.{mode}'
        Path(str(base)+'.flx').write_bytes(frame)
        if smoke:
            Path(str(base)+'.y').write_bytes(ybytes)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--weights', type=Path, default=Path('finetune_flic/flic_best_lambda_0.018.pth.tar'))
    ap.add_argument('--variants', default='batch,skip,skip_local',
                    help='Comma-separated modes: ' + ', '.join(MODES))
    ap.add_argument('--only', help='Restrict to dataset/image, e.g. IRSTD-1K/0.png')
    args = ap.parse_args()
    variants = args.variants.split(',')
    if not variants or any(m not in MODES for m in variants) or len(set(variants)) != len(variants):
        ap.error('Invalid/duplicate --variants')
    sys.path.insert(0, str(args.work.resolve()))
    baseline = importlib.import_module('benchmark_sample')
    torch.set_num_threads(1)
    with (args.work/'sample30.csv').open(newline='') as f:
        items = list(csv.DictReader(f))
    if args.only:
        items = [r for r in items if r['dataset']+'/'+r['image'] == args.only]
    if not items:
        raise ValueError('No matching rows in reference CSV')
    args.out.mkdir(exist_ok=True, parents=True)
    logpath = args.out/'metrics.jsonl'
    prior = read_results(logpath)
    device = torch.device('cuda:0')
    net = baseline.load_model(args.weights, device)
    net.eval()
    warmed = False
    with tempfile.TemporaryDirectory(dir=args.out) as scratchdir, torch.inference_mode():
        for i, item in enumerate(items):
            dataset, name = item['dataset'], item['image']
            todo = [m for m in variants if (dataset, name, m) not in prior]
            if not todo:
                continue
            path = args.work/'images'/baseline.DATASETS[dataset]/name
            with Image.open(path) as image:
                hw = (image.height, image.width)
            x = baseline.load_image(path, device)
            if not warmed:
                _ = net(x)
                now()
                warmed = True
            for mode in todo:
                row = run_one(net, x, hw, item, mode, Path(scratchdir), args.out, prior)
                with logpath.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(row, separators=(',', ':'))+'\n')
                prior[dataset, name, mode] = row
                print(f"{i+1}/{len(items)} {dataset}/{name} {mode} y={row['y_bytes']} "
                      f"B total={row['total_bytes']} B enc={row['enc_ms']:.1f} "
                      f"dec={row['dec_ms']:.1f} ms", flush=True)


if __name__ == '__main__':
    main()
