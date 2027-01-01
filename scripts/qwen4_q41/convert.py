#!/usr/bin/env python3
"""Qwen4 Q4_1 hybrid for quartz: from a mixed-type GGUF (bartowski's Q4_1), one file where
  - the routed experts (ffn_{gate,up,down}_exps) and the engram table (per_layer_token_embd)
    are Q4_1, byte for byte (a Q4_0 tensor among them becomes Q4_1 exactly: m = -8 d);
  - every other tensor has the type quartz's qwen4 engine reads (qwen4_hparams.h
    check_tensors): Q8_0 (dequantized from whatever the file has and requantized as
    llama.cpp does), BF16 / F16 / F32 kept.
The metadata section is copied verbatim. Reads and writes drop their pages from the
page cache as they go (a live quartz server stalls when the kernel compacts memory).
  python3 scripts/qwen4_q41/convert.py SRC.gguf DST.gguf      (needs numpy and llama.cpp's gguf package)"""
import os, re, struct, sys
import numpy as np
if os.environ.get('GGUF_PY'):   # a llama.cpp checkout's gguf-py, when the gguf package is not installed
    sys.path.insert(0, os.path.expanduser(os.environ['GGUF_PY']))
from gguf import quants, GGMLQuantizationType as T, GGML_QUANT_SIZES

F32, F16, Q4_0, Q4_1, Q8_0, BF16 = T.F32, T.F16, T.Q4_0, T.Q4_1, T.Q8_0, T.BF16
KEEP_Q41 = re.compile(r'(ffn_(gate|up|down)_exps\.weight|per_layer_token_embd\.weight)$')
KEEP_BF16 = re.compile(r'indexer\.(q|k)_proj\.weight$')


def target(name, ty):
    if KEEP_Q41.search(name):
        return Q4_1
    if KEEP_BF16.search(name):
        return BF16
    if ty in (F32, F16):
        return ty
    return Q8_0


def read_header(path):
    f = open(path, 'rb')
    def rd(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    def rs(): return f.read(rd('Q')).decode('utf-8')
    SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            et, n = rd('I'), rd('Q')
            return [rv(et) for _ in range(n)]
        return rd(SZ[t])
    assert f.read(4) == b'GGUF'
    ver, nt, nkv = rd('I'), rd('Q'), rd('Q')
    kv0 = f.tell()
    kv = {}
    for _ in range(nkv):
        k = rs(); kv[k] = rv(rd('I'))
    kv_raw = (kv0, f.tell())
    tensors = []
    for _ in range(nt):
        name = rs(); nd = rd('I'); sh = [rd('Q') for _ in range(nd)]; ty = T(rd('I')); off = rd('Q')
        tensors.append((name, sh, ty, off))
    align = kv.get('general.alignment', 32)
    data0 = (f.tell() + align - 1) // align * align
    return ver, nkv, kv_raw, tensors, align, data0


def nbytes(sh, ty):
    blk, tsz = GGML_QUANT_SIZES[ty]
    n = int(np.prod(sh))
    assert n % blk == 0
    return n // blk * tsz


def q40_to_q41(raw):
    b = raw.reshape(-1, 18)
    d = b[:, 0:2].copy().view(np.float16)
    m = (d.astype(np.float32) * -8.0).astype(np.float16)
    assert np.array_equal(m.astype(np.float32), d.astype(np.float32) * -8.0)   # exact
    out = np.empty((b.shape[0], 20), np.uint8)
    out[:, 0:2] = b[:, 0:2]
    out[:, 2:4] = m.view(np.uint8).reshape(-1, 2)
    out[:, 4:] = b[:, 2:]
    return out.reshape(-1)


def main(src, dst):
    ver, nkv, (k0, k1), tensors, align, data0 = read_header(src)
    fi = open(src, 'rb')
    fsz = os.fstat(fi.fileno()).st_size
    plan = []
    off = 0
    for name, sh, ty, so in tensors:
        tt = target(name, ty)
        if tt == ty and tt not in (Q4_1,) and not (ty == Q4_0 and tt == Q4_1):
            pass
        nb = nbytes(sh, tt)
        plan.append((name, sh, ty, so, tt, off, nb))
        off += (nb + align - 1) // align * align
        if data0 + so + nbytes(sh, ty) > fsz:
            sys.exit('%s: source data past the end of the file (download incomplete?)' % name)
    fo = open(dst + '.part', 'wb')
    fo.write(b'GGUF' + struct.pack('<IQQ', ver, len(plan), nkv))
    fi.seek(k0); fo.write(fi.read(k1 - k0))
    for name, sh, ty, so, tt, o, nb in plan:
        nm = name.encode()
        fo.write(struct.pack('<Q', len(nm)) + nm + struct.pack('<I', len(sh)))
        fo.write(struct.pack('<%dQ' % len(sh), *sh) + struct.pack('<IQ', int(tt), o))
    pad = (-fo.tell()) % align
    fo.write(b'\0' * pad)
    base = fo.tell()
    drop_every, since = 1 << 30, 0

    def drop():
        fo.flush(); os.fsync(fo.fileno())
        os.posix_fadvise(fo.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.posix_fadvise(fi.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    stats = {}
    for i, (name, sh, ty, so, tt, o, nb) in enumerate(plan):
        assert fo.tell() == base + o, name
        row = sh[0]                                          # elements per row
        nrows = int(np.prod(sh[1:])) if len(sh) > 1 else 1
        src_rb = nbytes([row], ty)
        # chunks of rows, about 256 MB of source
        step = max(1, (256 << 20) // max(src_rb, 1))
        fi.seek(data0 + so)
        for r0 in range(0, nrows, step):
            n = min(step, nrows - r0)
            raw = np.frombuffer(fi.read(src_rb * n), np.uint8)
            if tt == ty:
                out = raw
            elif ty == Q4_0 and tt == Q4_1:
                out = q40_to_q41(raw)
            elif tt == Q8_0:
                x = quants.dequantize(raw.reshape(n, src_rb), ty).astype(np.float32)
                out = quants.quantize(x, Q8_0).reshape(-1)
            else:
                sys.exit('%s: no conversion %s -> %s' % (name, ty.name, tt.name))
            fo.write(out.tobytes())
            since += len(out)
            if since >= drop_every:
                drop(); since = 0
        fo.write(b'\0' * ((-fo.tell()) % align))
        stats.setdefault((ty.name, tt.name), [0, 0])
        stats[(ty.name, tt.name)][0] += 1; stats[(ty.name, tt.name)][1] += nb
        print('%4d/%d %-40s %-5s -> %-5s %8.1f MB' % (i + 1, len(plan), name, ty.name, tt.name, nb / 1e6), flush=True)
    drop()
    fo.close()
    os.rename(dst + '.part', dst)
    for (a, b), (n, by) in sorted(stats.items()):
        print('%-5s -> %-5s %4d tensors %7.2f GB' % (a, b, n, by / 1e9))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
