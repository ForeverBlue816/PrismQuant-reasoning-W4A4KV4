"""Triton kernels of the packed PrismQuant decoding engine (scripts/fr_engine.py).

Rows. A pass handles B sequences with N new positions each. Row r = b * N + n is the token at absolute position
c + n of sequence b, where c tokens are already committed; it sees the c + n + 1 positions up to itself.

Sums over tokens and channels in the attention are written as tl.dot with an explicit accumulator: tl.sum may associate
differently when the tile has more rows.

One rule for all kernels: the arithmetic of a row does not depend on how many rows are computed with it. Kernels that
handle one row per program satisfy it by construction. The projections add integer products, exact in fp32. The
attention is cut into chunks at absolute positions; scripts/fr_check.py tests its bits.

Physical formats
  W    4-bit codes, two per byte (byte j holds columns j and 64 + j of a group of 128), fp32 scale and uint8 zero per group
  A    asymmetric 4-bit codes per row and group of 128 with fp16 scale and offset (codes sit in fp32 registers and a
       small fp32 buffer between two kernels; the buffer is 10 to 40 KB per row)
  K    pages of 32 tokens, 4-bit, one fp16 scale and offset per channel and page; V: 4-bit, one fp16 pair per token and head
  ring the newest 128 positions of K and V in fp32 (at most 66 of them are read)
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

RING = 128


@triton.jit
def _quantize(x):
    """x [R, 128]: codes 0..15 as fp32, scale and offset as fp32 values that fit in fp16 (experiment.dynamic_asym_int4)."""
    lo = tl.min(x, axis=1)
    hi = tl.max(x, axis=1)
    raw = (hi - lo) * (1.0 / 15.0)
    s16 = tl.where(raw > 0.0, raw, 1.0).to(tl.float16)
    s = s16.to(tl.float32)
    s = tl.where(s > 0.0, s, 1.0)
    z = lo.to(tl.float16).to(tl.float32)
    q = libdevice.rint(tl.math.div_rn(x - z[:, None], s[:, None]))
    q = tl.minimum(tl.maximum(q, 0.0), 15.0)
    return q, s, z


@triton.jit
def norm_quant_kernel(H, A, AS, XS, XZ, G: tl.constexpr, NORM: tl.constexpr):
    """RMSNorm (affine weight already in the consumers) and A4 for one row; H [rows, G * 128]."""
    r = tl.program_id(0)
    D = G * 128
    H += r * D
    inv = tl.full((1, 1), 1.0, tl.float32)
    if NORM:
        lanes = tl.arange(0, 512)
        ss = tl.zeros((1, 1), tl.float32)
        for c in range(0, D, 512):
            h = tl.load(H + c + lanes[None, :])
            ss += tl.sum(h * h, axis=1, keep_dims=True)
        inv = tl.math.div_rn(1.0, tl.math.sqrt_rn(ss / D + 1e-6))
    lane = tl.arange(0, 128)
    four = tl.arange(0, 4)
    for g in range(0, G, 4):
        groups = g + four
        x = tl.load(H + groups[:, None] * 128 + lane[None, :]) * inv
        q, s, z = _quantize(x)
        tl.store(A + (r * G + groups[:, None]) * 128 + lane[None, :], q)
        tl.store(AS + r * G + groups, tl.sum(q, axis=1))
        tl.store(XS + r * G + groups, s)
        tl.store(XZ + r * G + groups, z)


@triton.jit
def project_kernel(W, S, Z, A, AS, XS, XZ, R, Y, O: tl.constexpr, G: tl.constexpr, ROWS: tl.constexpr,
                   BO: tl.constexpr, RESIDUAL: tl.constexpr):
    """y = w x for W4 codes and A4 codes. Each weight byte is read once for all rows; sums of products are exact integers."""
    out = tl.program_id(0) * BO + tl.arange(0, BO)
    col = tl.arange(0, 64)
    row = tl.arange(0, ROWS)
    acc = tl.zeros((BO, ROWS), tl.float32)
    for g in range(0, G):
        b = tl.load(W + (out[:, None] * G + g) * 64 + col[None, :])
        lo = (b & 15).to(tl.float32)
        hi = (b >> 4).to(tl.float32)
        s = tl.load(S + out * G + g)
        z = tl.load(Z + out * G + g).to(tl.float32)
        alo = tl.load(A + (row[None, :] * G + g) * 128 + col[:, None])
        ahi = tl.load(A + (row[None, :] * G + g) * 128 + 64 + col[:, None])
        asum = tl.load(AS + row * G + g)
        xs = tl.load(XS + row * G + g)
        xz = tl.load(XZ + row * G + g)
        d = tl.dot(lo, alo, input_precision="ieee")
        d = tl.dot(hi, ahi, d, input_precision="ieee")
        d = d - z[:, None] * asum[None, :]
        w = tl.sum(lo + hi, axis=1) - 128.0 * z
        acc += s[:, None] * (xs[None, :] * d + xz[None, :] * w[:, None])
    if RESIDUAL:
        acc += tl.load(R + row[None, :] * O + out[:, None])
    tl.store(Y + row[None, :] * O + out[:, None], acc)


@triton.jit
def dense_kernel(M, X, R, Y, O: tl.constexpr, I: tl.constexpr, ROWS: tl.constexpr, BO: tl.constexpr, BI: tl.constexpr,
                 RESIDUAL: tl.constexpr):
    """y[r, o] = sum_i M[o, i] x[r, i]; M in bf16 or fp32, fp32 products and sums."""
    out = tl.program_id(0) * BO + tl.arange(0, BO)
    col = tl.arange(0, BI)
    row = tl.arange(0, ROWS)
    acc = tl.zeros((BO, ROWS), tl.float32)
    for c in range(0, I, BI):
        m = tl.load(M + out[:, None] * I + c + col[None, :]).to(tl.float32)
        x = tl.load(X + row[None, :] * I + c + col[:, None])
        acc = tl.dot(m, x, acc, input_precision="ieee")
    if RESIDUAL:
        acc += tl.load(R + row[None, :] * O + out[:, None])
    tl.store(Y + row[None, :] * O + out[:, None], acc)


@triton.jit
def qk_kernel(Y, W, COS, SIN, C, Q, KR, N: tl.constexpr, QH: tl.constexpr, KH: tl.constexpr, YD: tl.constexpr):
    """q_norm / k_norm and rotary embedding of one head; q goes to Q, k to the ring."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    lane = tl.arange(0, 64)
    src = Y + r * YD + h * 128
    a = tl.load(src + lane)
    b = tl.load(src + 64 + lane)
    var = (tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)) / 128.0
    inv = tl.math.div_rn(1.0, tl.math.sqrt_rn(var + 1e-6))
    w = W
    if h >= QH:
        w = W + 128
    a = tl.load(w + lane) * (a * inv)
    b = tl.load(w + 64 + lane) * (b * inv)
    cos = tl.load(COS + r * 64 + lane)
    sin = tl.load(SIN + r * 64 + lane)
    x = a * cos - b * sin
    y = b * cos + a * sin
    if h < QH:
        dst = Q + (r * QH + h) * 128
    else:
        seq = r // N
        pos = tl.load(C + seq) + r % N
        dst = KR + ((seq * KH + h - QH) * 128 + pos % 128) * 128
    tl.store(dst + lane, x)
    tl.store(dst + 64 + lane, y)


@triton.jit
def v_kernel(Y, R2, C, VR, VC, VS, N: tl.constexpr, KH: tl.constexpr, YD: tl.constexpr, YO: tl.constexpr, T: tl.constexpr):
    """Online R2 of one value vector; full precision to the ring, INT4 codes to the packed store."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    one = tl.arange(0, 1)
    lane = tl.arange(0, 128)
    x = tl.load(Y + r * YD + YO + h * 128 + one[:, None] + lane[None, :])
    m = tl.load(R2 + lane[:, None] * 128 + lane[None, :])
    v = tl.dot(x, m, input_precision="ieee")
    seq = r // N
    pos = tl.load(C + seq) + r % N
    tl.store(VR + ((seq * KH + h) * 128 + pos % 128) * 128 + one[:, None] + lane[None, :], v)
    q, s, z = _quantize(v)
    slot = (seq * KH + h) * T + pos
    pair = tl.reshape(q.to(tl.uint8), (2, 64))
    half = tl.arange(0, 64)
    weight = tl.arange(0, 2)[:, None] * 15 + 1
    packed = tl.sum(pair.to(tl.int32) * weight, axis=0).to(tl.uint8)
    tl.store(VC + slot * 64 + half, packed)
    tl.store(VS + slot * 2 + one, s.to(tl.float16))
    tl.store(VS + slot * 2 + 1 + one, z.to(tl.float16))


@triton.jit
def k_page_kernel(C, KR, KC, KS, N: tl.constexpr, KH: tl.constexpr, T: tl.constexpr):
    """Quantize the newest page that is complete for the last row of the pass. Idempotent; a page built on a rejected
    draft is built again before any committed row can see it."""
    seq = tl.program_id(0)
    h = tl.program_id(1)
    page = (tl.load(C + seq) + N - 1) // 32 - 1
    if page >= 0:
        tok = tl.arange(0, 32)
        lane = tl.arange(0, 128)
        x = tl.load(KR + ((seq * KH + h) * 128 + (page * 32 + tok[:, None]) % 128) * 128 + lane[None, :])
        lo = tl.min(x, axis=0)
        hi = tl.max(x, axis=0)
        raw = (hi - lo) * (1.0 / 15.0)
        s16 = tl.where(raw > 0.0, raw, 1.0).to(tl.float16)
        s = s16.to(tl.float32)
        s = tl.where(s > 0.0, s, 1.0)
        z = lo.to(tl.float16).to(tl.float32)
        q = libdevice.rint(tl.math.div_rn(x - z[None, :], s[None, :]))
        q = tl.minimum(tl.maximum(q, 0.0), 15.0)
        pair = tl.reshape(q.to(tl.uint8).to(tl.int32), (32, 2, 64))
        weight = tl.arange(0, 2)[None, :, None] * 15 + 1
        packed = tl.sum(pair * weight, axis=1).to(tl.uint8)
        half = tl.arange(0, 64)
        base = (seq * KH + h) * (T // 32) + page
        tl.store(KC + (base * 32 + tok[:, None]) * 64 + half[None, :], packed)
        tl.store(KS + base * 256 + lane, s.to(tl.float16))
        tl.store(KS + base * 256 + 128 + lane, z.to(tl.float16))


@triton.jit
def _unpack(b):
    """[32, 64] bytes to [32, 128] codes: low nibbles are lanes 0..63, high nibbles lanes 64..127."""
    v = b.to(tl.int32)
    shift = tl.arange(0, 2)[None, :, None] * 4
    return tl.reshape((v[:, None, :] >> shift) & 15, (32, 128)).to(tl.float32)


@triton.jit
def attention_kernel(Q, KC, KS, VC, VS, KR, VR, C, M, SW, ACC, N: tl.constexpr, F: tl.constexpr, QH: tl.constexpr,
                     KH: tl.constexpr, T: tl.constexpr, PC: tl.constexpr, CH: tl.constexpr, SCALE: tl.constexpr):
    """Partial attention of one key/value head over PC pages, for the N rows of a sequence and their F query heads.

    The packed history is read once for all of them. Pages from `common` on (at most 66 positions in a four-row pass) are
    not quantized for every row: there the ring is read too and each row takes the form its own length prescribes, K
    quantized below 32 * ((c + n) // 32), V below c + n + 1 - 32. One loop body for both cases keeps the bits equal."""
    chunk = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.program_id(2)
    c = tl.load(C + seq)
    pages = (c + N + 31) // 32
    first = chunk * PC
    NQ: tl.constexpr = N * F
    qi = tl.arange(0, NQ)
    n = qi // F
    f = qi % F
    lane = tl.arange(0, 128)
    half = tl.arange(0, 64)
    tok = tl.arange(0, 32)
    if first < pages:
        q = tl.load(Q + ((seq * N + n[:, None]) * QH + h * F + f[:, None]) * 128 + lane[None, :])
        m = tl.full((NQ,), -1.0e30, tl.float32)
        sw = tl.zeros((NQ, 1), tl.float32)
        ones = tl.full((32, 1), 1.0, tl.float32)
        acc = tl.zeros((NQ, 128), tl.float32)
        common = tl.maximum(c - 31, 0) // 32
        length = c + n + 1
        kq = (c + n) // 32 * 32
        vq = length - 32
        for p in range(first, tl.minimum(first + PC, pages)):
            t = p * 32 + tok
            kb = (seq * KH + h) * (T // 32) + p
            k = _unpack(tl.load(KC + (kb * 32 + tok[:, None]) * 64 + half[None, :]))
            ks = tl.load(KS + kb * 256 + lane).to(tl.float32)
            kz = tl.load(KS + kb * 256 + 128 + lane).to(tl.float32)
            k = k * ks[None, :] + kz[None, :]
            vb = (seq * KH + h) * T + t
            v = _unpack(tl.load(VC + vb[:, None] * 64 + half[None, :]))
            vs = tl.load(VS + vb * 2).to(tl.float32)
            vz = tl.load(VS + vb * 2 + 1).to(tl.float32)
            v = v * vs[:, None] + vz[:, None]
            ring = ((seq * KH + h) * 128 + t % 128) * 128
            e = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
            if p >= common:
                kf = tl.load(KR + ring[:, None] + lane[None, :])
                ef = tl.dot(q, tl.trans(kf), input_precision="ieee") * SCALE
                e = tl.where(t[None, :] < kq[:, None], e, ef)
                e = tl.where(t[None, :] < length[:, None], e, float("-inf"))
            top = tl.maximum(m, tl.max(e, axis=1))
            keep = tl.exp(m - top)
            w = tl.exp(e - top[:, None])
            sw = tl.dot(w, ones, sw * keep[:, None], input_precision="ieee")
            old = t[None, :] < vq[:, None]
            acc = tl.dot(tl.where(old, w, 0.0), v, acc * keep[:, None], input_precision="ieee")
            if p >= common:
                vf = tl.load(VR + ring[:, None] + lane[None, :])
                acc = tl.dot(tl.where(old, 0.0, w), vf, acc, input_precision="ieee")
            m = top
        slot = ((seq * KH + h) * NQ + qi) * CH + chunk
        tl.store(M + slot, m)
        tl.store(SW + slot[:, None], sw)
        tl.store(ACC + slot[:, None] * 128 + lane[None, :], acc)


@triton.jit
def merge_kernel(M, SW, ACC, C, A, AS, XS, XZ, N: tl.constexpr, F: tl.constexpr, QH: tl.constexpr, KH: tl.constexpr,
                 PC: tl.constexpr, CH: tl.constexpr):
    """Join the chunks of one query head; a head is one group of 128 of the o_proj input, so A4 happens here."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    seq = r // N
    n = r % N
    chunks = ((tl.load(C + seq) + N + 31) // 32 + PC - 1) // PC
    j = tl.arange(0, CH)
    lane = tl.arange(0, 128)
    slot = ((seq * KH + h // F) * (N * F) + n * F + h % F) * CH + j
    m = tl.load(M + slot, mask=j < chunks, other=-1.0e30)
    s = tl.load(SW + slot, mask=j < chunks, other=0.0)
    a = tl.load(ACC + slot[:, None] * 128 + lane[None, :], mask=j[:, None] < chunks, other=0.0)
    w = tl.exp(m - tl.max(m, axis=0))
    out = tl.math.div_rn(tl.sum(w[:, None] * a, axis=0), tl.sum(w * s, axis=0))
    q, sc, z = _quantize(out[None, :])
    one = tl.arange(0, 1)
    tl.store(A + (r * QH + h) * 128 + one[:, None] + lane[None, :], q)
    tl.store(AS + r * QH + h + one, tl.sum(q, axis=1))
    tl.store(XS + r * QH + h + one, sc)
    tl.store(XZ + r * QH + h + one, z)


@triton.jit
def gate_kernel(Y, W1, W2, X, U, G: tl.constexpr, SPLIT: tl.constexpr):
    """x = silu(gate) * up, and the rank projection x W of R4 over one split of SPLIT * 128 channels."""
    r = tl.program_id(0)
    p = tl.program_id(1)
    D = G * 128
    lane = tl.arange(0, 128)
    one = tl.arange(0, 1)
    r1 = tl.arange(0, 64)
    r2 = tl.arange(0, 16)
    u1 = tl.zeros((1, 64), tl.float32)
    u2 = tl.zeros((1, 16), tl.float32)
    for k in range(0, SPLIT):
        c = (p * SPLIT + k) * 128 + lane
        g = tl.load(Y + r * 2 * D + one[:, None] + c[None, :])
        v = tl.load(Y + r * 2 * D + D + one[:, None] + c[None, :])
        x = tl.math.div_rn(g, 1.0 + tl.exp(-g)) * v
        tl.store(X + r * D + one[:, None] + c[None, :], x)
        u1 = tl.dot(x, tl.load(W1 + c[:, None] * 64 + r1[None, :]), u1, input_precision="ieee")
        u2 = tl.dot(x, tl.load(W2 + c[:, None] * 16 + r2[None, :]), u2, input_precision="ieee")
    base = U + (r * (G // SPLIT) + p) * 80 + one[:, None]
    tl.store(base + r1[None, :], u1)
    tl.store(base + 64 + r2[None, :], u2)


@triton.jit
def r4_quant_kernel(X, U, SRC, SIGN, HAD, Y1, Y2, A, AS, XS, XZ, G: tl.constexpr, P: tl.constexpr):
    """One output group of the down_proj input: permutation, sign, Walsh-Hadamard 128, rank correction, A4."""
    r = tl.program_id(0)
    g = tl.program_id(1)
    lane = tl.arange(0, 128)
    one = tl.arange(0, 1)
    r1 = tl.arange(0, 64)
    r2 = tl.arange(0, 16)
    src = tl.load(SRC + g * 128 + lane)
    x = tl.load(X + r * G * 128 + src) * tl.load(SIGN + g * 128 + lane)
    u1 = tl.zeros((1, 64), tl.float32)
    u2 = tl.zeros((1, 16), tl.float32)
    for p in range(0, P):
        base = U + (r * P + p) * 80 + one[:, None]
        u1 += tl.load(base + r1[None, :])
        u2 += tl.load(base + 64 + r2[None, :])
    out = tl.dot(x[None, :], tl.load(HAD + lane[:, None] * 128 + lane[None, :]), input_precision="ieee")
    out -= tl.dot(u1, tl.load(Y1 + (g * 64 + r1[:, None]) * 128 + lane[None, :]), input_precision="ieee")
    out -= tl.dot(u2, tl.load(Y2 + (g * 16 + r2[:, None]) * 128 + lane[None, :]), input_precision="ieee")
    q, s, z = _quantize(out)
    tl.store(A + (r * G + g) * 128 + one[:, None] + lane[None, :], q)
    tl.store(AS + r * G + g + one, tl.sum(q, axis=1))
    tl.store(XS + r * G + g + one, s)
    tl.store(XZ + r * G + g + one, z)


@triton.jit
def norm_kernel(H, O, D: tl.constexpr):
    """RMSNorm without weight of one row (final norm; its weight multiplies the un-rotated state)."""
    r = tl.program_id(0)
    lanes = tl.arange(0, 512)
    ss = tl.zeros((1,), tl.float32)
    for c in range(0, D, 512):
        h = tl.load(H + r * D + c + lanes[None, :])
        ss += tl.sum(h * h, axis=1)
    inv = tl.math.div_rn(1.0, tl.math.sqrt_rn(ss / D + 1e-6))
    for c in range(0, D, 512):
        tl.store(O + r * D + c + lanes, tl.load(H + r * D + c + lanes) * inv)


# ------------------------------------------------ the unquantized model on the same loop (BF16 weights and history) ----

@triton.jit
def norm_weight_kernel(H, W, O, D: tl.constexpr):
    """RMSNorm with its weight, one row."""
    r = tl.program_id(0)
    lanes = tl.arange(0, 512)
    ss = tl.zeros((1,), tl.float32)
    for c in range(0, D, 512):
        h = tl.load(H + r * D + c + lanes[None, :])
        ss += tl.sum(h * h, axis=1)
    inv = tl.math.div_rn(1.0, tl.math.sqrt_rn(ss / D + 1e-6))
    for c in range(0, D, 512):
        tl.store(O + r * D + c + lanes, tl.load(H + r * D + c + lanes) * inv * tl.load(W + c + lanes))


@triton.jit
def qkv16_kernel(Y, W, COS, SIN, C, Q, KS, VS, N: tl.constexpr, QH: tl.constexpr, KH: tl.constexpr, YD: tl.constexpr, T: tl.constexpr):
    """Head norms and rotary embedding; keys and values go to the BF16 history."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    lane = tl.arange(0, 64)
    src = Y + r * YD + h * 128
    a = tl.load(src + lane)
    b = tl.load(src + 64 + lane)
    seq = r // N
    pos = tl.load(C + seq) + r % N
    if h >= QH + KH:
        dst = VS + ((seq * KH + h - QH - KH) * T + pos) * 128
        tl.store(dst + lane, a.to(tl.bfloat16))
        tl.store(dst + 64 + lane, b.to(tl.bfloat16))
    else:
        var = (tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)) / 128.0
        inv = tl.math.div_rn(1.0, tl.math.sqrt_rn(var + 1e-6))
        w = W
        if h >= QH:
            w = W + 128
        a = tl.load(w + lane) * (a * inv)
        b = tl.load(w + 64 + lane) * (b * inv)
        cos = tl.load(COS + r * 64 + lane)
        sin = tl.load(SIN + r * 64 + lane)
        x = a * cos - b * sin
        y = b * cos + a * sin
        if h < QH:
            dst = Q + (r * QH + h) * 128
            tl.store(dst + lane, x)
            tl.store(dst + 64 + lane, y)
        else:
            dst = KS + ((seq * KH + h - QH) * T + pos) * 128
            tl.store(dst + lane, x.to(tl.bfloat16))
            tl.store(dst + 64 + lane, y.to(tl.bfloat16))


@triton.jit
def attention16_kernel(Q, KS, VS, C, M, SW, ACC, N: tl.constexpr, F: tl.constexpr, QH: tl.constexpr, KH: tl.constexpr,
                       T: tl.constexpr, PC: tl.constexpr, CH: tl.constexpr, SCALE: tl.constexpr):
    """attention_kernel for a BF16 history: one read for all rows and query heads."""
    chunk = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.program_id(2)
    c = tl.load(C + seq)
    pages = (c + N + 31) // 32
    first = chunk * PC
    NQ: tl.constexpr = N * F
    qi = tl.arange(0, NQ)
    n = qi // F
    lane = tl.arange(0, 128)
    tok = tl.arange(0, 32)
    if first < pages:
        q = tl.load(Q + ((seq * N + n[:, None]) * QH + h * F + (qi % F)[:, None]) * 128 + lane[None, :])
        m = tl.full((NQ,), -1.0e30, tl.float32)
        sw = tl.zeros((NQ, 1), tl.float32)
        ones = tl.full((32, 1), 1.0, tl.float32)
        acc = tl.zeros((NQ, 128), tl.float32)
        length = c + n + 1
        for p in range(first, tl.minimum(first + PC, pages)):
            t = p * 32 + tok
            slot = (seq * KH + h) * T + t
            k = tl.load(KS + slot[:, None] * 128 + lane[None, :]).to(tl.float32)
            v = tl.load(VS + slot[:, None] * 128 + lane[None, :]).to(tl.float32)
            e = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
            e = tl.where(t[None, :] < length[:, None], e, float("-inf"))
            top = tl.maximum(m, tl.max(e, axis=1))
            keep = tl.exp(m - top)
            w = tl.exp(e - top[:, None])
            sw = tl.dot(w, ones, sw * keep[:, None], input_precision="ieee")
            acc = tl.dot(w, v, acc * keep[:, None], input_precision="ieee")
            m = top
        out = ((seq * KH + h) * NQ + qi) * CH + chunk
        tl.store(M + out, m)
        tl.store(SW + out[:, None], sw)
        tl.store(ACC + out[:, None] * 128 + lane[None, :], acc)


@triton.jit
def merge16_kernel(M, SW, ACC, C, O, N: tl.constexpr, F: tl.constexpr, QH: tl.constexpr, KH: tl.constexpr, PC: tl.constexpr, CH: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    seq = r // N
    chunks = ((tl.load(C + seq) + N + 31) // 32 + PC - 1) // PC
    j = tl.arange(0, CH)
    lane = tl.arange(0, 128)
    slot = ((seq * KH + h // F) * (N * F) + r % N * F + h % F) * CH + j
    m = tl.load(M + slot, mask=j < chunks, other=-1.0e30)
    s = tl.load(SW + slot, mask=j < chunks, other=0.0)
    a = tl.load(ACC + slot[:, None] * 128 + lane[None, :], mask=j[:, None] < chunks, other=0.0)
    w = tl.exp(m - tl.max(m, axis=0))
    tl.store(O + (r * QH + h) * 128 + lane, tl.math.div_rn(tl.sum(w[:, None] * a, axis=0), tl.sum(w * s, axis=0)))


@triton.jit
def act_kernel(Y, X, D: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * 256 + tl.arange(0, 256)
    g = tl.load(Y + r * 2 * D + c)
    tl.store(X + r * D + c, tl.math.div_rn(g, 1.0 + tl.exp(-g)) * tl.load(Y + r * 2 * D + D + c))
