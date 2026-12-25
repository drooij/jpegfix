#!/usr/bin/env python3
"""jpegfix - salvage a baseline JPEG whose image data is damaged in places.

  python3 jpegfix.py photo.jpg -o outdir

  python3 jpegfix.py photo.jpg -o outdir --reference good-photo-same-camera.jpg

Needs numpy and Pillow. The input file is only read, never changed.
How it works, and what it cannot do, is described in README.md.
"""
import argparse, io, json, math, os, struct, sys
import numpy as np
from PIL import Image

ZZ = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
      35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
DCT = np.array([[(math.sqrt(1/8) if u == 0 else 0.5) * math.cos((2*x+1)*u*math.pi/16)
                 for x in range(8)] for u in range(8)])


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- headers

def parse_headers(d):
    """Read tables up to the first scan. Returns a dict describing the frame."""
    if d[:2] != b'\xff\xd8':
        raise ValueError('the file does not start with a JPEG header')
    h = dict(q={}, dc={}, ac={}, dri=0)
    p = 2
    while p + 4 <= len(d):
        if d[p] != 0xFF:
            raise ValueError(f'damaged header at byte {p}')
        m = d[p+1]
        if m == 0xFF:
            p += 1
            continue
        L = struct.unpack('>H', d[p+2:p+4])[0]
        s = d[p+4:p+2+L]
        if m == 0xDB:
            while s:
                n = 128 if s[0] >> 4 else 64
                h['q'][s[0] & 15] = np.frombuffer(s[1:1+n], '>u2' if n == 128 else 'u1').astype(int)
                s = s[1+n:]
        elif m == 0xC4:
            while s:
                counts = s[1:17]
                n = sum(counts)
                h['ac' if s[0] >> 4 else 'dc'][s[0] & 15] = (bytes(counts), bytes(s[17:17+n]))
                s = s[17+n:]
        elif m in (0xC0, 0xC1):
            if s[0] != 8:
                raise Unsupported('only 8-bit JPEGs are handled')
            h['h'], h['w'] = struct.unpack('>HH', s[1:5])
            h['comps'] = [dict(id=s[6+3*i], H=s[7+3*i] >> 4, V=s[7+3*i] & 15, tq=s[8+3*i]) for i in range(s[5])]
        elif 0xC2 <= m <= 0xCF and m != 0xC8 and m != 0xCC:
            raise Unsupported('progressive, lossless and arithmetic JPEGs are not handled yet')
        elif m == 0xDD:
            h['dri'] = struct.unpack('>H', s[:2])[0]
        elif m == 0xDA:
            if 'comps' not in h or s[0] != len(h['comps']):
                raise ValueError('missing frame header or non-interleaved scan')
            for i, c in enumerate(h['comps']):
                c['td'], c['ta'] = s[2+2*i] >> 4, s[2+2*i] & 15
            h['scan'] = p + 2 + L
            break
        p += 2 + L
    if 'scan' not in h:
        raise ValueError('no start of image data found')
    if not h['w'] or not h['h'] or any(not 1 <= c[k] <= 4 for c in h['comps'] for k in 'HV') or any(
            c['tq'] not in h['q'] or h['q'][c['tq']].min() < 1 or c['td'] not in h['dc'] or c['ta'] not in h['ac'] for c in h['comps']) or any(
            not good_huffman(*t, k == 'ac') for k in ('dc', 'ac') for t in h[k].values()):
        raise ValueError('header parses but its contents are damaged')
    h.update(notes=[], scan_known=True, guess_layout=False, guess_q=False, rebuilt=False)
    snap_huffman(h, h['notes']); h['rebuilt'] = bool(h['notes'] or h['dri'])
    return finish(h)


# Tables printed in the JPEG standard (Annex K). Most cameras use these Huffman
# tables unchanged, so they can stand in when a file has lost its own.
STD_DC = [(bytes([0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0]), bytes(range(12))),
          (bytes([0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0]), bytes(range(12)))]
STD_AC = [(bytes([0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d]), bytes.fromhex(
    '01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a'
    '434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aa'
    'b2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa')),
          (bytes([0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,0x77]), bytes.fromhex(
    '0001020311040521310612415107617113223281081442 91a1b1c109233352f0156272d10a162434e125f11718191a262728292a35363738393a'.replace(' ', '') +
    '434445464748494a535455565758595a636465666768696a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aa'
    'b2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9fa'))]
STD_Q = [[16,11,12,14,12,10,16,14,13,14,18,17,16,19,24,40,26,24,22,22,24,49,35,37,29,40,58,51,61,60,57,51,
          56,55,64,72,92,78,64,68,87,69,55,56,80,109,81,87,95,98,103,104,103,62,77,113,121,112,100,120,92,101,103,99],
         [17,18,18,24,21,24,47,26,26,47,99,66,56,66]+[99]*50]


def finish(h):
    hm = max(c['H'] for c in h['comps']); vm = max(c['V'] for c in h['comps'])
    h['mcuw'], h['mcuh'] = 8*hm, 8*vm
    h['layout'] = [(ci, bx, by) for ci, c in enumerate(h['comps']) for by in range(c['V']) for bx in range(c['H'])]
    if h.get('w') and h.get('h'):
        h['mx'] = -(-h['w'] // h['mcuw']); h['my'] = -(-h['h'] // h['mcuh'])
    return h


def good_huffman(counts, syms, ac):
    code = 0
    for i, c in enumerate(counts):
        code = (code << 1) + c
        if code > 1 << (i+1): return False
    return len(syms) == sum(counts) > 0 and len(set(syms)) == len(syms) and (ac or max(syms) <= 11)


def snap_huffman(h, notes):
    """A table that differs from the standard one in a few bytes is a damaged copy."""
    for kind, std in (('dc', STD_DC), ('ac', STD_AC)):
        for i, (c, s) in list(h[kind].items()):
            if (c, s) in std: continue
            for t in std:
                a, b = c+s, t[0]+t[1]
                if a != b and len(a) == len(b) and sum(x == y for x, y in zip(a, b)) > (0.6 if len(a) < 40 else 0.8)*len(a):
                    h[kind][i] = t; notes.append(f'{kind.upper()} table {i} was damaged; standard table used')
                    break


def exif_size(d, limit):
    """Picture size from the EXIF tags, searched for directly in case EXIF is broken."""
    for e, w, hh in (('<', b'\x02\xa0', b'\x03\xa0'), ('>', b'\xa0\x02', b'\xa0\x03')):
        p = d.find(w, 0, limit)
        while p >= 0:
            if d[p+12:p+14] == hh:
                v = []
                for q in (p, p+12):
                    t = struct.unpack(e+'H', d[q+2:q+4])[0]
                    v.append(struct.unpack(e+('H' if t == 3 else 'I'), d[q+8:q+(10 if t == 3 else 12)])[0] if t in (3, 4) else 0)
                if all(64 <= x <= 30000 for x in v): return tuple(v)
            p = d.find(w, p+1, limit)
    return None


def salvage_headers(d, ref=None):
    """Collect whatever valid header pieces survive, wherever they are, and
    replace the missing ones. 'notes' records every substitution."""
    h = dict(q={}, dc={}, ac={}, dri=0, notes=[], rebuilt=True); notes = h['notes']
    skip = [(p, p+len(r)) for p, r, _ in carve_thumbnails(d, min(len(d), 1 << 20)) if d[p:p+len(r)] == r]
    h['thumb_end'] = max([e for _, e in skip], default=0)
    sof = sos = None; small = False; last = h['thumb_end']; p = -1
    while True:
        p = d.find(b'\xff', p+1)
        if p < 0 or p+4 > len(d): break
        z = next((e for a, e in skip if a <= p < e), None)
        if z: p = z-1; continue
        m = d[p+1]
        if m not in (0xDB, 0xC4, 0xC0, 0xC1, 0xC2, 0xDA, 0xDD): continue
        L = d[p+2] << 8 | d[p+3]; s = d[p+4:p+2+L]
        if L < 4 or len(s) != L-2: continue
        if m == 0xDB and L < 400:
            got = {}; ok = True
            while s and ok:
                n = 128 if s[0] >> 4 else 64
                t = np.frombuffer(s[1:1+n], '>u2' if n == 128 else 'u1').astype(int) if len(s) > n else np.zeros(1)
                ok = s[0] in (0, 1, 2, 3, 16, 17, 18, 19) and t.min() > 0
                got[s[0] & 15] = t; s = s[1+n:]
            if ok:
                for k, v in got.items(): h['q'].setdefault(k, v)
                last = p+2+L
        elif m == 0xC4 and L < 1200:
            got = {}; ok = True
            while s and ok:
                n = sum(s[1:17]); k = s[0]
                ok = k in (0, 1, 2, 3, 16, 17, 18, 19) and good_huffman(s[1:17], s[17:17+n], k >> 4)
                got[k] = (bytes(s[1:17]), bytes(s[17:17+n])); s = s[17+n:]
            if ok:
                for k, v in got.items(): h['ac' if k >> 4 else 'dc'].setdefault(k & 15, v)
                last = p+2+L
        elif m in (0xC0, 0xC1, 0xC2) and not sof and L in (11, 17) and s[0] == 8 and s[5]*3+8 == L:
            c = [dict(id=s[6+3*i], H=s[7+3*i] >> 4, V=s[7+3*i] & 15, tq=s[8+3*i]) for i in range(s[5])]
            if all((x['H'], x['V']) in ((1, 1), (2, 1), (1, 2), (2, 2), (4, 1)) and x['tq'] < 4 for x in c):
                if m == 0xC2: raise Unsupported('progressive JPEGs are not handled yet')
                sof = (s[3] << 8 | s[4], s[1] << 8 | s[2], c); last = p+2+L
                if max(sof[:2]) <= 320 and len(d) > 150000: sof = None; small = True
        elif m == 0xDD and L == 4: h['dri'] = s[0] << 8 | s[1]
        elif m == 0xDA and L == 6+2*s[0] and s[0] in (1, 3) and s[-3:] == b'\0\x3f\0':
            if small:                                   # all of this belonged to a damaged thumbnail
                h['q'], h['dc'], h['ac'], h['dri'] = {}, {}, {}, 0; small = False; last = p+2+L
                notes.append('tables of the damaged thumbnail ignored'); continue
            sos = [(s[2+2*i] >> 4, s[2+2*i] & 15) for i in range(s[0])]; last = p+2+L
            break
        if p > last+70000 and p > 200000: break
    h['scan'] = last; h['scan_known'] = bool(sos)
    src = 'reference photo' if ref else 'standard'
    if not sos: notes.append('start of image data not marked; searched for it')
    if sof:
        h['w'], h['h'], h['comps'] = sof
    elif ref:
        h['comps'] = [dict(c) for c in ref['comps']]; notes.append('colour layout taken from reference photo')
    if 'comps' in h and sos and len(sos) == len(h['comps']):
        for c, (a, b) in zip(h['comps'], sos): c['td'], c['ta'] = a, b
    for i, c in enumerate(h.get('comps', [])):
        c.setdefault('td', min(i, 1)); c.setdefault('ta', min(i, 1))
    h['guess_layout'] = 'comps' not in h
    for kind, std in (('dc', STD_DC), ('ac', STD_AC)):
        for i in (0, 1):
            if i not in h[kind]:
                h[kind][i] = ref[kind].get(i, std[i]) if ref else std[i]
                notes.append(f'{kind.upper()} table {i} missing; {src} table used')
    snap_huffman(h, notes)
    h['guess_q'] = False
    for i in sorted({c['tq'] for c in h['comps']} if 'comps' in h else {0, 1}):
        if i not in h['q']:
            if ref and i in ref['q']: h['q'][i] = ref['q'][i]; notes.append(f'quantisation table {i} taken from reference photo')
            else:
                h['q'][i] = np.array(STD_Q[min(i, 1)]); h['guess_q'] = True
                notes.append(f'quantisation table {i} missing; estimated, so contrast and colour strength are approximate')
    size = exif_size(d, h['scan'] if sos else 1 << 17)
    if not (h.get('w') and h.get('h')):
        h.pop('w', None); h.pop('h', None)
        if size: h['w'], h['h'] = size; notes.append('picture size taken from EXIF')
        elif ref: h['w'], h['h'] = ref['w'], ref['h']; notes.append('picture size taken from reference photo')
    return finish(h) if 'comps' in h else h


def make_layout(kind):
    H, V, n = kind
    return [dict(id=i+1, H=H if i == 0 else 1, V=V if i == 0 else 1, tq=min(i, 1), td=min(i, 1), ta=min(i, 1)) for i in range(n)]


def guess_layout(d, h, spans):
    """Try the common colour layouts. The right one decodes without errors, and its
    brightness and colour stay in bounds; a wrong one breaks off or drifts away."""
    res = []
    for kind in ((2, 2, 3), (2, 1, 3), (1, 1, 3), (1, 1, 1)):
        g = finish(dict(h, comps=make_layout(kind))); dec = Decoder(g); share = 0; drift = []
        for a, b in spans:
            bs = Bits(d[a:b]); st = dec.sync(bs)
            if not st: continue
            co, sy, pos, stop = dec.run(bs, st[0])
            if len(co) < 20: continue
            share += (stop-st[0])/bs.n/len(spans); y = accumulate(g, np.array(co))[:, :, 0]
            drift.append(sum(np.ptp(y[:, [i for i, l in enumerate(g['layout']) if l[0] == c]]) for c in range(kind[2]))/kind[2])
        res.append((share, np.median(drift) if drift else 9e9, kind))
    top = max(r[0] for r in res)
    if top < 0.1: raise Unsupported('the image data does not decode with standard tables')
    return min((r for r in res if r[0] >= 0.9*top), key=lambda r: r[1])[2]


def pixels(h, co, ph):
    F = np.zeros((len(co), 64)); F[:, ZZ] = co[:, ph]*h['q'][h['comps'][h['layout'][ph][0]]['tq']]
    return np.einsum('ux,nuv,vy->nxy', DCT, F.reshape(-1, 8, 8), DCT)


def width_costs(y):
    """How badly each picture width (in units) makes neighbouring rows disagree."""
    n = len(y); hi = min(n//2, 1200)
    return np.array([9e9 if w < 8 else np.abs(y[w:]-y[:-w]).clip(0, 60).mean() for w in range(hi)])


def huff_lookup(spec):
    """16-bit prefix -> (code length, symbol); length 0 marks an invalid code."""
    counts, syms = spec
    ln = np.zeros(65536, int); sy = np.zeros(65536, int)
    code = k = 0
    for L in range(1, 17):
        for _ in range(counts[L-1]):
            a = code << (16-L)
            ln[a:a+(1 << (16-L))] = L; sy[a:a+(1 << (16-L))] = syms[k]
            code += 1; k += 1
        code <<= 1
    return ln.tolist(), sy.tolist()


def huff_codes(spec):
    counts, syms = spec
    out = {}; code = k = 0
    for L in range(1, 17):
        for _ in range(counts[L-1]):
            out[syms[k]] = (code, L); code += 1; k += 1
        code <<= 1
    return out


# ------------------------------------------------------------- thumbnails

def carve_thumbnails(d, scan_start):
    """Every complete embedded JPEG located before the main image data."""
    out = []; p = 2
    while True:
        p = d.find(b'\xff\xd8\xff', p, scan_start)
        if p < 0:
            return out
        e = d.find(b'\xff\xd9', p)
        while 0 <= e < min(scan_start, p+65536):
            try:
                im = Image.open(io.BytesIO(d[p:e+2])); im.load()
                out.append((p, d[p:e+2], im.convert('RGB')))
                break
            except Exception:
                e = d.find(b'\xff\xd9', e+2)
        else:                                           # its end marker is gone; the picture may still be whole
            try:
                im = Image.open(io.BytesIO(d[p:p+65536]+b'\xff\xd9')); w, hh = im.size
                if max(w, hh) <= 320:
                    im.load(); im = im.convert('RGB'); b = io.BytesIO(); im.save(b, 'JPEG', quality=95)
                    out.append((p, b.getvalue(), im))
            except Exception: pass
        p += 2


# --------------------------------------------------------- damage location

def find_damage(d, start, gap=6000):
    """Inside JPEG image data a byte FF is always followed by 00. Other values
    betray damage. Returns (damaged ranges, end of image data)."""
    a = np.frombuffer(d, 'u1')
    ff = np.where(a[start:-1] == 255)[0] + start
    bad = [int(i) for i in ff if a[i+1] != 0]
    end = len(d)
    if bad and a[bad[-1]+1] == 0xD9:
        end = bad.pop()
    # long stretches of one repeated byte: erased or never-written sectors
    ch = np.concatenate([[start], np.where(np.diff(a[start:end].astype(int)) != 0)[0]+start+1, [end]])
    blank = [(int(x), int(x+n)) for x, n in zip(ch[:-1], np.diff(ch)) if n >= 48]
    cl = []
    for b in bad:
        if cl and b - cl[-1][1] < gap:
            cl[-1][1] = b
        else:
            cl.append([b, b])
    out = []
    for x, y in sorted([(a_, b_+2) for a_, b_ in cl] + blank):
        if out and x <= out[-1][1]+200: out[-1] = (out[-1][0], max(y, out[-1][1]))
        else: out.append((x, y))
    if out and out[-1][1] >= end-2: end = out.pop()[0]
    return out, end


# ----------------------------------------------------------- block decoder

class Bits:
    """An undamaged byte range with FF00 stuffing removed."""
    def __init__(self, raw):
        a = np.frombuffer(raw, 'u1')
        keep = np.ones(len(a), bool)
        keep[1:] = ~((a[:-1] == 255) & (a[1:] == 0))
        self.src = np.where(keep)[0]
        b = np.concatenate([a[keep], np.zeros(8, 'u1')]).astype(np.int64)
        self.w = ((b[:-3] << 24) | (b[1:-2] << 16) | (b[2:-1] << 8) | b[3:]).tolist()
        self.n = int(keep.sum()) * 8


class Decoder:
    def __init__(self, h):
        self.h = h
        self.tab = {c: (huff_lookup(h['dc'][h['comps'][c]['td']]), huff_lookup(h['ac'][h['comps'][c]['ta']]))
                    for c in range(len(h['comps']))}
        self.layout = h['layout']

    def block(self, bs, p, ph, want=False):
        """Decode one block at bit p. Returns next bit, or -1 on an invalid stream."""
        (dl, ds), (al, as_) = self.tab[self.layout[ph][0]]
        w, n = bs.w, bs.n
        if p >= n: return (-1, None, None)
        v = (w[p >> 3] >> (16 - (p & 7))) & 0xFFFF
        L = dl[v]
        if not L or ds[v] > 11: return (-1, None, None)
        s = ds[v]; p += L
        co = [0]*64 if want else None
        sy = [(0, s)] if want else None
        if s:
            if p + s > n: return (-1, None, None)
            if want:
                x = (w[p >> 3] >> (32 - (p & 7) - s)) & ((1 << s) - 1)
                co[0] = x if x >> (s-1) else x - (1 << s) + 1
            p += s
        k = 1
        while k < 64:
            if p >= n: return (-1, None, None)
            v = (w[p >> 3] >> (16 - (p & 7))) & 0xFFFF
            L = al[v]
            if not L: return (-1, None, None)
            rs = as_[v]; p += L
            if want: sy.append((k, rs))
            s = rs & 15
            if s == 0:
                if rs == 0xF0:
                    k += 16; continue
                break
            k += rs >> 4
            if k > 63 or p + s > n: return (-1, None, None)
            if want:
                x = (w[p >> 3] >> (32 - (p & 7) - s)) & ((1 << s) - 1)
                co[k] = x if x >> (s-1) else x - (1 << s) + 1
            p += s; k += 1
        if k > 64: return (-1, None, None)
        return (p, co, sy)

    def sync(self, bs, window=4096*8, probe=1500*8):
        """Find the block boundaries in a stream entered at an unknown bit.
        Wrong guesses drift onto the true sequence, so take the state that
        most starting guesses agree on. Returns (bit, phase) of an MCU start."""
        np_ = len(self.layout); nxt = {}
        def step(st):
            if st not in nxt:
                q = self.block(bs, st[0], st[1])[0]
                nxt[st] = None if q < 0 else (q, (st[1]+1) % np_)
            return nxt[st]
        base = 0
        while base + probe < bs.n:
            ends = {}
            for b in range(base, base+48):
                for ph in range(np_):
                    st = (b, ph); path = []
                    while st and st[0] < base+probe:
                        if st[1] == 0: path.append(st)
                        st = step(st)
                    if st: ends.setdefault(st, []).append(path)
            if ends:
                paths = max(ends.values(), key=len)
                if len(paths) >= 5:
                    from collections import Counter
                    c = Counter(s for p in paths for s in set(p))
                    half = len(paths)/2
                    return min(s for s, k in c.items() if k >= half)
            base += 512
            if base > window: break
        return None

    def run(self, bs, p):
        """Decode whole MCUs from bit p (phase 0) until the data ends or breaks."""
        out, syms, pos = [], [], []
        np_ = len(self.layout)
        while True:
            q = p; c = []; s = []
            for ph in range(np_):
                q, co, sy = self.block(bs, q, ph, True)
                if q < 0: return out, syms, pos, p
                c.append(co); s.append(sy)
            out.append(c); syms.append(s); pos.append(p); p = q


# ------------------------------------------------ separating real from noise

class Model:
    """Symbol statistics of good blocks, against those of random bits."""
    def __init__(self, dec, syms):
        self.dec = dec; self.t = {}
        cnt = {}
        for m in syms:
            for ph, b in enumerate(m):
                ci = min(dec.layout[ph][0], 1)
                for k, s in b:
                    d = cnt.setdefault((ci, self.band(k)), {}); d[s] = d.get(s, 0) + 1
        for (ci, bnd), d in cnt.items():
            spec = dec.h['ac' if bnd else 'dc'][dec.h['comps'][ci]['ta' if bnd else 'td']]
            n = sum(d.values()); codes = huff_codes(spec)
            self.t[ci, bnd] = {s: math.log((d.get(s, 0) + n*2.0**-L*0.02 + 0.01) / (n*1.02 + 0.01*len(codes))) + L*math.log(2)
                               for s, (_, L) in codes.items()}

    @staticmethod
    def band(k):
        return 0 if k == 0 else 1 + min(k.bit_length()-1, 5)

    def score(self, m):
        t = 0
        for ph, b in enumerate(m):
            ci = min(self.dec.layout[ph][0], 1)
            for k, s in b:
                t += self.t.get((ci, self.band(k)), {}).get(s, -8)
        return t


def good_runs(x, least=60):
    """All stretches that look like picture data, not just the best one."""
    if len(x) < 5: return []
    a, b = best_run(x)
    if sum(x[a:b]) < least or b-a < 5: return []
    return [(l, m) for l, m in good_runs(x[:a], least)] + [(a, b)] + [(l+b, m+b) for l, m in good_runs(x[b:], least)]


def best_run(x):
    """Bounds of the contiguous run with the largest sum."""
    best = (-1e9, 0, 0); s = 0; a = 0
    for i, v in enumerate(x):
        if s <= 0: s, a = 0, i
        s += v
        if s > best[0]: best = (s, a, i+1)
    return best[1], best[2]


# --------------------------------------------------------- restart markers

def restart_markers(d):
    """Positions and numbers of the restart markers, or [] if the file has none."""
    a = np.frombuffer(d, 'u1'); p = np.where((a[:-1] == 255) & (a[1:] >= 0xD0) & (a[1:] <= 0xD7))[0]
    k = a[p+1].astype(int)-0xD0
    ok = len(p) > 30 and ((np.diff(k) % 8) == 1).mean() > 0.5
    return list(zip(p.tolist(), k.tolist())) if ok else []


def restart_salvage(d, h, marks, ref, log):
    """Every stretch between two markers decodes on its own, with its true colour,
    and the marker gives its number modulo 8. Keep the stretches that decode to
    exactly the right length, then settle the multiples of 8 by the number of bytes
    lost, the row above and the thumbnail."""
    dec = Decoder(h); N = h['mx']*h['my']; segs = []
    end = d.rfind(b'\xff\xd9'); end = end if end > marks[-1][0] else len(d)
    todo = [(p+2, q, (k+1) % 8, l) for (p, k), (q, l) in zip(marks, marks[1:]+[(end, None)])]
    if h['scan_known'] and 0 < h['scan'] < marks[0][0]: todo.insert(0, (h['scan'], marks[0][0], 0, marks[0][1]))
    raw = []
    for a, b, k, l in todo:
        if not 4 <= b-a < 60000: continue
        bs = Bits(d[a:b]); co, _, _, stop = dec.run(bs, 0)
        left = bs.n-stop
        if co and 0 <= left < 8 and (bs.w[stop >> 3] >> 24) & ((1 << left)-1) == (1 << left)-1:
            raw.append((a, b, k, l, co))
    if not raw: raise Unsupported('no picture data could be found between the restart markers')
    cnt = np.bincount([len(r[4]) for r in raw]); step = h['dri'] or int(cnt.argmax()); total = -(-N//step)
    for a, b, k, l, co in raw:
        if len(co) == step and (l is None or l == k): segs.append((a, b, k, accumulate(h, np.array(co))))
    log(f'restart marker every {step} units; {len(segs)} of {total} stretches decode')
    blocks = []
    for s in segs:
        if blocks and s[0]-blocks[-1][-1][1] == 2 and (s[2]-blocks[-1][-1][2]) % 8 == 1: blocks[-1].append(s)
        else: blocks.append([s])
    blocks = [b for b in blocks if len(b) > 1 or len(blocks) < 3]
    size = np.median([b-a for a, b, *_ in segs])+2
    for b in blocks:
        n = [s[1]-s[0]+2 for s in b]; b_ = np.concatenate([s[3] for s in b])
        b[:] = [dict(a=b[0][0], z=b[-1][1], k=b[0][2], n=len(b), co=b_, m=mcu_means(h, b_), w=wrap_fit(edge_steps(h, b_), h['mx'], 3) if len(b_) > h['mx'] else None, d0=np.mean(n[:60]), d1=np.mean(n[-60:]))]
    blocks = [b[0] for b in blocks]
    # beam search over positions; each state remembers the colours laid down so far
    beam = [(0.0, 0, np.full((N, len(h['comps'])), np.nan), [])]; pz = h['scan'] if h['scan_known'] else 0; pd = blocks[0]['d0']
    for bi, b in enumerate(blocks):
        e = max(0, (b['a']-2-pz)/((pd+b['d0'])/2)); sig = 0.12*e+1.0 if bi or h['scan_known'] else 0.3*e+60
        rest = sum(x['n'] for x in blocks[bi:]); new = []
        for c, nxt, pic, ps in beam:
            for i in range(max(nxt, int(nxt+e-5*sig)), min(total-rest, int(nxt+e+5*sig)+1)+1):
                if i % 8 != b['k']: continue
                u = i*step; m = b['m'][:N-u]; L = min(len(m), 3*h['mx']); idx = u+np.arange(L)
                up = np.full((L, m.shape[1]), np.nan); ok = idx >= h['mx']; up[ok] = pic[idx[ok]-h['mx']]
                up[h['mx']:] = m[:L-h['mx']] if L > h['mx'] else up[h['mx']:]
                g = ~np.isnan(up[:, 0]); g[h['mx']:] = False
                cost = c+0.5*((i-nxt-e)/sig)**2
                if g.sum() > 7: cost += 0.3*g.sum()*np.log(np.abs(up[g]-m[:L][g]).clip(0, 60).mean()+1)-0.3*g.sum()*np.log(6)
                if b['w'] is not None: cost += b['w'][u % h['mx']]
                if ref is not None: cost += 0.15*len(m)*np.log(np.abs(ref[u:u+len(m)]-m).clip(0, 60).mean()+1)
                if bi == len(blocks)-1: r = (end-b['z'])/b['d1']; cost += 0.5*((total-i-b['n']-r)/(0.12*r+1))**2
                new.append((cost, i, u, m, pic, ps, b['n']))
        if not new: b['skip'] = True; continue
        new.sort(key=lambda x: x[0]); beam = []
        for cost, i, u, m, pic, ps, n in new[:12]:
            pic = pic.copy(); pic[u:u+len(m)] = m; beam.append((cost, i+n, pic, ps+[i]))
        pz, pd = b['z'], b['d1']
    final = np.zeros((N, len(h['layout']), 64), int); have = np.zeros(N, bool); report = []
    for b, i in zip([b for b in blocks if not b.get('skip')], beam[0][3]):
        u = i*step; c = b['co'][:N-u]; final[u:u+len(c)] = c; have[u:u+len(c)] = True
        report.append(dict(bytes=(b['a'], b['z']), units=[u, u+len(c)]))
    return final, have, report


# ------------------------------------------------------------- the repair

def planes_dc(h, thumb):
    """Thumbnail expressed as a per-MCU grid of Y, Cb, Cr means minus 128."""
    t = thumb.convert('YCbCr').resize((h['mx'], h['my']), Image.BOX if thumb.width > h['mx'] else Image.BICUBIC,
        box=(0, 0, thumb.width*h['mx']*h['mcuw']/h['w'] if h['mx']*h['mcuw'] <= h['w'] else thumb.width, thumb.height))
    return np.asarray(t).reshape(-1, 3).astype(float) - 128


def mcu_means(h, coefs):
    """Per-MCU component means in pixel units, with DC already accumulated."""
    res = np.zeros((len(coefs), len(h['comps'])))
    for ci, c in enumerate(h['comps']):
        phs = [i for i, l in enumerate(h['layout']) if l[0] == ci]
        res[:, ci] = coefs[:, phs, 0].mean(1) * h['q'][c['tq']][0] / 8
    return res


def accumulate(h, coefs):
    c = coefs.copy()
    for ci in range(len(h['comps'])):
        phs = [i for i, l in enumerate(h['layout']) if l[0] == ci]
        c[:, phs, 0] = np.cumsum(c[:, phs, 0].reshape(-1)).reshape(-1, len(phs))
    return c


def place(ref, means, lo, hi):
    """Slide a recovered run along the picture and return the best position."""
    n = len(means); best = []
    for p in range(lo, hi-n+1):
        r = ref[p:p+n, :3] - means
        off = np.median(r, 0)
        best.append((float(np.abs(r-off).clip(0, 60).mean()), p))
    best.sort()
    rival = next((b for b in best if abs(b[1]-best[0][1]) > 3), (float('inf'), -1))
    return best[0][1], best[0][0], rival


def find_slip(ref, m, p, old, chunk=450):
    """A run can hide lost bytes: from some unit on, its colour jumps or its rows
    slide sideways. Compare how its two ends sit on the thumbnail. Returns the
    unit where the change happens, or None."""
    n = len(m)
    if n < 2*chunk: return None
    N = len(ref)
    if p+chunk > N: return None
    def cost(a, b, pos, off): return np.abs(ref[pos+a:pos+b]-m[a:b]-off).clip(0, 60).mean(1)
    oa = np.median(ref[p:p+chunk]-m[:chunk], 0)
    q0, e_new, _ = place(ref, m[n-chunk:], max(0, min(p+n-chunk-600, N-chunk)), N)
    q = q0-(n-chunk)
    if p+n <= N:
        tail = ref[p+n-chunk:p+n]-m[n-chunk:]
        e_old = float(np.abs(tail-np.median(tail, 0)).clip(0, 60).mean())
        if e_new > 0.7*e_old or e_old-e_new < 0.8: q = p
    ob = np.median(ref[q+n-chunk:q+n]-m[n-chunk:], 0)
    if q == p and np.abs(oa-ob).max() < 8: return None
    a = np.full(n, 60.0); k = min(n, N-p); a[:k] = cost(0, k, p, oa)
    lo = max(0, -q); b = np.full(n, 60.0); b[lo:] = cost(lo, n, q, ob)
    tot = np.concatenate([[0], np.cumsum(a)]) + np.concatenate([np.cumsum(b[::-1])[::-1], [0]])
    s = int(tot.argmin())
    if s < 60 or s > n-60 or tot[s] > 0.75*min(tot[-1], old): return None
    return s


def encode(h, head, coefs, tail=b'\xff\xd9'):
    codes = {ci: (huff_codes(h['dc'][c['td']]), huff_codes(h['ac'][c['ta']])) for ci, c in enumerate(h['comps'])}
    bits = []; pred = [0]*len(h['comps'])
    def put(v, n): bits.append(format(v, f'0{n}b'))
    for m in coefs.tolist():
        for ph, b in enumerate(m):
            ci = h['layout'][ph][0]; dc, ac = codes[ci]
            d = b[0]-pred[ci]; pred[ci] = b[0]; s = abs(d).bit_length()
            put(*dc[s])
            if s: put(d if d > 0 else d+(1 << s)-1, s)
            run = 0; last = max((k for k in range(1, 64) if b[k]), default=0)
            for k in range(1, last+1):
                v = b[k]
                if not v: run += 1; continue
                while run > 15: put(*ac[0xF0]); run -= 16
                s = abs(v).bit_length(); put(*ac[run << 4 | s]); put(v if v > 0 else v+(1 << s)-1, s); run = 0
            if last < 63: put(*ac[0])
    s = ''.join(bits); s += '1'*(-len(s) % 8)
    return head + int(s, 2).to_bytes(len(s)//8, 'big').replace(b'\xff', b'\xff\x00') + tail


def picture_coefs(h, img):
    """Quantised coefficients of a full-size RGB picture, in MCU order."""
    W, H = h['mx']*h['mcuw'], h['my']*h['mcuh']
    return plane_coefs(h, np.asarray(img.convert('YCbCr').resize((W, H), Image.BICUBIC)).astype(float)-128)


def plane_coefs(h, ycc):
    H, W = ycc.shape[:2]
    out = np.zeros((h['mx']*h['my'], len(h['layout']), 64), int)
    zz = np.array(ZZ)
    for ph, (ci, bx, by) in enumerate(h['layout']):
        c = h['comps'][ci]; fx = h['mcuw']//(8*c['H']); fy = h['mcuh']//(8*c['V'])
        pl = ycc[:, :, ci].reshape(H//fy, fy, W//fx, fx).mean((1, 3))
        bl = pl.reshape(pl.shape[0]//8, 8, -1, 8).transpose(0, 2, 1, 3)[by::c['V'], bx::c['H']].reshape(-1, 8, 8)
        F = np.einsum('ux,nxy,vy->nuv', DCT, bl, DCT).reshape(-1, 64)[:, zz]
        out[:, ph] = np.rint(F / h['q'][c['tq']][None])
    return out


def build_head(h, d):
    """A clean header from the salvaged pieces, keeping EXIF if it still reads."""
    seg = lambda m, b: bytes([255, m]) + struct.pack('>H', len(b)+2) + b
    out = b'\xff\xd8'
    p = d.find(b'Exif\0\0', 0, 1 << 16)
    if p >= 4 and d[p-4:p-2] == b'\xff\xe1':
        L = d[p-2] << 8 | d[p-1]; raw = d[p-4:p-2+L]
        try:
            e = Image.Exif(); e.load(raw[4:])
            if len(e) > 3: out += raw
        except Exception: pass
    for i in sorted({c['tq'] for c in h['comps']}):
        q = h['q'][i]; out += seg(0xDB, bytes([i | (16 if q.max() > 255 else 0)]) + q.astype('>u2' if q.max() > 255 else 'u1').tobytes())
    out += seg(0xC0, struct.pack('>BHHB', 8, h['h'], h['w'], len(h['comps'])) + b''.join(bytes([c['id'], c['H'] << 4 | c['V'], c['tq']]) for c in h['comps']))
    for k in ('dc', 'ac'):
        for i in sorted({c['t'+k[0]] for c in h['comps']}): out += seg(0xC4, bytes([i | (16 if k == 'ac' else 0)]) + h[k][i][0] + h[k][i][1])
    return out + seg(0xDA, bytes([len(h['comps'])]) + b''.join(bytes([c['id'], c['td'] << 4 | c['ta']]) for c in h['comps']) + b'\0\x3f\0')


def decode_runs(d, h, damage, end):
    dec = Decoder(h); raw = []
    todo = list(zip([h['scan']]+[b for _, b in damage], [a for a, _ in damage]+[end]))
    first = h['scan_known']
    while todo:
        a, b = todo.pop(0)
        if b-a < 1600: first = False; continue
        bs = Bits(d[a:b])
        st = (0, 0) if first else dec.sync(bs)
        if st is None:                                  # nothing here: look further on
            if b-a > 8000: todo.insert(0, (a+4096, b))
            first = False; continue
        co, sy, pos, stop = dec.run(bs, st[0])
        if bs.n - stop > 1600*8: todo.insert(0, (a+int(bs.src[stop >> 3])+64, b))
        if len(co) > 4:
            raw.append(dict(a=a, first=first, last=b == end and bs.n-stop < 64, co=np.array(co), sy=sy,
                            byte=[a+int(bs.src[p >> 3]) for p in pos]))
        first = False
    if not raw: return []
    big = max(raw, key=lambda r: len(r['co']))['sy']
    train = big[len(big)//6: -(len(big)//6) or None]
    for _ in range(2):                                  # second pass learns only from the good parts
        model = Model(dec, train); train = []
        for r in raw:
            r['s'] = [model.score(m) for m in r['sy']]; r['g'] = good_runs(r['s'])
            for i, j in r['g']: train += r['sy'][i:j]
        if not train: return []
    runs = []
    for r in raw:
        n = len(r['s'])
        for k, (i, j) in enumerate(r['g']):
            f = r['first'] and i < 5; l = r['last'] and j > n-12
            i = 0 if f else i+1; j = n if l else j-1
            if j-i < 20: continue
            runs.append(dict(first=f, last=l, co=accumulate(h, r['co'][i:j]), byte=r['byte'], i=i, j=j, cut=(i, n-j)))
    return runs


def looks_like_picture(h, runs):
    """Guard against noise: in a real picture, neighbouring blocks resemble each other."""
    c = max(runs, key=lambda r: len(r['co']))['co'][:, 0, 0]
    return len(c) >= 60 and np.abs(np.diff(c)).mean() < 0.6*np.abs(c-np.random.default_rng(0).permutation(c)).mean()


def fix_geometry(h, runs, end, thumb):
    """Check the picture width against the data, or work it out if unknown."""
    notes = h['notes']; big = max(runs, key=lambda r: len(r['co']))['co']
    ny = sum(l[0] == 0 for l in h['layout'])
    if h['guess_layout'] and ny == 2:                   # side by side, or one above the other?
        A, B = pixels(h, big[:2000], 0), pixels(h, big[:2000], 1)
        if np.abs(A[:, 7]-B[:, 0]).mean() < np.abs(A[:, :, 7]-B[:, :, 0]).mean():
            h['comps'] = make_layout((1, 2, 3)); finish(h)
    y = big[:, :ny, 0].mean(1)*h['q'][h['comps'][0]['tq']][0]/8
    w = width_costs(y)
    known = 'mx' in h
    if len(w) > 9:
        best = int(w.argmin())
        if not known or (h['mx'] >= len(w) or w[h['mx']] > 1.6*w[best]+0.5) and len(y) > 3*best:
            if known: notes.append(f"stated width {h['w']} does not fit the data")
            h['w'] = best*h['mcuw']; known = False
    elif not known: raise Unsupported('too little image data survives to work out the picture width; try --reference')
    if not known:
        mx = h['w']//h['mcuw']
        span = sum(r['byte'][r['j']-1]-r['byte'][r['i']] for r in runs); units = sum(len(r['co']) for r in runs)
        n = units*(end-h['scan'])/max(span, 1)
        hh = h['w']*thumb.height/thumb.width if thumb else n/mx*h['mcuh']
        for r in (4/3, 3/4, 3/2, 2/3, 16/9, 9/16, 1):
            if abs(h['w']/r/hh-1) < 0.04: hh = h['w']/r; break
        h['h'] = int(round(hh)); notes.append(f"picture size worked out from the data: {h['w']}x{h['h']}")
        finish(h)


def estimate_quant(h, runs, ref):
    """Scale the standard tables until the picture's contrast matches the thumbnail."""
    m = max(runs, key=lambda r: len(r['co'])); co = m['co']
    luma, chroma = [], []
    ny = sum(l[0] == 0 for l in h['layout']); y = co[:, :ny, 0].mean(1)/8
    q = None
    if ref is not None:
        n = min(len(y), 3000); best = (-2, 0)
        for p in range(0, len(ref)-n+1):
            c = np.corrcoef(ref[p:p+n, 0], y[:n])[0, 1]
            if c > best[0]: best = (c, p)
        if best[0] > 0.6:
            p = best[1]; q = np.std(ref[p:p+n, 0])/np.std(y[:n])
    if q is None: q = 220/max(np.percentile(np.concatenate([r['co'][:, 0, 0]-np.median(r['co'][:, 0, 0]) for r in runs])/8, 99.5)
                              - np.percentile(np.concatenate([r['co'][:, 0, 0]-np.median(r['co'][:, 0, 0]) for r in runs])/8, 0.5), 1)
    q = max(1, round(float(q)))
    for i in {c['tq'] for c in h['comps']}:
        h['q'][i] = np.maximum(1, np.rint(np.array(STD_Q[min(i, 1)])*q/16)).astype(int).clip(1, 255)
        h['q'][i][0] = q
    # finer detail: pick the strength that joins neighbouring blocks most smoothly
    if ny >= 2:
        side = h['comps'][0]['H'] >= 2; base = h['q'][0].copy(); best = None
        for a in (0.25, 0.35, 0.5, 0.7, 1, 1.4, 2):
            h['q'][0] = np.maximum(1, np.rint(base*a)).astype(int); h['q'][0][0] = base[0]
            A, B = pixels(h, co[:1500], 0), pixels(h, co[:1500], 1)
            e = (np.abs(1.5*A[:, :, 7]-.5*A[:, :, 6]-1.5*B[:, :, 0]+.5*B[:, :, 1]) if side else np.abs(1.5*A[:, 7]-.5*A[:, 6]-1.5*B[:, 0]+.5*B[:, 1])).mean()
            if best is None or e < best[0]: best = (e, h['q'][0].copy(), a)
        h['q'][0] = best[1]
        if 1 in h['q']: h['q'][1] = np.maximum(1, np.rint(h['q'][1]*best[2])).astype(int); h['q'][1][0] = q


def thumb_fit(ref, m):
    """Misfit between a run and the thumbnail at every possible position, ignoring
    a constant colour offset (the FFT makes trying all positions cheap)."""
    n, N = len(m), len(ref); size = 1 << (N+n).bit_length(); tot = np.zeros(N-n+1)
    for c in range(m.shape[1]):
        r = ref[:, c]-ref[:, c].mean(); v = m[:, c]-m[:, c].mean()
        x = np.fft.irfft(np.fft.rfft(r, size)*np.conj(np.fft.rfft(v, size)), size)[:N-n+1]
        c1 = np.concatenate([[0], np.cumsum(r)]); c2 = np.concatenate([[0], np.cumsum(r*r)])
        tot += (c2[n:]-c2[:-n]-(c1[n:]-c1[:-n])**2/n + (v*v).sum() - 2*x).clip(0)/n
    return 0.15*n*np.log(np.sqrt(tot/m.shape[1])+1)


def edge_steps(h, co):
    """For each unit, how abruptly its left edge follows the unit decoded before it."""
    tot = np.zeros(len(co)); blocks = [(ph, by) for ph, (ci, bx, by) in enumerate(h['layout']) if ci == 0]
    H = h['comps'][0]['H']
    for by in range(h['comps'][0]['V']):
        row = [ph for ph, y in blocks if y == by]
        l, r = np.zeros((2, len(co), 8, 2)); 
        for a in range(0, len(co), 4096):
            l[a:a+4096] = pixels(h, co[a:a+4096], row[0])[:, :, :2]; r[a:a+4096] = pixels(h, co[a:a+4096], row[H-1])[:, :, 6:]
        gap = l[1:, :, 0]-r[:-1, :, 1] - ((l[1:, :, 1]-l[1:, :, 0]) + (r[:-1, :, 1]-r[:-1, :, 0]))/2
        tot[1:] += np.abs(gap.mean(1)) + np.abs(gap-gap.mean(1)[:, None]).mean(1)/4
    return tot


def wrap_fit(e, mx, cap=1.5):
    """The right and left edges of a picture seldom match, so abrupt steps should
    fall exactly where rows wrap. Returns a cost for each possible start column."""
    base = np.median(e)+0.5; z = np.log((e+0.5)/base).clip(-1, cap)
    out = np.zeros(mx)
    for col in range(mx): k = (-col) % mx; out[col] = -5*z[k if k else mx::mx][:12].sum()
    return out


def edge_lines(h, co, S=4):
    """Top pixel line of a run's first row of units and bottom line of its last,
    as S samples per unit. Shapes: (units, S, components)."""
    out = []
    for c, y, rows in ((co[:h['mx']], 0, slice(0, 2)), (co[-h['mx']:], -1, slice(6, 8))):
        v = np.zeros((len(c), S, len(h['comps'])))
        for ci, cc in enumerate(h['comps']):
            by = y % cc['V']
            line = np.concatenate([pixels(h, c, ph)[:, rows].mean(1) for ph, l in enumerate(h['layout']) if l[0] == ci and l[2] == by], 1)
            v[:, :, ci] = line.reshape(len(c), S, -1).mean(2)
        out.append(v)
    return out


def line_fit(a, b, g, mx):
    """As join_fit, but compares the pixel lines on either side of the gap.
    a: bottom line of the run above, b: top line of the run below."""
    idx = len(a)+g+np.arange(len(b)); k = idx-mx*((idx-len(a))//mx+1); ok = k >= 0
    if ok.sum() < min(40, mx//3): return 0.0
    dif = b[ok]-a[k[ok]]; off = np.median(dif, (0, 1))
    return 0.6*ok.sum()*np.log(np.abs(dif-off).clip(0, 60).mean()+1)


def join_fit(a, b, g, mx):
    """How well run b continues the picture g units after run a: compare the first
    row of b with whatever lies straight above it. Returns (cost, colour offset)."""
    idx = len(a)+g+np.arange(min(len(b), mx)); k = idx-mx*((idx-len(a))//mx+1); ok = k >= 0
    if ok.sum() < min(40, mx//3): return 0.0, None
    dif = b[:len(idx)][ok]-a[k[ok]]; off = np.median(dif, 0)
    return 0.3*ok.sum()*np.log(np.abs(dif-off).clip(0, 60).mean()+1), off


def place_all(h, runs, ref, log):
    """Choose positions for all runs together. Each must suit the thumbnail (if
    any), the row above it, the row wrap, and the number of bytes lost between."""
    N, mx = h['mx']*h['my'], h['mx']; ms = [r['m'] for r in runs]; Ls = [len(m) for m in ms]
    dens = [(r['bytes'][1]-r['bytes'][0])/max(len(m), 1) for r, m in zip(runs, ms)]
    cost = None; back = []; lines = [edge_lines(h, r['co']) for r in runs]
    for i, r in enumerate(runs):
        u = np.full(N+1, np.inf); top = N-sum(Ls[i:]); p = np.arange(top+1)
        u[:top+1] = wrap_fit(r['e'], mx)[p % mx]
        if ref is not None: u[:top+1] += thumb_fit(ref, ms[i])[:top+1]
        if r['first']: u[1:] = np.inf
        if r['last'] and i == len(runs)-1: u[:N-Ls[i]] = np.inf
        if i == 0:
            if not r['first']:
                e = (r['bytes'][0]-h['scan'])/dens[0]; u[:top+1] += (0.5 if h['scan_known'] else 0.1)*((p-e)/(0.15*e+10))**2
            cost = u; back.append(None); continue
        if r.get('hidden'):                             # bytes vanished here, so their count is unknown
            t = np.full(N+1, np.inf); t[Ls[i-1]:] = cost[:N+1-Ls[i-1]]
            new = np.minimum.accumulate(t); at = np.maximum.accumulate(np.where(t <= new, np.arange(N+1), 0))
            cost = new+u; back.append(np.arange(N+1)-at)
            if not np.isfinite(cost).any(): raise Unsupported('the recovered pieces do not fit together')
            continue
        e = (r['bytes'][0]-runs[i-1]['bytes'][1])/((dens[i]+dens[i-1])/2)
        lo, hi = max(0, int(e*0.4-20)), int(e*2+30)
        new = np.full(N+1, np.inf); bk = np.zeros(N+1, int)
        for g in range(lo, hi+1):
            s = Ls[i-1]+g
            if s > N: break
            t = cost[:N+1-s] + line_fit(lines[i-1][1], lines[i][0], g, mx) + 0.5*((g-e)/(0.1*e+4))**2
            b = t < new[s:]; new[s:][b] = t[b]; bk[s:][b] = g
        cost = new+u; back.append(bk)
        if not np.isfinite(cost).any(): raise Unsupported('the recovered pieces do not fit together')
    ps = [int(cost.argmin())]
    for i in range(len(runs)-1, 0, -1): ps.append(ps[-1]-int(back[i][ps[-1]])-Ls[i-1])
    return ps[::-1]


def repair(path, outdir, log=print, reference=None):
    d = open(path, 'rb').read()
    rh = parse_headers(open(reference, 'rb').read()) if reference else None
    try:
        h = parse_headers(d)
    except (ValueError, IndexError, struct.error, KeyError) as e:
        log(f'header damaged ({e}); rebuilding it'); h = salvage_headers(d, rh)
    os.makedirs(outdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    P = lambda s: os.path.join(outdir, name + s)
    thumbs = carve_thumbnails(d, h['scan'])
    for i, (o, raw, im) in enumerate(thumbs):
        open(P(f'-thumbnail{i+1 if i else ""}.jpg'), 'wb').write(raw)
        log(f'thumbnail {im.width}x{im.height} at byte {o}')
    whole = [t for t in thumbs if t[1] == d[t[0]:t[0]+len(t[1])]]
    if thumbs and not whole: log('  the thumbnail is damaged, so it is saved but not used as a guide')
    thumbs = whole
    thumb = max(thumbs, key=lambda t: t[2].width)[2] if thumbs else None
    marks = restart_markers(d)
    if marks:
        if h['guess_layout']:
            if not h.get('w'): raise Unsupported('picture size and colour layout are lost; try --reference')
            h['comps'] = make_layout((2, 1, 3)); finish(h); h['notes'].append('usual camera colour layout assumed')
        ref = planes_dc(h, thumb)[:, :len(h['comps'])] if thumb else None
        final, have, report = restart_salvage(d, h, marks, ref, log); runs = [{}]
        for x in h['notes']: log('  '+x)
        if ref is not None:                             # match thumbnail tones to the photo
            m = mcu_means(h, final); cal = runs[0]['cal'] = []
            for c in range(m.shape[1]):
                ok = have & (np.abs(ref[:, c]-m[:, c]) < 40)
                k = np.polyfit(ref[ok, c], m[ok, c], 1) if c == 0 else [1, np.median(m[ok, c]-ref[ok, c])]
                cal.append([float(k[0]), float(k[1])])
        h['rebuilt'] = True
        return write_results(d, h, P, final, have, runs, report, [], ref, thumb, log)
    damage, end = find_damage(d, h['scan'])
    if h['guess_layout']:
        gaps = sorted(zip([h['scan']]+[b for _, b in damage], [a for a, _ in damage]+[end]), key=lambda t: t[0]-t[1])[:3]
        spans = [((a+b)//2-6000, (a+b)//2+6000) if b-a > 12000 else (a, b) for a, b in gaps if b-a > 3000]
        if not spans: raise Unsupported('no stretch of readable image data in this file')
        kind = guess_layout(d, h, spans); h['comps'] = make_layout(kind); finish(h)
        h['notes'].append('colour layout worked out from the data')
    runs = decode_runs(d, h, damage, end)
    if not runs and not h['guess_layout']:              # the header reads, but does not decode the data
        kind = guess_layout(d, dict(h, dc=dict(enumerate(STD_DC)), ac=dict(enumerate(STD_AC))), [(a, min(b, a+12000)) for a, b in
                            sorted(zip([h['scan']]+[b for _, b in damage], [a for a, _ in damage]+[end]), key=lambda t: t[0]-t[1])[:2]])
        old = h; h = finish(dict(h, comps=make_layout(kind), dc=dict(enumerate(STD_DC)), ac=dict(enumerate(STD_AC)), rebuilt=True, guess_layout=True))
        for i in {c['tq'] for c in h['comps']} - set(h['q']): h['q'][i] = np.array(STD_Q[min(i, 1)]); h['guess_q'] = True
        h['notes'].append('tables in the header do not fit the data; standard tables and layout tried')
        runs = decode_runs(d, h, damage, end)
    if not runs or h['rebuilt'] and not looks_like_picture(h, runs):
        raise Unsupported('no picture data could be found in this file')
    fix_geometry(h, runs, end, thumb)
    N = h['mx']*h['my']
    log(f"image {h['w']}x{h['h']}, {N} units of {h['mcuw']}x{h['mcuh']} px, {len(damage)} damaged stretches")
    if h['guess_q']: estimate_quant(h, runs, planes_dc(h, thumb) if thumb else None)
    for x in h['notes']: log('  '+x)
    left = N
    for r in runs:                                      # never keep more units than the picture holds
        if len(r['co']) > left: r['co'] = r['co'][:left]; r['j'] = r['i']+left; r['last'] = False
        left -= len(r['co'])
    runs = [r for r in runs if len(r['co']) >= 20]
    for r in runs: r['bytes'] = (r['byte'][r['i']], r['byte'][r['j']-1])

    # 3. position and colour
    final = np.zeros((N, len(h['layout']), 64), int); have = np.zeros(N, bool)
    ref = None
    if thumbs:
        ref = planes_dc(h, thumb)[:, :len(h['comps'])]
    if ref is not None and runs[0]['first'] and len(runs[0]['co']) > 5*h['mx']:   # match thumbnail tones to the photo
        m = mcu_means(h, runs[0]['co']); r = ref[:len(m)]
        for c in range(m.shape[1]):
            ok = np.abs(r[:, c]-m[:, c]) < 40
            k = np.polyfit(r[ok, c], m[ok, c], 1) if c == 0 else [1, np.median(m[ok, c]-r[ok, c])]
            ref[:, c] = ref[:, c]*k[0]+k[1]
            runs[0].setdefault('cal', []).append([float(k[0]), float(k[1])])
    for r in runs: r['m'] = mcu_means(h, r['co']); r['e'] = edge_steps(h, r['co'])
    ps = place_all(h, runs, ref, log)
    if ref is not None:                                 # look for breaks hidden inside the runs
        out = []; again = False
        for r, p in zip(runs, ps):
            todo = [(r, p)]
            while todo:
                r, p = todo.pop(); m = r['m']; n = len(m); cut = None
                if n >= 900:
                    old = ref[p:p+n]-m; old = np.abs(old-np.median(old, 0)).clip(0, 60).mean(1).sum()
                    a, b = max(0, p-3000), min(N-450, p+3000)
                    for q in {p, 0 if r['first'] else place(ref, m[:450], a, b+450)[0]}:
                        cut = cut or find_slip(ref, m, q, old)
                if not cut: out.append(r); continue
                log(f'  hidden break near byte {r["byte"][r["i"]+cut]}: colour or position changes there'); again = True
                i = r['i']; c = r['co']
                x = dict(r, co=c[:cut-3], m=m[:cut-3], e=r['e'][:cut-3], j=i+cut-3, last=False, cut=(r['cut'][0], 3))
                y = dict(r, co=c[cut+3:], m=m[cut+3:], e=r['e'][cut+3:], i=i+cut+3, first=False, hidden=True, cut=(3, r['cut'][1])); y.pop('cal', None)
                for z in (x, y): z['bytes'] = (z['byte'][z['i']], z['byte'][z['j']-1])
                todo += [(y, min(p+cut+3, N-len(y['m']))), (x, min(p, N-cut))]
        if again: runs = out; ps = place_all(h, runs, ref, log)
    report = []; prev = None
    for r, p in zip(runs, ps):
        c, m = r['co'], r['m']; L = len(c); off = np.zeros(m.shape[1]); info = {}
        if r['first']: pass
        elif ref is not None:
            t = ref[p:p+L]-m; off = np.median(t, 0); info = dict(match_error=round(float(np.abs(t-off).clip(0, 60).mean()), 2))
        else:
            info = dict(position='estimated without thumbnail')
            o = join_fit(prev[1], m, p-prev[0]-len(prev[1]), h['mx'])[1] if prev else None
            if o is not None: off = -o
            elif prev is None:                          # no colour anchor at all: centre it
                off = -np.median(m, 0); off[0] = -(np.percentile(m[:, 0], 1)+np.percentile(m[:, 0], 99))/2
        for ci, cc in enumerate(h['comps']):
            phs = [i for i, l in enumerate(h['layout']) if l[0] == ci]
            c[:, phs, 0] += int(round(float(off[ci])*8/h['q'][cc['tq']][0]))
        prev = (p, m+off)
        final[p:p+L] = c; have[p:p+L] = True; off = [round(float(x), 1) for x in off]
        report.append(dict(bytes=r['bytes'], units=[p, p+L], rows_px=[p//h['mx']*h['mcuh'], -(-(p+L)//h['mx'])*h['mcuh']],
                           trimmed=r['cut'], colour_shift_removed=[-x for x in off], **info))
        log(f"  bytes {r['bytes'][0]}-{r['bytes'][1]} -> units {p}-{p+L}, trimmed {r['cut']}, shift {off}, {info}")

    if ref is None and not runs[0]['first'] and have.any():
        # nothing records the true brightness or tint, so centre the picture as a whole
        m = mcu_means(h, final[have]); lo, hi = np.percentile(m[:, 0], [1, 99])
        off = [-(lo+hi)/2] + [-float(np.median(m[:, k])) for k in range(1, m.shape[1])]
        for ci, cc in enumerate(h['comps']):
            for i, l in enumerate(h['layout']):
                if l[0] == ci: final[have, i, 0] += int(round(off[ci]*8/h['q'][cc['tq']][0]))
        log('  overall brightness and tint are a guess: the start of the picture and the thumbnail are both gone')
    for i, (ci, _, _) in enumerate(h['layout']):        # keep within what a JPEG can store
        lim = 1100//h['q'][h['comps'][ci]['tq']][0]; final[:, i, 0] = final[:, i, 0].clip(-max(lim, 1), max(lim, 1)).clip(-1023, 1023)

    return write_results(d, h, P, final, have, runs, report, damage, ref, thumb, log)


def planes(h, coefs):
    """Full-size Y, Cb, Cr planes (minus 128) straight from the coefficients, so
    grey areas do not bleed into their neighbours."""
    W, H = h['mx']*h['mcuw'], h['my']*h['mcuh']; out = np.zeros((H, W, len(h['comps'])), np.float32)
    for ph, (ci, bx, by) in enumerate(h['layout']):
        c = h['comps'][ci]; fy, fx = h['mcuh']//(8*c['V']), h['mcuw']//(8*c['H'])
        for r in range(0, len(coefs), 8*h['mx']):       # a few rows at a time, to save memory
            b = pixels(h, coefs[r:r+8*h['mx']], ph).repeat(fy, 1).repeat(fx, 2)
            n = len(b)//h['mx']; y0 = r//h['mx']*h['mcuh']
            v = out[y0:y0+n*h['mcuh'], :, ci].reshape(n, h['mcuh'], h['mx'], h['mcuw'])
            v[:, by*8*fy:(by+1)*8*fy, :, bx*8*fx:(bx+1)*8*fx] = b.reshape(n, h['mx'], 8*fy, 8*fx).transpose(0, 2, 1, 3)
    return out.clip(-128, 127)


def box(a, r):
    """Moving average over 2r+1 columns."""
    p = np.pad(a, ((r+1, r),)+((0, 0),)*(a.ndim-1), mode='edge'); s = np.cumsum(p, 0, dtype=np.float64)
    return (s[2*r+1:]-s[:-2*r-1])/(2*r+1)


def blend_gaps(h, coefs, have, guide=None, slant=True):
    """Fill lost areas from the rows above and below, following slanted edges. The
    result is a guess at the picture, not recovered data."""
    pic = planes(h, coefs); H, W, C = pic.shape; mw, mh = h['mcuw'], h['mcuh']
    grid = have.reshape(h['my'], h['mx']); known = grid.repeat(mw, 1)
    g = guide if guide is not None else np.zeros((1, 1, C), np.float32)
    G = (lambda y, x: g[y, x]) if guide is not None else (lambda y, x: 0)
    spans = {}
    for x in range(h['mx']):                            # vertical extent of every gap
        m = np.flatnonzero(np.diff(np.concatenate([[1], grid[:, x], [1]]).astype(int)))
        for a, b in zip(m[::2], m[1::2]): spans.setdefault((int(a), int(b)), []).append(x)
    out = pic.copy(); X = np.arange(W)
    for (a, b), cols in spans.items():
        y0, y1 = a*mh, b*mh; n = y1-y0; xs = (np.array(cols)[:, None]*mw+np.arange(mw)).ravel()
        t = ((np.arange(n)+0.5)/n)[:, None]
        if a == 0 and b == h['my']: continue
        if a == 0 or b == h['my']:                      # at the picture's edge only one side is known
            y = y1 if a == 0 else y0-1; yy = np.arange(y0, y1)[:, None]
            soft = box(pic[y]-G(y, X), 12)[xs]; out[yy, xs] = soft[None]+G(yy, xs); continue
        A = pic[y0-3:y0].mean(0); B = pic[y1:y1+3].mean(0); okA, okB = known[a-1], known[b]
        d = np.zeros(W, int)
        if slant:
            D = min(2*n, 64); ds = np.arange(-D, D+1); cost = np.empty((len(ds), len(xs)))
            for i, s in enumerate(ds):                  # s: sideways travel of an edge crossing the gap
                p, q = X-s//2, X-s//2+s; ok = (p >= 0) & (p < W) & (q >= 0) & (q < W); p, q = p.clip(0, W-1), q.clip(0, W-1)
                ok &= okA[p] & okB[q]
                e = np.abs(A[p]-B[q]).mean(1).clip(0, 40); e[~ok] = 40
                cost[i] = box(e, 6+n//4)[xs]
            cost += (0.6+0.06*cost[D])*np.abs(ds)[:, None]**0.5
            best = cost.argmin(0); keep = cost[best, np.arange(len(xs))] < 0.8*cost[D]
            d[xs] = np.where(keep, ds[best], 0)
            d = np.rint(box(np.median(np.lib.stride_tricks.sliding_window_view(np.pad(d, 8, mode='edge'), 17), 1), 4)).astype(int)
        s = d[xs][None]; p = np.rint(xs-s*t).astype(int).clip(0, W-1); q = np.rint(xs+s*(1-t)).astype(int).clip(0, W-1)
        p = np.where(okA[p], p, xs); q = np.where(okB[q], q, xs)
        # keep detail near each edge, less of it further in, so that lines do not look combed
        top, bot = pic[y0-1]-G(y0-1, X), pic[y1]-G(y1, X); r = max(2, n//6)
        ts, bs = box(top, r), box(bot, r); f = np.exp(-(np.arange(n)+0.5)/4)[:, None, None]
        u = ts[p]+(top[p]-ts[p])*f; v = bs[q]+(bot[q]-bs[q])*f[::-1]
        yy = np.arange(y0, y1)[:, None]
        out[yy, xs] = u*(1-t[..., None])+v*t[..., None]+G(yy, xs)
    return out


def write_results(d, h, P, final, have, runs, report, damage, ref, thumb, log):
    head = build_head(h, d) if h['rebuilt'] or h['notes'] else d[:h['scan']]
    grey = final.copy(); grey[~have] = 0
    blank = encode(h, head, grey)
    open(P('-recovered-only.jpg'), 'wb').write(blank)
    guide = None
    if ref is not None:
        t = thumb
        y = np.asarray(t.convert('YCbCr')).astype(float)-128
        for c, k in enumerate(runs[0].get('cal', [])): y[:, :, c] = y[:, :, c]*k[0]+k[1]
        t = Image.fromarray(np.rint(y+128).clip(0, 255).astype('u1'), 'YCbCr').convert('RGB')
        fill = picture_coefs(h, t.resize((h['mx']*h['mcuw'], h['my']*h['mcuh']), Image.BICUBIC))
        full = final.copy(); full[~have] = fill[~have]
        open(P('-repaired.jpg'), 'wb').write(encode(h, head, full))
        guide = np.asarray(t.convert('YCbCr').resize((h['mx']*h['mcuw'], h['my']*h['mcuh']), Image.BICUBIC))[:, :, :len(h['comps'])].astype(np.float32)-128
    if not have.all():
        fill = plane_coefs(h, blend_gaps(h, final, have, guide, slant=guide is None))
        full = final.copy(); full[~have] = fill[~have]
        out = encode(h, head, full); open(P('-blended.jpg'), 'wb').write(out)
        im = Image.open(io.BytesIO(out)).convert('RGB'); a = np.asarray(im).copy()
        mk = np.kron(~have.reshape(h['my'], h['mx']), np.ones((h['mcuh'], h['mcuw']), bool))[:h['h'], :h['w']]
        a[mk] = (a[mk]*0.55 + np.array([255, 0, 160])*0.45).astype('u1')
        Image.fromarray(a).save(P('-filled-areas-marked.png'))
    pct = 100*have.mean(); log(f'recovered {pct:.1f}% of the picture from the original data')
    json.dump(dict(header_notes=h['notes'], recovered_percent=round(pct, 1), damage=damage, runs=report), open(P('-report.json'), 'w'), indent=1, default=int)
    return final, have, runs, h


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('files', nargs='+'); ap.add_argument('-o', '--out', default='jpegfix-out')
    ap.add_argument('--reference', help='an undamaged photo from the same camera at the same size, used for missing tables')
    a = ap.parse_args(); bad = 0
    for f in a.files:
        print(f)
        try: repair(f, a.out, reference=a.reference)
        except (Unsupported, ValueError) as e: print('  cannot repair:', e); bad = 1
    sys.exit(bad)
