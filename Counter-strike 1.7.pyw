EXTRA_PATTERNS = ['Terrazzo', 'Cyanotype', 'Halftone', 'Guilloche', 'Raku', 'Marquetry', 'Damascus Gold', 'Fish Scales', 'Honeycomb', 'Zebra', 'Peacock', 'Galaxy', 'Water Caustics', 'Tiger Eye', 'Rust', 'Velvet', 'Origami', 'Fingerprint', 'Paint Drips', 'Shattered Mirror', 'Bamboo', 'Agate', 'Op Art', 'Lava Lamp', 'Torn Paper', 'Embroidery', 'Engraving', 'Raindrops', 'Fractal', 'Soundwave']
"""
CS 1.6 Launcher  -  CS:GO 2010s menu style
Requires: Python 3.8+  and  pip install pillow numpy

Features
  * Fast live GoldSrc (.mdl) model viewer: unlit original textures, bilinear filtering, supersampling
  * Loadout-style inventory (T / CT) with real game models as thumbnails
  * Skin Maker: paint, stickers, patterns, UV wireframe, live 3D preview
  * Video settings with live monitor / aspect-ratio preview
  * Resolution / stretched aspect, FPS unlock, custom maps, screen effects
  * Play / Close / Shutdown (force-kill) buttons
"""
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageTk, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(HERE, "launcher_settings.json")
DATA_DIR = os.path.join(HERE, "launcher_data")
SKINS_DIR = os.path.join(DATA_DIR, "skins")

# =====================================================================
#  GOLDSRC MODEL (.mdl, Studio v10) PARSER + FAST SOFTWARE RASTERIZER
# =====================================================================
BG_TOP, BG_BOT = np.array([42, 51, 62], float), np.array([21, 26, 32], float)
L_KEY = np.array([-0.35, -0.60, 0.72]); L_KEY /= np.linalg.norm(L_KEY)
L_FILL = np.array([0.65, -0.35, -0.30]); L_FILL /= np.linalg.norm(L_FILL)
L_HALF = L_KEY + np.array([0.0, -1.0, 0.0]); L_HALF /= np.linalg.norm(L_HALF)
HAND_RE = re.compile(r"(^|[^a-z])(hands?|arms?|sleeves?|gloves?|fingers?|wrist)([^a-z]|$)")
POSE_PREFS = {
    "weapon": ["idle1", "idle"],
    "player": ["ref_aim_ak47", "ref_aim_m4a1", "ref_aim_carbine", "ref_aim_rifle",
               "ref_aim_onehand", "ref_aim_pistol", "idle1"],
}
BAD_SEQ = ("crouch", "die", "death", "swim", "jump", "dead", "flinch", "gut", "head",
           "back", "limp", "fall", "lie", "sit")


def _bone_matrix(ang, pos):
    sy, cy = math.sin(ang[2] * 0.5), math.cos(ang[2] * 0.5)
    sp, cp = math.sin(ang[1] * 0.5), math.cos(ang[1] * 0.5)
    sr, cr = math.sin(ang[0] * 0.5), math.cos(ang[0] * 0.5)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    m = np.eye(4)
    m[0, 0] = 1 - 2 * qy * qy - 2 * qz * qz
    m[1, 0] = 2 * qx * qy + 2 * qw * qz
    m[2, 0] = 2 * qx * qz - 2 * qw * qy
    m[0, 1] = 2 * qx * qy - 2 * qw * qz
    m[1, 1] = 1 - 2 * qx * qx - 2 * qz * qz
    m[2, 1] = 2 * qy * qz + 2 * qw * qx
    m[0, 2] = 2 * qx * qz + 2 * qw * qy
    m[1, 2] = 2 * qy * qz - 2 * qw * qx
    m[2, 2] = 1 - 2 * qx * qx - 2 * qy * qy
    m[:3, 3] = pos
    return m


def _background(RW, RH, bg):
    arr = np.empty((RH, RW, 3), np.uint8)
    if bg is None:
        t = np.linspace(0, 1, RH)[:, None]
        arr[:] = (BG_TOP * (1 - t) + BG_BOT * t).astype(np.uint8)[:, None, :]
    else:
        arr[:] = bg
    return arr


def _bilinear(tex, u, v):
    h, w = tex.shape[:2]
    u = u - 0.5
    v = v - 0.5
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    fx = (u - x0).astype(np.float32)[:, None]
    fy = (v - y0).astype(np.float32)[:, None]
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    x0, y0 = x0 % w, y0 % h
    t = lambda yy, xx: tex[yy, xx].astype(np.float32)
    return (t(y0, x0) * (1 - fx) * (1 - fy) + t(y0, x1) * fx * (1 - fy)
            + t(y1, x0) * (1 - fx) * fy + t(y1, x1) * fx * fy)


class MDL:
    """GoldSrc studio model (v10). Textures can be edited and saved."""

    def __init__(self, path, pose="weapon"):
        self.path, self.pose = path, pose
        self.buf = bytearray(open(path, "rb").read())
        b = self.buf
        if b[:4] != b"IDST" or struct.unpack_from("<i", b, 4)[0] != 10:
            raise ValueError("Not a GoldSrc (Studio v10) model")
        self.tex_buf, self.tex_path, self.tex_external = self.buf, path, False
        self.textures = self._read_textures(self.buf)
        if not self.textures:
            comp = path[:-4] + "T.mdl"
            if os.path.exists(comp):
                self.tex_buf = bytearray(open(comp, "rb").read())
                self.tex_path, self.tex_external = comp, True
                self.textures = self._read_textures(self.tex_buf)
        self.dirty = set()
        self._viscache = {}
        self._build()
        self.masked = [i for i, t in enumerate(self.textures) if t["mask"].any()]

    # ----- textures -----
    @staticmethod
    def _read_textures(buf):
        I = lambda o: struct.unpack_from("<i", buf, o)[0]
        out = []
        try:
            n, idx = I(180), I(184)
            for i in range(n):
                o = idx + 80 * i
                name = bytes(buf[o:o + 64]).split(b"\0")[0].decode("latin1")
                flags, w, h, index = struct.unpack_from("<4i", buf, o + 64)
                if w <= 0 or h <= 0 or index + w * h + 768 > len(buf):
                    continue
                ind = np.frombuffer(buf, np.uint8, w * h, index).reshape(h, w)
                pal = np.frombuffer(buf, np.uint8, 768, index + w * h).reshape(256, 3)
                rgba = np.empty((h, w, 4), np.uint8)
                rgba[..., :3] = pal[ind]
                mask = (ind == 255) if flags & 0x40 else np.zeros((h, w), bool)
                rgba[..., 3] = np.where(mask, 0, 255)
                out.append(dict(name=name, flags=flags, w=w, h=h, index=index, rgba=rgba, mask=mask))
        except Exception:
            pass
        return out

    def get_image(self, i):
        return Image.fromarray(self.textures[i]["rgba"][..., :3].copy(), "RGB")

    def set_image(self, i, img):
        t = self.textures[i]
        t["rgba"][..., :3] = np.array(img.convert("RGB").resize((t["w"], t["h"])))
        self.dirty.add(i)

    def save(self, out_path):
        for i in self.dirty:
            t = self.textures[i]
            img = Image.fromarray(t["rgba"][..., :3].copy(), "RGB")
            masked = bool(t["flags"] & 0x40)
            q = img.quantize(colors=255 if masked else 256, method=0, dither=0)
            pal = list(q.getpalette() or [])[:768]
            pal += [0] * (768 - len(pal))
            ind = np.array(q, np.uint8)
            if masked:
                ind[t["mask"]] = 255
                pal[765:768] = [0, 0, 255]
            o, n = t["index"], t["w"] * t["h"]
            self.tex_buf[o:o + n] = ind.tobytes()
            self.tex_buf[o + n:o + n + 768] = bytes(pal)
        with open(out_path, "wb") as f:
            f.write(self.buf)
        if self.tex_external:
            with open(out_path[:-4] + "T.mdl", "wb") as f:
                f.write(self.tex_buf)

    # ----- geometry -----
    def _pick_seq(self, nseq, seqi):
        b = self.buf
        try:
            labels = [bytes(b[seqi + 176 * i:seqi + 176 * i + 32]).split(b"\0")[0].decode("latin1").lower()
                      for i in range(nseq)]
        except Exception:
            return 0
        for pref in POSE_PREFS.get(self.pose, []):
            if pref in labels:
                return labels.index(pref)
        for i, l in enumerate(labels):
            if not any(k in l for k in BAD_SEQ):
                return i
        return 0

    def _build(self):
        b = self.buf
        I = lambda o: struct.unpack_from("<i", b, o)[0]
        nb, bi = I(140), I(144)
        nseq, seqi = I(164), I(168)
        nskinref, skinindex = I(192), I(200)
        nbody, bodyi = I(204), I(208)

        anim_base = None
        try:
            if nseq > 0:
                so = seqi + 176 * self._pick_seq(nseq, seqi)
                if I(so + 156) == 0:
                    anim_base = I(so + 124)
        except Exception:
            pass

        mats = []
        for i in range(nb):
            o = bi + 112 * i
            parent = I(o + 32)
            val = list(struct.unpack_from("<6f", b, o + 64))
            sc = struct.unpack_from("<6f", b, o + 88)
            if anim_base:
                try:
                    ao = anim_base + 12 * i
                    offs = struct.unpack_from("<6H", b, ao)
                    for j in range(6):
                        if offs[j]:
                            val[j] += struct.unpack_from("<h", b, ao + offs[j] + 2)[0] * sc[j]
                except Exception:
                    pass
            m = _bone_matrix(val[3:6], val[0:3])
            mats.append(mats[parent] @ m if 0 <= parent < len(mats) else m)
        mats = np.array(mats) if mats else np.eye(4)[None]

        skin = list(struct.unpack_from("<%dh" % nskinref, b, skinindex)) if nskinref > 0 else []

        verts_all, norms_all, tris, tn, uvs, tids = [], [], [], [], [], []
        vbase = nbase = 0
        self.nrm_ok = True
        for p in range(nbody):
            m = I(bodyi + 76 * p + 72)
            nmesh, meshi = I(m + 72), I(m + 76)
            nverts, vinfo, vidx = I(m + 80), I(m + 84), I(m + 88)
            nnorm, ninfo, nidx = I(m + 92), I(m + 96), I(m + 100)
            if nverts <= 0 or nmesh <= 0:
                continue
            v = np.frombuffer(b, "<f4", nverts * 3, vidx).reshape(-1, 3).astype(float)
            vb = np.clip(np.frombuffer(b, np.uint8, nverts, vinfo).astype(int), 0, len(mats) - 1)
            hom = np.concatenate([v, np.ones((nverts, 1))], 1)
            verts_all.append(np.einsum("nij,nj->ni", mats[vb][:, :3, :], hom))
            if nnorm > 0:
                nv = np.frombuffer(b, "<f4", nnorm * 3, nidx).reshape(-1, 3).astype(float)
                nbn = np.clip(np.frombuffer(b, np.uint8, nnorm, ninfo).astype(int), 0, len(mats) - 1)
                nw = np.einsum("nij,nj->ni", mats[nbn][:, :3, :3], nv)
                nw /= np.linalg.norm(nw, axis=1, keepdims=True) + 1e-9
                norms_all.append(nw)
            else:
                self.nrm_ok = False
            for j in range(nmesh):
                o = meshi + 20 * j
                triidx, sref = I(o + 4), I(o + 8)
                tid = skin[sref] if 0 <= sref < len(skin) else sref
                q = triidx
                while True:
                    n = struct.unpack_from("<h", b, q)[0]
                    q += 2
                    if n == 0:
                        break
                    fan, n = n < 0, abs(n)
                    pts = []
                    for _ in range(n):
                        vi, ni, s, t = struct.unpack_from("<4h", b, q)
                        q += 8
                        pts.append((vbase + min(max(vi, 0), nverts - 1),
                                    nbase + (min(max(ni, 0), nnorm - 1) if nnorm > 0 else 0), s, t))
                    for k in range(n - 2):
                        if fan:
                            tr = (pts[0], pts[k + 1], pts[k + 2])
                        elif k % 2 == 0:
                            tr = (pts[k], pts[k + 1], pts[k + 2])
                        else:
                            tr = (pts[k + 1], pts[k], pts[k + 2])
                        tris.append([tr[0][0], tr[1][0], tr[2][0]])
                        tn.append([tr[0][1], tr[1][1], tr[2][1]])
                        uvs.append([[tr[0][2], tr[0][3]], [tr[1][2], tr[1][3]], [tr[2][2], tr[2][3]]])
                        tids.append(tid)
            vbase += nverts
            nbase += max(nnorm, 0)

        if verts_all and tris:
            self.verts = np.concatenate(verts_all)
            self.tris = np.array(tris, np.int64)
            self.tri_n = np.array(tn, np.int64)
            self.uv_px = np.array(uvs, float)
            self.tid = np.array(tids, np.int64)
            self.nrm = np.concatenate(norms_all) if (norms_all and self.nrm_ok) else np.zeros((1, 3))
            if self.tri_n.max() >= len(self.nrm):
                self.nrm_ok = False
        else:
            self.verts = np.zeros((0, 3)); self.tris = np.zeros((0, 3), np.int64)
            self.tri_n = np.zeros((0, 3), np.int64); self.uv_px = np.zeros((0, 3, 2))
            self.tid = np.zeros(0, np.int64); self.nrm = np.zeros((1, 3)); self.nrm_ok = False
        names = [t["name"].lower() for t in self.textures]
        self.hand_mask = np.array([bool(HAND_RE.search(names[t])) if 0 <= t < len(names) else False
                                   for t in self.tid], bool)

    def _vis(self, hide_hands):
        key = bool(hide_hands)
        if key not in self._viscache:
            ids = np.arange(len(self.tris))
            if key and self.hand_mask.any():
                keep = np.nonzero(~self.hand_mask)[0]
                if len(keep) > 0.3 * len(ids):      # safety: never hide most of the model
                    ids = keep
            if len(ids):
                vv = self.verts[np.unique(self.tris[ids])]
                c = (vv.min(0) + vv.max(0)) / 2
                r = max(float(np.linalg.norm(vv - c, axis=1).max()), 1.0)
            else:
                vv, c, r = np.zeros((1, 3)), np.zeros(3), 1.0
            self._viscache[key] = (ids, c, r, vv)
        return self._viscache[key]

    def uv_edges(self, tex_i, limit=8000):
        seen, out = set(), []
        for k in np.nonzero(self.tid == tex_i)[0]:
            p = self.uv_px[k]
            for a, c in ((0, 1), (1, 2), (2, 0)):
                e = tuple(sorted(((int(p[a][0]), int(p[a][1])), (int(p[c][0]), int(p[c][1])))))
                if e not in seen:
                    seen.add(e)
                    out.append((e[0][0], e[0][1], e[1][0], e[1][1]))
            if len(out) > limit:
                break
        return out

    # ----- rendering -----
    def render(self, W, H, yaw, pitch, zoom=1.0, ss=1.0, hide_hands=False, bg=None,
               fit=False, margin=0.05, first_person=False):
        """Returns a PIL RGB image (W x H). ss>1 = supersampling, ss<1 = faster/softer."""
        RW, RH = max(8, int(round(W * ss))), max(8, int(round(H * ss)))
        img = _background(RW, RH, bg)
        ids, c, r, vv = self._vis(hide_hands)
        if len(ids):
            self._raster(img, RW, RH, yaw, pitch, zoom, ids, c, r, vv, fit, margin, first_person)
        out = Image.fromarray(img)
        if (RW, RH) != (W, H):
            out = out.resize((W, H), Image.BOX if RW > W else Image.BILINEAR)
        return out

    def _raster(self, img, RW, RH, yaw, pitch, zoom, ids, c, r, vv, fit, margin, first_person=False):
        if first_person:
            # GoldSrc viewmodel coordinates: X forward, Y left, Z up.
            # Preserve authored origin; use a fixed 90-degree horizontal FOV.
            depth = self.verts[:, 0]
            ids = ids[np.all(depth[self.tris[ids]] > 0.1, axis=1)]
            if not len(ids):
                return
            dz = 1.0 / np.maximum(depth, 0.1)
            sx = RW / 2 - self.verts[:, 1] * dz * RW / 2
            sy_ = RH / 2 - self.verts[:, 2] * dz * RW / 2
        else:
            cy, sy = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(pitch), math.sin(pitch)
            R = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            P = (self.verts - c) @ R.T
            if fit:
                Pv = (vv - c) @ R.T
                lo, hi = Pv.min(0), Pv.max(0)
                sc = min(RW * (1 - 2 * margin) / max(hi[0] - lo[0], 1e-6),
                         RH * (1 - 2 * margin) / max(hi[2] - lo[2], 1e-6)) * zoom
                ox, oz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
            else:
                sc, ox, oz = zoom * 0.47 * min(RW, RH) / r, 0.0, 0.0
            sx = RW / 2 + (P[:, 0] - ox) * sc
            sy_ = RH / 2 - (P[:, 2] - oz) * sc
            dz = -P[:, 1]

        tri = self.tris[ids]
        X, Y, Z = sx[tri], sy_[tri], dz[tri]
        xa, xb, xc = X[:, 0], X[:, 1], X[:, 2]
        ya, yb, yc = Y[:, 0], Y[:, 1], Y[:, 2]
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        x0 = np.maximum(np.floor(X.min(1)), 0).astype(np.int64)
        x1 = np.minimum(np.ceil(X.max(1)), RW - 1).astype(np.int64)
        y0 = np.maximum(np.floor(Y.min(1)), 0).astype(np.int64)
        y1 = np.minimum(np.ceil(Y.max(1)), RH - 1).astype(np.int64)
        w, h = x1 - x0 + 1, y1 - y0 + 1
        ok = (w > 0) & (h > 0) & (np.abs(den) > 1e-9)
        if not ok.any():
            return
        inv = np.where(ok, 1.0 / np.where(ok, den, 1.0), 0.0)
        A0, B0 = (yb - yc) * inv, (xc - xb) * inv
        A1, B1 = (yc - ya) * inv, (xa - xc) * inv
        sz = np.maximum(w, h)

        F_pix, F_z, F_t, F_a, F_b = [], [], [], [], []

        def gen(sel, gh, gw):
            gx, gy = np.arange(gw), np.arange(gh)
            dx = x0[sel][:, None, None] + gx[None, None, :] + 0.5 - xc[sel][:, None, None]
            dy = y0[sel][:, None, None] + gy[None, :, None] + 0.5 - yc[sel][:, None, None]
            a = A0[sel][:, None, None] * dx + B0[sel][:, None, None] * dy
            b = A1[sel][:, None, None] * dx + B1[sel][:, None, None] * dy
            m = (a >= -1e-5) & (b >= -1e-5) & ((1 - a - b) >= -1e-5)
            m &= (gx[None, None, :] < w[sel][:, None, None]) & (gy[None, :, None] < h[sel][:, None, None])
            ti, yy, xx = np.nonzero(m)
            if ti.size == 0:
                return
            s = sel[ti]
            aa, bb = a[ti, yy, xx], b[ti, yy, xx]
            F_pix.append((y0[s] + yy) * RW + (x0[s] + xx))
            F_z.append(aa * Z[s, 0] + bb * Z[s, 1] + (1 - aa - bb) * Z[s, 2])
            F_t.append(s); F_a.append(aa); F_b.append(bb)

        lo = 0
        for g in (2, 4, 8, 16, 32, 64, 128):
            sel = np.nonzero(ok & (sz > lo) & (sz <= g))[0]
            step = max(1, 1500000 // (g * g))
            for i in range(0, len(sel), step):
                gen(sel[i:i + step], g, g)
            lo = g
        for s in np.nonzero(ok & (sz > 128))[0]:
            gen(np.array([s]), int(h[s]), int(w[s]))
        if not F_pix:
            return
        pix, z = np.concatenate(F_pix), np.concatenate(F_z)
        ft, fa, fb = np.concatenate(F_t), np.concatenate(F_a), np.concatenate(F_b)

        if first_person:
            # Perspective-correct interpolation of texture coordinates.
            fc = 1 - fa - fb
            inv_depth = fa * Z[ft, 0] + fb * Z[ft, 1] + fc * Z[ft, 2]
            fa = fa * Z[ft, 0] / inv_depth
            fb = fb * Z[ft, 1] / inv_depth

        # alpha-test for masked (cut-out) textures before depth resolve
        if self.masked:
            keep = np.ones(len(pix), bool)
            ftid = self.tid[ids[ft]]
            for t in self.masked:
                sel = np.nonzero(ftid == t)[0]
                if sel.size:
                    uv = self.uv_px[ids[ft[sel]]]
                    a_, b_ = fa[sel], fb[sel]
                    c_ = 1 - a_ - b_
                    u = a_ * uv[:, 0, 0] + b_ * uv[:, 1, 0] + c_ * uv[:, 2, 0]
                    v = a_ * uv[:, 0, 1] + b_ * uv[:, 1, 1] + c_ * uv[:, 2, 1]
                    tx = self.textures[t]
                    al = tx["rgba"][np.floor(v).astype(int) % tx["h"], np.floor(u).astype(int) % tx["w"], 3]
                    keep[sel[al == 0]] = False
            pix, z, ft, fa, fb = pix[keep], z[keep], ft[keep], fa[keep], fb[keep]
            if not len(pix):
                return

        # depth resolve: nearest fragment per pixel (sort by pixel, then depth)
        zr = z.max() - z.min()
        zq = ((z - z.min()) * (268435455.0 / zr)).astype(np.int64) if zr > 1e-9 else np.zeros(len(z), np.int64)
        key = (pix.astype(np.int64) << 28) | zq
        order = np.argsort(key)
        pk = key[order] >> 28
        last = np.empty(len(pk), bool)
        last[-1] = True
        last[:-1] = pk[1:] != pk[:-1]
        win = order[last]
        wp, ws, wa, wb = pix[win], ft[win], fa[win], fb[win]
        wc = 1 - wa - wb
        gi = ids[ws]

        rgb = np.full((len(wp), 3), 165.0, np.float32)
        tid = self.tid[gi]
        for t in np.unique(tid):
            if not 0 <= t < len(self.textures):
                continue
            sel = np.nonzero(tid == t)[0]
            uv = self.uv_px[gi[sel]]
            a_, b_ = wa[sel], wb[sel]
            c_ = 1 - a_ - b_
            u = a_ * uv[:, 0, 0] + b_ * uv[:, 1, 0] + c_ * uv[:, 2, 0]
            v = a_ * uv[:, 0, 1] + b_ * uv[:, 1, 1] + c_ * uv[:, 2, 1]
            rgb[sel] = _bilinear(self.textures[t]["rgba"], u, v)[:, :3]
        img.reshape(-1, 3)[wp] = np.clip(rgb, 0, 255).astype(np.uint8)


# =====================================================================
#  GAME DATA  (in-game buy-menu names)
# =====================================================================
# (file, in-game name, also known as, teams: T / C / TC, category)
WEAPONS = [
    ("v_knife", "Knife", "", "TC", "MELEE"),
    ("v_glock18", "9x19mm Sidearm", "Glock 18", "T", "PISTOLS"),
    ("v_usp", "KM .45 Tactical", "USP", "C", "PISTOLS"),
    ("v_p228", "228 Compact", "P228", "TC", "PISTOLS"),
    ("v_deagle", "Night Hawk .50C", "Desert Eagle", "TC", "PISTOLS"),
    ("v_elite", "Dual Berettas 9x19mm", "Dual Elites", "T", "PISTOLS"),
    ("v_fiveseven", "ES Five-Seven", "Five-SeveN", "C", "PISTOLS"),
    ("v_m3", "Leone 12 Gauge Super", "M3 Super 90", "TC", "SHOTGUNS"),
    ("v_xm1014", "Leone YG1265 Auto Shotgun", "XM1014", "TC", "SHOTGUNS"),
    ("v_tmp", "Schmidt Machine Pistol", "TMP", "C", "SUBMACHINE GUNS"),
    ("v_mac10", "Ingram MAC-10", "MAC-10", "T", "SUBMACHINE GUNS"),
    ("v_mp5", "KM Sub-Machine Gun", "MP5 Navy", "TC", "SUBMACHINE GUNS"),
    ("v_ump45", "KM UMP45", "UMP45", "TC", "SUBMACHINE GUNS"),
    ("v_p90", "ES C90", "P90", "TC", "SUBMACHINE GUNS"),
    ("v_galil", "IDF Defender", "Galil", "T", "RIFLES"),
    ("v_famas", "Clarion 5.56", "FAMAS", "C", "RIFLES"),
    ("v_ak47", "CV-47", "AK-47", "T", "RIFLES"),
    ("v_m4a1", "Maverick M4A1 Carbine", "M4A1", "C", "RIFLES"),
    ("v_sg552", "Krieg 552", "SG 552", "T", "RIFLES"),
    ("v_aug", "Bullpup", "AUG", "C", "RIFLES"),
    ("v_scout", "Schmidt Scout", "Scout", "TC", "SNIPER RIFLES"),
    ("v_awp", "Magnum Sniper Rifle", "AWP", "TC", "SNIPER RIFLES"),
    ("v_g3sg1", "D3/AU-1", "G3SG1", "T", "SNIPER RIFLES"),
    ("v_sg550", "Krieg 550 Commando", "SG 550", "C", "SNIPER RIFLES"),
    ("v_m249", "M249 Para Machinegun", "M249", "TC", "MACHINE GUN"),
    ("v_hegrenade", "HE Grenade", "", "TC", "EQUIPMENT"),
    ("v_flashbang", "Flashbang", "", "TC", "EQUIPMENT"),
    ("v_smokegrenade", "Smoke Grenade", "", "TC", "EQUIPMENT"),
    ("v_c4", "C4 Explosive", "Bomb", "T", "EQUIPMENT"),
]
WEAPON_BY_FILE = {w[0]: w for w in WEAPONS}
# (folder, display name, team)
PLAYER_MODELS = [
    ("terror", "Phoenix Connection", "T"), ("leet", "Elite Crew", "T"),
    ("arctic", "Arctic Avengers", "T"), ("guerilla", "Guerilla Warfare", "T"),
    ("urban", "SEAL Team Six", "CT"), ("gsg9", "GSG-9", "CT"),
    ("sas", "SAS", "CT"), ("gign", "GIGN", "CT"),
]
MODEL_NAMES = {k: n for k, n, _ in PLAYER_MODELS}
GROUPS = [("PISTOLS", {"PISTOLS"}),
          ("MID-TIER", {"SHOTGUNS", "SUBMACHINE GUNS"}),
          ("RIFLES", {"RIFLES", "SNIPER RIFLES", "MACHINE GUN"})]
EQUIP_CATS = {"MELEE", "EQUIPMENT"}
FILTERS = ["All Items", "Playermodels", "Pistols", "Mid-Tier", "Rifles", "Equipment", "Custom Skins"]
FILTER_CATS = {"Pistols": {"PISTOLS"}, "Mid-Tier": {"SHOTGUNS", "SUBMACHINE GUNS"},
               "Rifles": {"RIFLES", "SNIPER RIFLES", "MACHINE GUN"}, "Equipment": {"MELEE", "EQUIPMENT"}}
QUALITY = {"Performance": 1.0, "High": 2.0, "Ultra": 3.0}
VIEWER = {"max_ss": 2.0, "fps": 60}


def has_team(team, teams):
    return ("T" if team == "T" else "C") in teams


# =====================================================================
#  UI
# =====================================================================
import tkinter as tk  # noqa: E402
from tkinter import colorchooser, filedialog, messagebox, ttk  # noqa: E402

DEFAULTS = {
    "game_dir": r"C:\Program Files (x86)\Steam\steamapps\common\Half-Life",
    "width": 1024, "height": 768, "mode": "Fullscreen", "pv_scale": "Stretch",
    "fps_max": 100, "fps_override": False,
    "viewer": {"quality": "High", "fps": 60},
    "match": {"mode": "Classic", "bots": 9, "footsteps": True, "money": 800},
    "play_team": "T",
    "loadout": {"T": {}, "CT": {}, "T_model": "terror", "CT_model": "urban"},
    "effects": {
        "Dynamic lighting": True, "Shadows": False, "Weather / rain": True,
        "Fast sprites (simple smoke)": False, "Smoke puffs": True,
        "Decals / bullet holes": True, "Muzzle flash light": True,
    },
    "brightness": 1.0, "gamma": 2.5, "last_map": "de_dust2",
}

BG = "#1b2026"; PANEL = "#2a3139"; PANEL2 = "#222830"; TOPBAR = "#14181d"
TXT = "#d6dde3"; DIM = "#7d8a96"; ACCENT = "#5c9bd1"; GREEN = "#4f9a2a"
RED = "#b33a2e"; T_COL = "#c9a227"; CT_COL = "#5c9bd1"
SLOT_BG = "#2c353e"; SLOT_RGB = (44, 53, 62); CUSTOM_COL = "#a45cd1"; EQUIPPED_COL = "#7bc043"


def load_cfg():
    cfg = json.loads(json.dumps(DEFAULTS))
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE) as f:
                saved = json.load(f)
            for k, v in saved.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        except Exception:
            pass
    for t in ("T", "CT"):
        cfg["loadout"].setdefault(t, {})
    return cfg


def apply_viewer_cfg(cfg):
    VIEWER["max_ss"] = QUALITY.get(cfg["viewer"].get("quality", "High"), 2.0)
    VIEWER["fps"] = int(cfg["viewer"].get("fps", 60))


# ---------------------------------------------------------------------
class Viewer(tk.Frame):
    """Live 3D model viewer. Drag = rotate, wheel = zoom. Adaptive resolution keeps the
    frame rate up while spinning; idle frames are supersampled for quality."""

    def __init__(self, parent, w=460, h=340, auto=True):
        super().__init__(parent, bg=PANEL2, highlightbackground="#3a444e", highlightthickness=1)
        self.W, self.H = w, h
        self.model, self.kind, self.msg = None, "weapon", "No model"
        self.yaw, self.pitch, self.zoom = 0.35, 0.10, 1.0
        self.dragging = False
        self.q_live = 1.0
        self.auto = tk.BooleanVar(value=auto)
        self.show_hands = tk.BooleanVar(value=True)
        self.blank = ImageTk.PhotoImage(Image.new("RGB", (w, h), (27, 32, 38)))
        self.photo = None
        self.lbl = tk.Label(self, image=self.blank, text=self.msg, compound="center", bg=PANEL2,
                            fg=DIM, font=("Arial", 10), bd=0, cursor="fleur")
        self.lbl.pack()
        bar = tk.Frame(self, bg=PANEL2)
        bar.pack(fill="x")
        for text, var in (("Auto-spin", self.auto), ("Hands", self.show_hands)):
            tk.Checkbutton(bar, text=text, variable=var, command=lambda: self.draw(False), bg=PANEL2,
                           fg=TXT, selectcolor=PANEL, activebackground=PANEL2, activeforeground=TXT,
                           font=("Arial", 9)).pack(side="left", padx=4)
        self.fps_lbl = tk.Label(bar, text="", bg=PANEL2, fg=DIM, font=("Arial", 8))
        self.fps_lbl.pack(side="right", padx=6)
        self.lbl.bind("<ButtonPress-1>", self._press)
        self.lbl.bind("<B1-Motion>", self._drag)
        self.lbl.bind("<ButtonRelease-1>", self._release)
        self.lbl.bind("<MouseWheel>", lambda e: self._zoom(1.1 if e.delta > 0 else 0.9))
        self.lbl.bind("<Button-4>", lambda e: self._zoom(1.1))
        self.lbl.bind("<Button-5>", lambda e: self._zoom(0.9))
        self._lt = time.perf_counter()
        self.after(100, self._tick)

    def set_model(self, model, msg="No model", kind="weapon"):
        if kind != self.kind or self.model is None:
            self.yaw = (-math.pi / 2 + 0.45) if kind == "player" else 0.35
            self.pitch, self.zoom = (0.02 if kind == "player" else 0.10), 1.0
        self.model, self.msg, self.kind = model, msg, kind
        self.draw(False)

    def _show(self, img):
        if self.photo is not None and self.photo.width() == img.width and self.photo.height() == img.height:
            self.photo.paste(img)
        else:
            self.photo = ImageTk.PhotoImage(img)
        self.lbl.config(image=self.photo, text="")

    def draw(self, fast=False):
        if not self.model:
            self.lbl.config(image=self.blank, text=self.msg)
            self.photo = None
            return
        t0 = time.perf_counter()
        q = self.q_live if fast else VIEWER["max_ss"]
        img = self.model.render(self.W, self.H, self.yaw, self.pitch, self.zoom, ss=q,
                                hide_hands=not self.show_hands.get())
        self._show(img)
        if fast:
            dt = time.perf_counter() - t0
            target = 1.0 / VIEWER["fps"]
            cap = min(2.0, VIEWER["max_ss"])
            if dt > target * 1.15:
                self.q_live = max(0.55, self.q_live * 0.88)
            elif dt < target * 0.55:
                self.q_live = min(cap, self.q_live * 1.1)
            self.fps_lbl.config(text="%d fps" % min(999, int(1.0 / max(dt, 1e-3))))

    def _press(self, e):
        self.dragging, self._lx, self._ly = True, e.x, e.y

    def _drag(self, e):
        self.yaw += (e.x - self._lx) * 0.012
        self.pitch = max(-1.5, min(1.5, self.pitch + (e.y - self._ly) * 0.012))
        self._lx, self._ly = e.x, e.y
        self.draw(True)

    def _release(self, _e):
        self.dragging = False
        self.draw(False)

    def _zoom(self, f):
        self.zoom = max(0.3, min(4.0, self.zoom * f))
        self.draw(True)
        self.after(160, lambda: self.draw(False))

    def _tick(self):
        t0 = time.perf_counter()
        try:
            if self.model and self.auto.get() and not self.dragging and self.winfo_ismapped():
                self.yaw += 1.0 * min(0.1, t0 - self._lt)
                self.draw(True)
        except Exception:
            pass
        self._lt = t0
        used = (time.perf_counter() - t0) * 1000
        try:
            self.after(max(1, int(1000.0 / VIEWER["fps"] - used)), self._tick)
        except tk.TclError:
            pass


# ---------------------------------------------------------------------
class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        global SKINS_DIR
        self.cfg = load_cfg()
        self.cfg.pop("koins", None)
        self.cfg.pop("case_resale_until", None)
        SKINS_DIR = self.cfg.get("skin_storage_dir") or os.path.join(DATA_DIR, "skins")
        apply_viewer_cfg(self.cfg)
        self.proc = None
        self.mdl_cache = {}
        self._scene_cache = {}
        self._pv_job = None
        os.makedirs(SKINS_DIR, exist_ok=True)
        self.title("COUNTER-STRIKE 1.6")
        self.geometry("1300x860")
        self.attributes("-fullscreen", False)
        self.geometry(f"{min(1300,self.winfo_screenwidth()-80)}x{min(860,self.winfo_screenheight()-100)}")
        self.bind("<Escape>", lambda e: self.attributes("-fullscreen", False), add="+")
        self.bind("<F11>", lambda e: self.attributes("-fullscreen", not self.attributes("-fullscreen")), add="+")
        self.minsize(320, 240)
        self.resizable(True, True)
        self.configure(bg=BG)
        self._style()
        self._appearance_init()
        self._topbar()
        self._bottombar()
        viewport = tk.Frame(self, bg=BG)
        viewport.pack(fill="both", expand=True)
        self.page_canvas = tk.Canvas(viewport, bg=BG, highlightthickness=0, width=1, height=1)
        self.page_y = ttk.Scrollbar(viewport, orient="vertical", command=self.page_canvas.yview)
        self.page_x = ttk.Scrollbar(viewport, orient="horizontal", command=self.page_canvas.xview)
        self.page_y.pack(side="right", fill="y")
        self.page_x.pack(side="bottom", fill="x")
        self.page_canvas.pack(fill="both", expand=True)
        self.page_canvas.configure(xscrollcommand=self.page_x.set, yscrollcommand=self.page_y.set)
        self.body = tk.Frame(self.page_canvas, bg=BG)
        self.page_window = self.page_canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.page_canvas.bind("<Configure>", self._resize_page)
        self.body.bind("<Configure>", self._resize_page)
        self.bind_all("<MouseWheel>", self._page_wheel, add="+")
        # shared effect vars (also used by the video preview)
        self.bri_var = tk.DoubleVar(value=self.cfg["brightness"])
        self.gam_var = tk.DoubleVar(value=self.cfg["gamma"])
        self.tabs = {}
        for name, builder in [("PLAY", self.tab_play), ("INVENTORY", self.tab_inventory),
                              ("SKIN MAKER", self.tab_skin), ("VIDEO", self.tab_video),
                              ("EFFECTS", self.tab_effects), ("APPEARANCE", self.tab_appearance), ("CASES", self.tab_cases), ("CROSSHAIR", self.tab_crosshair), ("GAME", self.tab_game)]:
            fr = tk.Frame(self.body, bg=BG)
            builder(fr)
            self.tabs[name] = fr
        for v in (self.w_var, self.h_var, self.mode_var, self.pv_scale, self.bri_var, self.gam_var):
            v.trace_add("write", lambda *a: self.queue_preview())
        self.show("PLAY")
        self.update_idletasks()
        self.apply_appearance()
        self.bind_all("<ButtonRelease-1>", self.button_sound, add="+")
        self.refresh_maps()
        self.protocol("WM_DELETE_WINDOW", self.close)

    def _resize_page(self, event=None):
        if not hasattr(self, "tabs") or not self.tabs:
            return
        active = next((f for f in self.tabs.values() if f.winfo_manager()), None)
        if active is None:
            return
        w = max(self.page_canvas.winfo_width(), active.winfo_reqwidth(), 1250 if active is self.tabs.get("INVENTORY") else 0)
        h = max(self.page_canvas.winfo_height(), active.winfo_reqheight(), 680 if active is self.tabs.get("INVENTORY") else 0)
        self.page_canvas.itemconfigure(self.page_window, width=w, height=h)
        self.page_canvas.configure(scrollregion=(0, 0, w, h))
        if w <= self.page_canvas.winfo_width():
            self.page_x.pack_forget()
        elif not self.page_x.winfo_manager():
            self.page_x.pack(side="bottom", fill="x", before=self.page_canvas)

    def _page_wheel(self, event):
        w = event.widget
        if isinstance(w, (tk.Canvas, tk.Scale, ttk.Scale, ttk.Combobox, tk.Spinbox)) or isinstance(getattr(w, "master", None), Viewer):
            return
        while w is not None:
            if w is self.body:
                self.page_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
                return
            w = getattr(w, "master", None)

    # ---------- styling / helpers ----------
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TCombobox", fieldbackground=PANEL2, background=PANEL, foreground=TXT,
                    arrowcolor=TXT, bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL,
                    selectbackground=PANEL2, selectforeground=TXT)
        s.configure("Horizontal.TScale", background=PANEL, troughcolor=PANEL2)
        s.configure("TNotebook", background=PANEL, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL2, foreground=DIM, padding=(10, 5))
        s.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", TXT)])
        self.option_add("*TCombobox*Listbox.background", PANEL2)
        self.option_add("*TCombobox*Listbox.foreground", TXT)

    @staticmethod
    def _lighten(c):
        r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
        return "#%02x%02x%02x" % tuple(min(255, v + 22) for v in (r, g, b))

    def btn(self, parent, text, cmd, color=PANEL, fg=TXT, size=10, pad=(14, 7)):
        b = tk.Label(parent, text=text, bg=color, fg=fg, font=("Arial", size, "bold"),
                     padx=pad[0], pady=pad[1], cursor="hand2")
        b._sound_button = True
        b.bind("<Button-1>", lambda e: (self.menu_sound(e), cmd()))
        b.bind("<Enter>", lambda e: b.config(bg=self._lighten(getattr(self,"_palette",{}).get(color,color))))
        b.bind("<Leave>", lambda e: b.config(bg=getattr(self,"_palette",{}).get(color,color)))
        return b

    def panel(self, parent, title=None):
        p = tk.Frame(parent, bg=PANEL, highlightbackground="#3a444e", highlightthickness=1)
        if title:
            tk.Label(p, text=title, bg=PANEL, fg=DIM, font=("Arial", 9, "bold")).pack(anchor="w", padx=10, pady=(8, 4))
        return p

    def label(self, parent, text, **kw):
        return tk.Label(parent, text=text, bg=kw.pop("bg", PANEL), fg=kw.pop("fg", TXT),
                        font=kw.pop("font", ("Arial", 10)), **kw)

    def entry(self, parent, var, width=None):
        return tk.Entry(parent, textvariable=var, width=width or 20, bg=PANEL2, fg=TXT,
                        insertbackground=TXT, relief="flat", font=("Arial", 10))

    def _topbar(self):
        bar = tk.Frame(self, bg=TOPBAR, height=46)
        bar.pack(fill="x")
        self.nav = {}
        self.compact_nav = ttk.Combobox(bar, state="readonly", width=15, values=["PLAY", "INVENTORY", "SKIN MAKER", "VIDEO", "EFFECTS", "APPEARANCE", "CASES", "CROSSHAIR", "GAME"])
        self.compact_nav.set("PLAY")
        self.compact_nav.bind("<<ComboboxSelected>>", lambda e: self.show(self.compact_nav.get()))
        def adapt(e):
            if e.width < 1250:
                for l in self.nav.values(): l.pack_forget()
                if not self.compact_nav.winfo_manager(): self.compact_nav.pack(side="left", padx=4)
            else:
                self.compact_nav.pack_forget()
                for l in self.nav.values():
                    if not l.winfo_manager(): l.pack(side="left", fill="y")
        bar.bind("<Configure>", adapt)
        tk.Label(bar, text="  CS 1.6", bg=TOPBAR, fg=ACCENT, font=("Arial", 14, "bold")).pack(side="left", padx=(8, 20))
        for n in ["PLAY", "INVENTORY", "SKIN MAKER", "VIDEO", "EFFECTS", "APPEARANCE", "CASES", "CROSSHAIR", "GAME"]:
            l = tk.Label(bar, text=n, bg=TOPBAR, fg=DIM, font=("Arial", 11, "bold"), padx=16, cursor="hand2")
            l.pack(side="left", fill="y")
            l.bind("<Button-1>", lambda e, n=n: self.show(n))
            self.nav[n] = l
        x = tk.Label(bar, text="  \u23fb  ", bg=TOPBAR, fg=TXT, font=("Arial", 14), cursor="hand2")
        x.pack(side="right")
        x.bind("<Button-1>", lambda e: self.close())

    def _bottombar(self):
        bar = tk.Frame(self, bg=TOPBAR)
        bar.pack(fill="x", side="bottom")
        self.status = tk.Label(bar, text="Ready", bg=TOPBAR, fg=DIM, font=("Arial", 9))
        self.status.pack(side="left", padx=12)
        play = self.btn(bar, "PLAY", self.play, GREEN, size=12, pad=(8,7))
        stop = self.btn(bar, "SHUTDOWN GAME", self.shutdown_game, RED, pad=(8,7))
        close = self.btn(bar, "CLOSE", self.close, PANEL, pad=(8,7))
        for b in (play, stop, close): b.pack(side="right", padx=2, pady=6)
        def adapt(e):
            if e.width < 650:
                self.status.pack_forget()
                stop.configure(text="STOP")
            else:
                stop.configure(text="SHUTDOWN GAME")
                if not self.status.winfo_manager(): self.status.pack(side="left", padx=12)
        bar.bind("<Configure>", adapt)

    def show(self, name):
        for f in self.tabs.values():
            f.pack_forget()
            f._last_tab_pad = 0
        self.tabs[name].pack(fill="both", expand=True)
        self.compact_nav.set(name)
        self.animate_tab(name)
        self.page_canvas.xview_moveto(0)
        self.page_canvas.yview_moveto(0)
        self.after_idle(self._resize_page)
        if self._wall_source is not None: self.after(130, self._wall_redraw)
        for n, l in self.nav.items():
            l.config(fg=TXT if n == name else DIM, bg=getattr(self,"_palette",{}).get(PANEL if n == name else TOPBAR,PANEL if n == name else TOPBAR))
        if name == "INVENTORY":
            self.inv_refresh()
        elif name == "VIDEO":
            self.queue_preview()
        elif name == "SKIN MAKER" and not getattr(self, "sm_model", None):
            self.sm_load_weapon()

    # ---------- appearance and map gallery ----------
    THEMES = dict(zip(
        ["Classic", "Midnight", "Ocean", "Forest", "Amber", "Crimson", "Violet", "Rose", "Ice", "Slate", "Copper", "Mint", "Lavender", "Sand", "Cyber", "Graphite", "Indigo", "Teal", "Sunset", "Monochrome"],
        ["#5c9bd1", "#8495df", "#36b9df", "#79b96a", "#e4ad43", "#e36a70", "#a887ef", "#ed8eb4", "#a4dbe9", "#9baaba", "#ce956e", "#71d9b0", "#c2a9ef", "#d6bd8b", "#a8e65d", "#a1a1a1", "#8289ef", "#4dc5bf", "#ef956b", "#dddddd"]))

    def _appearance_init(self):
        a = self.cfg.setdefault("appearance", {})
        for k, v in dict(theme="Classic", custom={}, wallpaper="", wallpaper_on=False, adapt=False, animations=True, sounds=True, wallpaper_scale="Fill (crop)", wallpaper_dim=50).items():
            a.setdefault(k, v)
        self.ap = a
        self._wall_job = None
        self._wall_image = None
        self._wall_source = None
        self._theme_accent = ACCENT
        self._theme_map = {}
        self._glass_layers = {}
        self._wall_frame_rgb = None
        self._wall_resize_job = None
        self.bind("<Configure>", self._wall_resize, add="+")
        self.wall_label = tk.Label(self, bd=0, bg=BG, highlightthickness=0)
        self.wall_label.place(relwidth=1, relheight=1)
        self.wall_label.lower()

    def tab_game(self, f):
        p = self.panel(f, "COUNTER-STRIKE MAIN MENU CUSTOMIZATION")
        p.pack(fill="x", padx=12, pady=12)
        self.label(p, "Changes game resources, not launcher appearance. Close the game before applying.").pack(anchor="w", padx=12, pady=8)
        self.game_colors = {}
        for key, title, default in [("BaseText", "Menu text", "#d6dde3"), ("BrightText", "Highlighted text", "#ffffff"), ("ControlBG", "Control background", "#303840"), ("WindowBG", "Window background", "#202830")]:
            v = tk.StringVar(value=default)
            self.game_colors[key] = v
            row = tk.Frame(p, bg=PANEL); row.pack(fill="x", padx=12, pady=4)
            self.label(row, title).pack(side="left")
            self.entry(row, v, 12).pack(side="right", padx=6)
            self.btn(row, "CHOOSE COLOR", lambda v=v: self.game_choose_color(v)).pack(side="right")
        self.btn(p, "APPLY GAME COLORS", self.game_apply_colors, GREEN).pack(fill="x", padx=12, pady=8)
        self.btn(p, "CHOOSE GAME WALLPAPER", self.game_wallpaper).pack(fill="x", padx=12, pady=5)
        self.btn(p, "CHOOSE BACKGROUND SONG (MP3)", self.game_music).pack(fill="x", padx=12, pady=5)
        self.btn(p, "RESTORE ORIGINAL GAME RESOURCES", self.game_restore).pack(fill="x", padx=12, pady=8)
        self.label(p, "Restart CS 1.6 to see changes. Wallpaper support requires an existing BackgroundLayout.txt with TGA tiles.", wraplength=650, justify="left").pack(anchor="w", padx=12, pady=8)

    def game_choose_color(self, v):
        c = colorchooser.askcolor(color=v.get(), parent=self)[1]
        if c: v.set(c)

    def game_root(self):
        from pathlib import Path
        root = Path(self.cs_dir()).resolve()
        if not root.is_dir(): raise ValueError("Set the correct game folder in PLAY first.")
        return root

    def game_write(self, relative, data):
        from pathlib import Path
        import hashlib
        root = self.game_root(); target = root / relative
        if root not in target.resolve().parents: raise ValueError("Invalid resource path")
        backup = Path(DATA_DIR) / "game_menu_backups" / hashlib.sha256(str(root).encode()).hexdigest()
        old = backup / relative
        marker = old.with_name(old.name + ".originally_missing")
        if not old.exists() and not marker.exists():
            old.parent.mkdir(parents=True, exist_ok=True)
            if target.exists(): shutil.copy2(target, old)
            else: marker.touch()
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".launcher_tmp")
        temp.write_bytes(data); os.replace(temp, target)

    def game_apply_colors(self):
        try:
            root = self.game_root()
            rel = "resource/ClientScheme.res"
            path = root / rel
            if not path.exists(): raise ValueError("ClientScheme.res is not loose on disk in this installation. No changes made.")
            text = path.read_bytes().decode("latin1")
            changed = 0
            for key, v in self.game_colors.items():
                c = v.get()
                if not re.fullmatch(r"#[0-9a-fA-F]{6}", c): raise ValueError("Invalid color: " + c)
                rgb = " ".join(str(int(c[i:i+2],16)) for i in (1,3,5))
                pattern = r'("?' + re.escape(key) + r'"?\s+")\d+\s+\d+\s+\d+(\s+\d+")'
                text, n = re.subn(pattern, lambda m: m[1]+rgb+m[2], text); changed += n
            if not changed: raise ValueError("No supported color entries found in ClientScheme.res.")
            self.game_write(rel, text.encode("latin1"))
            messagebox.showinfo("Game", "Updated %d color entries. Restart the game." % changed)
        except Exception as e: messagebox.showerror("Game", str(e))

    def game_music(self):
        path = filedialog.askopenfilename(filetypes=[("MP3 audio", "*.mp3")])
        if not path: return
        try:
            from pathlib import Path
            self.game_write("media/gamestartup.mp3", Path(path).read_bytes())
            messagebox.showinfo("Game", "Startup music installed. Restart the game.")
        except Exception as e: messagebox.showerror("Game", str(e))

    def game_wallpaper(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp")])
        if not path: return
        try:
            import io
            root = self.game_root()
            layout = root / "resource/BackgroundLayout.txt"
            if not layout.exists(): raise ValueError("BackgroundLayout.txt not found. This game build needs a custom layout; no files changed.")
            tiles = []
            for line in layout.read_text(encoding="latin1").splitlines():
                m = re.match(r'^\s*"?([^"\s]+\.tga)"?\s+(?:scaled\s+)?(\d+)\s+(\d+)', line, re.I)
                if not m: continue
                rel = m[1].replace("\\", "/")
                if not rel.startswith("resource/"): rel = "resource/" + rel
                target = root / rel
                if root not in target.resolve().parents or not target.is_file(): raise ValueError("Missing or invalid tile: " + rel)
                with Image.open(target) as tile: w,h = tile.size
                tiles.append((rel,int(m[2]),int(m[3]),w,h))
            if not tiles: raise ValueError("Unsupported background layout; no files changed.")
            W=max(x+w for _,x,y,w,h in tiles); H=max(y+h for _,x,y,w,h in tiles)
            if W*H > 16000000: raise ValueError("Background layout is too large")
            with Image.open(path) as im: picture=ImageOps.fit(im.convert("RGB"),(W,H))
            for rel,x,y,w,h in tiles:
                buf=io.BytesIO(); picture.crop((x,y,x+w,y+h)).save(buf,format="TGA")
                self.game_write(rel,buf.getvalue())
            messagebox.showinfo("Game", "Wallpaper installed. Restart the game.")
        except Exception as e: messagebox.showerror("Game", str(e))

    def game_restore(self):
        from pathlib import Path
        import hashlib
        try:
            root=self.game_root()
            backup=Path(DATA_DIR)/"game_menu_backups"/hashlib.sha256(str(root).encode()).hexdigest()
            if not backup.exists(): raise ValueError("No game resource backups yet.")
            if not messagebox.askyesno("Game", "Restore all original menu resources?"): return
            for old in backup.rglob("*"):
                if not old.is_file(): continue
                rel=old.relative_to(backup); target=root/rel
                if old.name.endswith(".originally_missing"):
                    target=target.with_name(target.name[:-len(".originally_missing")])
                    if target.exists(): target.unlink()
                else:
                    target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(old,target)
            messagebox.showinfo("Game", "Original resources restored. Restart the game.")
        except Exception as e: messagebox.showerror("Game", str(e))

    def tab_appearance(self, f):
        p = self.panel(f, "PERSONALIZE YOUR LAUNCHER")
        p.pack(fill="x", pady=8)
        self.theme_var = tk.StringVar(value=self.ap["theme"])
        self.theme_combo = ttk.Combobox(p, textvariable=self.theme_var, state="readonly", values=list(self.THEMES)+list(self.ap["custom"]))
        self.theme_combo.pack(anchor="w", padx=12, pady=8)
        self.theme_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_appearance())
        self.btn(p, "CREATE CUSTOM THEME", self.custom_theme).pack(anchor="w", padx=12, pady=5)
        self.ap_vars = {}
        for key, label in [("wallpaper_on", "Show wallpaper"), ("adapt", "Adapt theme to wallpaper"), ("animations", "Animated tab transitions"), ("sounds", "Menu click sounds")]:
            v = tk.BooleanVar(value=self.ap[key]); self.ap_vars[key] = v
            tk.Checkbutton(p, text=label, variable=v, command=self.apply_appearance, bg=PANEL, fg=TXT, selectcolor=PANEL2, activebackground=PANEL).pack(anchor="w", padx=12, pady=4)
        self.btn(p, "CHOOSE JPG / PNG / WEBP / GIF", self.choose_wallpaper).pack(anchor="w", padx=12, pady=8)
        self.label(p, "Wallpaper aspect ratio / scaling").pack(anchor="w", padx=12)
        self.ap_vars["wallpaper_scale"] = tk.StringVar(value=self.ap["wallpaper_scale"])
        scale = ttk.Combobox(p, textvariable=self.ap_vars["wallpaper_scale"], state="readonly",
                             values=["Fill (crop)", "Fit (original ratio)", "Stretch", "16:9", "4:3", "21:9", "1:1"])
        scale.pack(anchor="w", padx=12, pady=5)
        scale.bind("<<ComboboxSelected>>", lambda e: self.apply_appearance())
        self.ap_vars["wallpaper_dim"] = tk.IntVar(value=self.ap["wallpaper_dim"])
        self.label(p, "Wallpaper dimming (0–100%)").pack(anchor="w", padx=12)
        dim = tk.Scale(p, from_=0, to=100, orient="horizontal", variable=self.ap_vars["wallpaper_dim"], bg=PANEL, fg=TXT, highlightthickness=0, length=280)
        dim.pack(anchor="w", padx=12)
        dim.bind("<ButtonRelease-1>", lambda e: self.apply_appearance())
        dim.bind("<KeyRelease>", lambda e: self.apply_appearance())

    def custom_theme(self):
        from tkinter import simpledialog
        name = simpledialog.askstring("Custom theme", "Theme name:", parent=self)
        if not name or name in self.THEMES: return
        color = colorchooser.askcolor(parent=self)[1]
        if not color: return
        self.ap["custom"][name] = color
        self.theme_combo.configure(values=list(self.THEMES)+list(self.ap["custom"]))
        self.theme_var.set(name); self.ap_vars["adapt"].set(False); self.apply_appearance()

    def choose_wallpaper(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.gif")])
        if not path: return
        try:
            with Image.open(path) as im:
                if im.format == "GIF" or getattr(im, "is_animated", False):
                    im.seek(0)
                im.verify()
        except Exception as e:
            messagebox.showerror("Wallpaper", str(e)); return
        self.ap["wallpaper"] = path
        self.ap_vars["wallpaper_on"].set(True); self.apply_appearance()

    def apply_appearance(self):
        self._clear_glass()
        self.ap.update({k:v.get() for k,v in self.ap_vars.items()})
        self.ap["theme"] = self.theme_var.get()
        accent = self.ap["custom"].get(self.ap["theme"], self.THEMES.get(self.ap["theme"], ACCENT))
        if self._wall_job is not None:
            self.after_cancel(self._wall_job); self._wall_job = None
        if self._wall_source is not None: self._wall_source.close(); self._wall_source = None
        self.wall_label.configure(image="")
        self._wall_image = None
        self._wall_preview_image = None
        if self.ap["wallpaper_on"] and self.ap["wallpaper"]:
            try:
                self._wall_source = Image.open(self.ap["wallpaper"])
                if self._wall_source.format == "GIF" or getattr(self._wall_source, "is_animated", False):
                    self._wall_source.seek(0)
                if self.ap["adapt"]:
                    colors = self._wall_source.convert("RGB").resize((64,64)).quantize(colors=6).convert("RGB")
                    rgb = max(colors.getcolors(4096), key=lambda x:x[0])[1]
                    accent = "#%02x%02x%02x" % tuple(int(95+c*.60) for c in rgb)
                # Render after the theme palette has been applied.
            except Exception as e:
                if self._wall_source is not None:
                    self._wall_source.close(); self._wall_source = None
                self.wall_label.configure(image="")
                self.set_status("Wallpaper unavailable: " + str(e))
        else:
            self.wall_label.configure(image="")
        self._theme_accent = accent
        rgb = tuple(int(accent[i:i+2],16) for i in (1,3,5))
        def tint(base, amount):
            return "#%02x%02x%02x" % tuple(int(int(base[i:i+2],16)*(1-amount)+c*amount) for i,c in zip((1,3,5),rgb))
        mapping = {BG:tint(BG,.13), PANEL:tint(PANEL,.19), PANEL2:tint(PANEL2,.15), TOPBAR:tint(TOPBAR,.10), ACCENT:accent}
        mapping.update({TXT:tint(TXT,.13), DIM:tint(DIM,.24), GREEN:tint(GREEN,.65), RED:tint(RED,.25)})
        self._palette = mapping
        def walk(w):
            for opt in ("bg", "fg", "activebackground", "activeforeground", "selectcolor", "insertbackground", "highlightbackground", "highlightcolor", "troughcolor", "selectbackground", "selectforeground"):
                try:
                    old=w.cget(opt); original=self._theme_map.get(old,old)
                    if original in mapping: w.configure(**{opt:mapping[original]})
                except tk.TclError: pass
            for child in w.winfo_children(): walk(child)
        walk(self)
        self.wall_label.configure(bg=mapping[BG])
        self.configure(bg=mapping[BG])
        self._theme_map = {v:k for k,v in mapping.items()}
        style = ttk.Style(self)
        style.configure("TCombobox", fieldbackground=mapping[PANEL2], background=mapping[PANEL], foreground=TXT)
        style.map("TCombobox", fieldbackground=[("readonly", mapping[PANEL2]), ("disabled", mapping[PANEL2])], foreground=[("readonly", TXT), ("disabled", DIM)], selectbackground=[("readonly", mapping[PANEL2])], selectforeground=[("readonly", TXT)])
        self.option_add("*TCombobox*Listbox.background", mapping[PANEL2])
        self.option_add("*TCombobox*Listbox.foreground", TXT)
        self.save()
        if self._wall_source is not None:
            self.update_idletasks()
            self.wall_frame(0)

    def _clear_glass(self):
        for w, layer in list(self._glass_layers.items()):
            try:
                if layer is not None:
                    layer.destroy()
                else:
                    opts = w._glass_original
                    w.configure(**opts)
                    del w._glass_original
                    w._glass_photo = None
            except tk.TclError: pass
        self._glass_layers.clear()
        self._wall_frame_rgb = None

    def _wall_resize(self, event):
        if event.widget is not self or self._wall_source is None: return
        if self._wall_resize_job is not None: self.after_cancel(self._wall_resize_job)
        self._wall_resize_job = self.after(100, self._wall_redraw)

    def _wall_redraw(self):
        self._wall_resize_job = None
        if self._wall_source is None: return
        if self._wall_job is not None:
            self.after_cancel(self._wall_job); self._wall_job = None
        self._clear_glass()
        self.update_idletasks()
        self.wall_frame(0)

    def _glass(self, frame):
        # Only frame backgrounds: never replace button text or alter widget geometry.
        def visit(w):
            if w is self.wall_label or w in self._glass_layers.values() or not w.winfo_ismapped(): return
            if isinstance(w, tk.Frame):
                x=w.winfo_rootx()-self.winfo_rootx(); y=w.winfo_rooty()-self.winfo_rooty()
                a,b=w.winfo_width(),w.winfo_height()
                if a>2 and b>2:
                    patch=frame.crop((x,y,x+a,y+b))
                    patch=Image.blend(patch, Image.new("RGB",patch.size,w.cget("bg")), .18)
                    layer=self._glass_layers.get(w)
                    if layer is None:
                        layer=tk.Label(w,bd=0,highlightthickness=0)
                        layer.place(x=0,y=0,relwidth=1,relheight=1); layer.lower()
                        self._glass_layers[w]=layer
                    if getattr(layer,"_photo",None) is not None and layer._photo.width()==a and layer._photo.height()==b:
                        layer._photo.paste(patch)
                    else:
                        layer._photo=ImageTk.PhotoImage(patch); layer.configure(image=layer._photo)
            for child in w.winfo_children(): visit(child)
        for child in self.winfo_children(): visit(child)

    def wall_frame(self, index):
        im=self._wall_source
        if im is None: return
        im.seek(index)
        frame=ImageEnhance.Brightness(im.convert("RGB")).enhance(1-max(0,min(100,self.ap.get("wallpaper_dim",50)))/100)
        size=(max(1,self.winfo_width()),max(1,self.winfo_height()))
        mode=self.ap.get("wallpaper_scale", "Fill (crop)")
        if mode == "Stretch": composed=frame.resize(size)
        elif mode == "Fill (crop)": composed=ImageOps.fit(frame,size)
        else:
            composed=Image.new("RGB",size,self.cget("bg"))
            if mode == "Fit (original ratio)": fitted=ImageOps.contain(frame,size)
            else:
                a,b=map(int,mode.split(":")); ratio=a/b
                w=min(size[0],max(1,int(size[1]*ratio))); h=min(size[1],max(1,int(w/ratio)))
                fitted=ImageOps.fit(frame,(w,h))
            composed.paste(fitted,((size[0]-fitted.width)//2,(size[1]-fitted.height)//2))
        self._wall_frame_rgb=composed
        if self._wall_image is not None and (self._wall_image.width(),self._wall_image.height())==size:
            self._wall_image.paste(composed)
        else:
            self._wall_image=ImageTk.PhotoImage(composed)
            self.wall_label.configure(image=self._wall_image)
        # Wallpaper uses placed frame layers only; never resize text labels.
        self._glass(composed)
        if getattr(im, "is_animated", False):
            delay = max(17, int(im.info.get("duration", 100)))
            self._wall_job = self.after(delay, lambda: self.wall_frame((index+1) % im.n_frames))

    def animate_tab(self, name):
        if not self.ap.get("animations"): return
        self._animation_token = getattr(self,"_animation_token",0)+1
        token=self._animation_token
        f=self.tabs[name]
        def step(i):
            if token!=self._animation_token: return
            f.pack_configure(padx=max(0,8-i*4))
            if i<2: self.after(16,lambda:step(i+1))
        step(0)

    def button_sound(self, event):
        w = event.widget
        if isinstance(w, (tk.Button, ttk.Button)) :
            if str(w.cget("state")) != "disabled" and 0 <= event.x < w.winfo_width() and 0 <= event.y < w.winfo_height():
                self.menu_sound(event)

    def menu_sound(self, event):
        if not self.ap.get("sounds"): return
        if sys.platform.startswith("win"):
            try:
                import winsound
                media=os.path.join(os.environ.get("WINDIR",r"C:\Windows"),"Media")
                for name in ("Windows Navigation Start.wav", "Windows Menu Command.wav"):
                    path=os.path.join(media,name)
                    if os.path.isfile(path):
                        winsound.PlaySound(path,winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_NODEFAULT)
                        break
            except Exception: pass


    def refresh_maps(self):
        folder=os.path.join(self.cs_dir(),"maps")
        names=sorted(os.path.splitext(n)[0] for n in os.listdir(folder) if n.lower().endswith(".bsp")) if os.path.isdir(folder) else []
        mode = self.match_mode.get() if hasattr(self, "match_mode") else "Classic"
        prefix = {"Bomb defusal": "de_", "Hostage rescue": "cs_", "Assassination": "as_"}.get(mode)
        if prefix:
            names = [n for n in names if n.lower().startswith(prefix)]
            if not self.map_var.get().lower().startswith(prefix):
                self.map_var.set(names[0] if names else "")
        self.map_combo.configure(values=names)
        self.update_map_picture()

    def map_image(self, name, size):
        if not name or os.path.basename(name)!=name: return None
        for folder in (os.path.join(DATA_DIR,"map_previews"),os.path.join(self.cs_dir(),"maps"),os.path.join(self.cs_dir(),"overviews")):
            for ext in (".png",".jpg",".jpeg",".bmp"):
                try:
                    with Image.open(os.path.join(folder,name+ext)) as im:
                        return ImageTk.PhotoImage(ImageOps.contain(im.convert("RGB"),size))
                except (OSError,ValueError): pass
        return None

    def update_map_picture(self):
        name=self.map_var.get()
        self._map_photo=self.map_image(name,(620,220))
        self.map_picture.configure(image=self._map_photo or "",text="" if self._map_photo else "No preview available for "+name)

    def map_gallery(self):
        win=tk.Toplevel(self); win.title("Map gallery"); win.configure(bg=BG)
        listing=tk.Listbox(win,bg=PANEL,fg=TXT,width=30,height=18,exportselection=False)
        listing.pack(side="left",fill="y",padx=8,pady=8)
        preview=tk.Label(win,bg=PANEL,fg=TXT,text="Hover over a map",width=36,height=12)
        preview.pack(side="left",padx=8,pady=8)
        for name in self.map_combo.cget("values"): listing.insert("end",name)
        def hover(e):
            if not listing.size(): return
            name=listing.get(listing.nearest(e.y))
            if getattr(win,"last_map",None)==name: return
            win.last_map=name; win.photo=self.map_image(name,(260,150))
            preview.configure(image=win.photo or "",text="" if win.photo else name+"\nNo screenshot",width=260 if win.photo else 36,height=150 if win.photo else 12)
        def select(e):
            if listing.curselection(): self.map_var.set(listing.get(listing.curselection()[0]))
        listing.bind("<Motion>",hover); listing.bind("<<ListboxSelect>>",select)
        def import_preview():
            name=self.map_var.get()
            if not name or os.path.basename(name)!=name: return
            path=filedialog.askopenfilename(parent=win,filetypes=[("Images","*.png *.jpg *.jpeg *.bmp")])
            if path:
                folder=os.path.join(DATA_DIR,"map_previews"); os.makedirs(folder,exist_ok=True)
                with Image.open(path) as im: im.convert("RGB").save(os.path.join(folder,name+".png"))
                win.last_map=None; self.update_map_picture()
        self.btn(win,"IMPORT SCREENSHOT",import_preview).pack(side="bottom",pady=8)

    def cs_dir(self):
        return os.path.join(self.cfg["game_dir"], "cstrike")

    def set_status(self, t):
        self.status.config(text=t)

    # ---------- model loading ----------
    def load_mdl(self, path, pose="weapon"):
        try:
            key = (path, os.path.getmtime(path), pose)
            if key not in self.mdl_cache:
                if len(self.mdl_cache) > 80:
                    self.mdl_cache.clear()
                self.mdl_cache[key] = MDL(path, pose)
            return self.mdl_cache[key], None
        except FileNotFoundError:
            return None, "Model file not found.\nSet your Half-Life folder in the PLAY tab."
        except Exception as e:
            return None, "Cannot read model:\n%s" % e

    def weapon_default(self, f):
        t = os.path.join(self.cs_dir(), "models", f + ".mdl")
        return t + ".orig" if os.path.exists(t + ".orig") else t

    def skins_for(self, f):
        out = []
        if os.path.isdir(SKINS_DIR):
            for root, dirs, files in os.walk(SKINS_DIR):
                names = {n.casefold() for n in files}
                for fn in sorted(files):
                    if not fn.casefold().startswith(f.casefold() + "__") or not fn.lower().endswith(".mdl"):
                        continue
                    if fn[-5:-4].lower() == "t" and (fn[:-5] + ".mdl").casefold() in names:
                        continue
                    out.append((fn[len(f)+2:-4], os.path.join(root, fn)))
        return out

    def player_path(self, n):
        return os.path.join(self.cs_dir(), "models", "player", n, n + ".mdl")

    # =================================================================
    #  PLAY
    # =================================================================
    def tab_play(self, f):
        p = self.panel(f, "GAME INSTALLATION")
        p.pack(fill="x", pady=6)
        row = tk.Frame(p, bg=PANEL); row.pack(fill="x", padx=10, pady=(0, 10))
        self.dir_var = tk.StringVar(value=self.cfg["game_dir"])
        self.entry(row, self.dir_var).pack(side="left", fill="x", expand=True, ipady=6)
        self.btn(row, "BROWSE", self.browse_dir).pack(side="left", padx=(6, 0))

        storage = self.panel(f, "SKIN STORAGE FOLDER")
        storage.pack(fill="x", pady=6)
        sr = tk.Frame(storage, bg=PANEL); sr.pack(fill="x", padx=10, pady=8)
        self.skin_dir_var = tk.StringVar(value=SKINS_DIR)
        self.entry(sr, self.skin_dir_var).pack(side="left", fill="x", expand=True, ipady=6)
        self.btn(sr, "BROWSE", self.browse_skin_storage).pack(side="left", padx=6)
        self.btn(sr, "APPLY", self.apply_skin_storage).pack(side="left")
        self.label(storage, "Select your inventory skins folder (not deleted skins or case skins).", fg=DIM).pack(anchor="w", padx=10, pady=(0,8))

        p2 = self.panel(f, "CUSTOM MAP LOADER")
        p2.pack(fill="x", pady=6)
        row = tk.Frame(p2, bg=PANEL); row.pack(fill="x", padx=10, pady=(0, 6))
        self.map_var = tk.StringVar(value=self.cfg["last_map"])
        self.map_combo = ttk.Combobox(row, textvariable=self.map_var)
        self.map_combo.pack(side="left", fill="x", expand=True, ipady=6)
        self.btn(row, "MAP GALLERY", self.map_gallery).pack(side="left", padx=6)
        self.btn(row, "IMPORT .BSP", self.import_map).pack(side="left", padx=(6, 0))
        self.label(p2, "Imported maps are copied to cstrike/maps. Select a map for Play With Bots.",
                   fg=DIM, font=("Arial", 8)).pack(anchor="w", padx=10, pady=(0, 8))

        p3 = self.panel(f, "PLAY AS")
        p3.pack(fill="x", pady=6)
        row = tk.Frame(p3, bg=PANEL); row.pack(fill="x", padx=10, pady=(0, 6))
        self.team_var = tk.StringVar(value=self.cfg["play_team"])
        for t, txt in (("T", "TERRORIST"), ("CT", "COUNTER-TERRORIST")):
            tk.Radiobutton(row, text=txt, variable=self.team_var, value=t, bg=PANEL, fg=TXT,
                           selectcolor=PANEL2, activebackground=PANEL, activeforeground=TXT,
                           font=("Arial", 10, "bold")).pack(side="left", padx=(0, 18))
        self.label(p3, "The loadout (playermodel + viewmodels) of this team is applied when you press PLAY.",
                   fg=DIM, font=("Arial", 8)).pack(anchor="w", padx=10, pady=(0, 8))

        match = self.panel(f, "MATCH SETTINGS (LOCAL GAME)")
        match.pack(fill="x", pady=6)
        opts = self.cfg["match"]
        self.match_mode = tk.StringVar(value=opts["mode"])
        self.match_bots = tk.StringVar(value=str(opts["bots"]))
        self.match_money = tk.StringVar(value=str(opts["money"]))
        self.match_steps = tk.BooleanVar(value=opts["footsteps"])
        r = tk.Frame(match, bg=PANEL); r.pack(fill="x", padx=10, pady=4)
        self.label(r, "Game mode").pack(side="left", padx=4)
        self.match_combo = ttk.Combobox(r, textvariable=self.match_mode, state="readonly", width=19,
            values=["Classic", "Bomb defusal", "Hostage rescue", "Assassination"])
        self.match_combo.pack(side="left", padx=4)
        self.label(r, "Bots (0–31)").pack(side="left", padx=8)
        self.bot_spin = tk.Spinbox(r, from_=0, to=31, textvariable=self.match_bots, width=5)
        self.bot_spin.pack(side="left")
        self.label(r, "Starting money ($)").pack(side="left", padx=8)
        self.money_spin = tk.Spinbox(r, from_=800, to=16000, increment=100, textvariable=self.match_money, width=7)
        self.money_spin.pack(side="left")
        r = tk.Frame(match, bg=PANEL); r.pack(fill="x", padx=10, pady=(0, 5))
        tk.Checkbutton(r, text="Footstep sounds", variable=self.match_steps, bg=PANEL, fg=TXT,
                       selectcolor=PANEL2, activebackground=PANEL).pack(side="left")
        self.label(r, "Bots require a bot-enabled game; settings apply to local maps.",
                   fg=DIM, font=("Arial", 8)).pack(side="left", padx=12)
        self.match_combo.bind("<<ComboboxSelected>>", lambda e: self.match_update())

        self.btn(match, "PLAY WITH BOTS", lambda: self.play(local_match=True), GREEN).pack(anchor="e", padx=10, pady=8)

        p4 = self.panel(f, "NEWS")
        p4.pack(fill="both", expand=True, pady=6)
        self.label(p4, "A New Horizon", font=("Arial", 14, "bold")).pack(anchor="w", padx=12, pady=(4, 2))
        self.label(p4, "Equip weapons in the INVENTORY, paint your own in the SKIN MAKER,\n"
                       "tune video and effects, then press PLAY.", fg=DIM, justify="left").pack(anchor="w", padx=12)

        self.map_picture = tk.Label(p4, bg=PANEL, fg=TXT, text="Select a map to preview")
        self.map_picture.pack(anchor="w", padx=12, pady=8)
        self.map_var.trace_add("write", lambda *a: self.update_map_picture())
        self.match_update()

    def match_update(self):
        self.refresh_maps()

    def browse_skin_storage(self):
        folder = filedialog.askdirectory(parent=self, initialdir=SKINS_DIR, title="Select inventory skins folder")
        if folder:
            self.skin_dir_var.set(folder)
            self.apply_skin_storage()

    def apply_skin_storage(self):
        global SKINS_DIR
        raw = self.skin_dir_var.get().strip()
        if not raw or not os.path.isdir(raw):
            messagebox.showerror("Skin storage", "Select an existing folder.", parent=self)
            return
        folder = os.path.abspath(raw)
        for name in ("skins", "inv_skins", "inventory_skins"):
            child = os.path.join(folder, name)
            if os.path.isdir(child):
                folder = child
                break
        if os.path.basename(folder).casefold() in ("launcher_data", "case_skins", "removed_skins", "deleted_skins", "game_menu_backups"):
            messagebox.showerror("Skin storage", "Select the inventory skins subfolder directly.", parent=self)
            return
        SKINS_DIR = folder
        self.skin_dir_var.set(folder)
        self.cfg["skin_storage_dir"] = folder
        self.inv_built = False
        self.mdl_cache.clear()
        self.save()
        messagebox.showinfo("Skin storage", "Folder saved. Open INVENTORY to rescan your skins.", parent=self)

    def browse_dir(self):
        d = filedialog.askdirectory(title="Select Half-Life folder (contains cstrike.exe)")
        if d:
            self.dir_var.set(d)
            self.cfg["game_dir"] = d
            self.mdl_cache.clear()
            self.thumbs.clear()
            self.inv_built = False
            self._scene_cache.clear()
            self.refresh_maps()

    def import_map(self):
        src = filedialog.askopenfilename(filetypes=[("GoldSrc map", "*.bsp")])
        if not src:
            return
        dst = os.path.join(self.cs_dir(), "maps")
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(src, dst)
        self.map_var.set(os.path.splitext(os.path.basename(src))[0])
        self.refresh_maps()
        self.set_status("Map imported: " + os.path.basename(src))

    # =================================================================
    #  INVENTORY  (CS2-style loadout screen, real game models)
    # =================================================================
    def tab_inventory(self, f):
        self.inv_team = "T"
        self.sel = None
        self.strip_mode = ("filter", "All Items")
        self.thumbs, self.thumb_q, self.thumb_wait = {}, [], {}
        self.thumb_job = False
        self._hover_job = None
        self._inv_fp_selected = None
        self.slot_frames, self.card_frames = {}, []
        self._blank = {}

        head = tk.Frame(f, bg=BG); head.pack(fill="x", pady=(0, 6))
        self.team_lbl = {}
        for t, txt, col in (("T", "EQUIP T", T_COL), ("CT", "EQUIP CT", CT_COL)):
            l = tk.Label(head, text=txt, font=("Arial", 11, "bold"), padx=26, pady=7, cursor="hand2",
                         bg=PANEL2, fg=DIM)
            l.pack(side="left", padx=(0, 4))
            l.bind("<Button-1>", lambda e, t=t: self.set_inv_team(t))
            self.team_lbl[t] = (l, col)

        self.load_area = tk.Frame(f, bg=BG, height=430)
        self.load_area.pack(fill="x")
        self.load_area.pack_propagate(False)
        self.eq_col = tk.Frame(self.load_area, bg=BG, width=84)
        self.eq_col.pack(side="left", fill="y", padx=(0, 8))
        view_col = tk.Frame(self.load_area, bg=BG)
        view_col.pack(side="left", fill="y", padx=(0, 8))
        self.inv_view = Viewer(view_col, 330, 330)
        self.inv_view.pack()
        title_row = tk.Frame(view_col, bg=BG)
        title_row.pack(fill="x", pady=(6, 0))
        self.inv_name = self.label(title_row, "", bg=BG, font=("Arial", 14, "bold"))
        self.inv_name.pack(side="left", anchor="w")
        self.inv_sub = self.label(view_col, "", bg=BG, fg=DIM, font=("Arial", 9))
        self.inv_sub.pack(anchor="w")
        brow = tk.Frame(view_col, bg=BG); brow.pack(anchor="w", pady=4)
        self.equip_btn = self.btn(brow, "EQUIP", self.equip_selected, GREEN, size=9, pad=(16, 5))
        self.equip_btn.pack(side="left", padx=(0, 4))
        self.btn(brow, "SKIN MAKER", self.to_skin_maker, size=9, pad=(10, 5)).pack(side="left", padx=2)
        self.btn(brow, "IMPORT .MDL", self.import_item, size=9, pad=(10, 5)).pack(side="left", padx=2)
        bar_remove = tk.Frame(view_col, bg=BG)
        self.btn(bar_remove, "REMOVE SKIN", self.remove_inventory_skin, size=9).pack(side="left")
        bar_remove.pack(anchor="w")
        self.weap_col = tk.Frame(self.load_area, bg=BG)
        self.weap_col.pack(side="left", fill="y")
        self.oth_col = tk.Frame(self.load_area, bg=BG)
        self.oth_col.pack(side="right", fill="y", padx=(8, 0))
        self.inv_fp_panel = tk.Frame(self.load_area, bg=PANEL2, width=260)
        self.inv_fp_panel.pack(side="left", fill="both", expand=True, padx=8)
        self.label(self.inv_fp_panel, "IN-GAME VIEW", bg=PANEL2, fg=DIM).pack(pady=8)
        self.inv_fp_label = tk.Label(self.inv_fp_panel, bg=PANEL2, fg=DIM,
                                     text="Hover over a weapon", wraplength=220)
        self.inv_fp_label.pack(fill="both", expand=True)


        bar = tk.Frame(f, bg=BG); bar.pack(fill="x", pady=(8, 4))
        self.filter_var = tk.StringVar(value="All Items")
        cb = ttk.Combobox(bar, textvariable=self.filter_var, values=FILTERS, state="readonly", width=24)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self.set_strip_mode(("filter", self.filter_var.get())))
        self.sort_var = tk.StringVar(value="Quality")
        sb = ttk.Combobox(bar, textvariable=self.sort_var, values=["Quality", "Name"], state="readonly", width=12)
        sb.pack(side="right")
        sb.bind("<<ComboboxSelected>>", lambda e: self.strip_build())
        self.label(bar, "Sort", bg=BG, fg=DIM).pack(side="right", padx=6)

        wrap = tk.Frame(f, bg=PANEL2, highlightbackground="#3a444e", highlightthickness=1)
        wrap.pack(fill="both", expand=True)
        self.strip_canvas = tk.Canvas(wrap, bg=PANEL2, highlightthickness=0, height=190)
        hs = ttk.Scrollbar(wrap, orient="horizontal", command=self.strip_canvas.xview)
        self.strip_canvas.configure(xscrollcommand=hs.set)
        self.strip_canvas.pack(side="top", fill="both", expand=True)
        hs.pack(side="bottom", fill="x")
        self.strip_inner = tk.Frame(self.strip_canvas, bg=PANEL2)
        self.strip_canvas.create_window((0, 0), window=self.strip_inner, anchor="nw")
        self._wheel(self.strip_canvas)
        self._wheel(self.strip_inner)
        self.inv_built = False

    def _wheel(self, w):
        w.bind("<MouseWheel>", lambda e: self.strip_canvas.xview_scroll(-1 if e.delta > 0 else 1, "units"))
        w.bind("<Button-4>", lambda e: self.strip_canvas.xview_scroll(-1, "units"))
        w.bind("<Button-5>", lambda e: self.strip_canvas.xview_scroll(1, "units"))

    # ----- items -----
    def weapon_item(self, w, path=None):
        skin = None
        if path:
            skin = os.path.basename(path)[len(w[0]) + 2:-4] if "__" in os.path.basename(path) else os.path.basename(path)[:-4]
        return dict(kind="weapon", file=w[0], path=path, title=w[1], alias=w[2], cat=w[4], skin=skin,
                    load=path or self.weapon_default(w[0]), quality="custom" if path else "default")

    def model_item(self, key):
        return dict(kind="model", key=key, title=MODEL_NAMES.get(key, key + " (custom)"), alias="",
                    cat="PLAYERMODELS", skin=key.split("__", 1)[1] if "__" in key else None, path=None, load=self.player_path(key), quality="custom" if "__" in key else "default")

    def equipped_item(self, w):
        p = self.cfg["loadout"][self.inv_team].get(w[0])
        return self.weapon_item(w, p if p and os.path.exists(p) else None)

    def is_equipped(self, it):
        lo = self.cfg["loadout"]
        if it["kind"] == "weapon":
            return lo[self.inv_team].get(it["file"]) == it["path"]
        return lo[self.inv_team + "_model"] == it["key"]

    def team_weapons(self):
        return [w for w in WEAPONS if has_team(self.inv_team, w[3])]

    def team_models(self):
        keys = [k for k, _n, t in PLAYER_MODELS if t == self.inv_team]
        base = os.path.join(self.cs_dir(), "models", "player")
        if os.path.isdir(base):
            known = set(MODEL_NAMES)
            keys += [d for d in sorted(os.listdir(base))
                     if d not in known and d != "vip" and os.path.isdir(os.path.join(base, d))
                     and (d.split("__", 1)[0] not in known or d.split("__", 1)[0] in keys)]
        return keys

    # ----- thumbnails (rendered in the background, one per idle tick) -----
    def get_thumb(self, label, path, w, h, kind):
        try:
            mt = os.path.getmtime(path)
        except OSError:
            mt = None
        key = (path, mt, w, h, kind)
        if key in self.thumbs:
            label.config(image=self.thumbs[key])
            label.image = self.thumbs[key]
            return
        if (w, h) not in self._blank:
            self._blank[(w, h)] = ImageTk.PhotoImage(Image.new("RGB", (w, h), SLOT_RGB))
        label.config(image=self._blank[(w, h)])
        label.image = self._blank[(w, h)]
        if key not in self.thumb_wait:
            self.thumb_wait[key] = []
            self.thumb_q.append(key)
        self.thumb_wait[key].append(label)
        if not self.thumb_job:
            self.thumb_job = True
            self.after(10, self._thumb_step)

    def _thumb_step(self):
        if not self.thumb_q:
            self.thumb_job = False
            return
        if not self.tabs["INVENTORY"].winfo_ismapped():
            self.after(150, self._thumb_step)
            return
        key = self.thumb_q.pop(0)
        path, _mt, w, h, kind = key
        labels = [l for l in self.thumb_wait.pop(key, []) if l.winfo_exists()]
        if not labels:
            self.after(1, self._thumb_step)
            return
        try:
            ph = ImageTk.PhotoImage(self.render_thumb(path, w, h, kind))
            self.thumbs[key] = ph
            for l in labels:
                try:
                    l.config(image=ph)
                    l.image = ph
                except tk.TclError:
                    pass
        except Exception:
            pass
        self.after(5, self._thumb_step)

    def render_thumb(self, path, w, h, kind):
        player = kind.startswith("player")
        m, _err = self.load_mdl(path, "player" if player else "weapon")
        if m is None:
            img = Image.new("RGB", (w, h), SLOT_RGB)
            ImageDraw.Draw(img).text((6, h // 2 - 5), "no model", fill=(110, 122, 134))
            return img
        if player:
            img = m.render(w, h, -math.pi / 2 + 0.45, 0.02, 1.0, ss=2, bg=SLOT_RGB, fit=True, margin=0.04)
        else:
            img = m.render(w, h, 0.22, 0.08, 1.0, ss=2, hide_hands=True, bg=SLOT_RGB, fit=True, margin=0.06)
        return img

    # ----- building the screen -----
    def inv_refresh(self):
        self.set_inv_team(self.inv_team)
        self.inv_built = True

    def set_inv_team(self, t):
        if self._hover_job:
            self.after_cancel(self._hover_job)
            self._hover_job = None
        self._inv_fp_selected = None
        self.inv_fp_clear()
        self.inv_team = t
        for k, (l, col) in self.team_lbl.items():
            l.config(bg=col if k == t else PANEL2, fg="#10141a" if k == t else DIM)
        self.sel = None
        self.strip_mode = ("filter", "All Items")
        self.filter_var.set("All Items")
        self.inv_build()
        self.strip_build()
        self.show_item(None)

    def inv_build(self):
        t = self.inv_team
        col = T_COL if t == "T" else CT_COL
        for fr in (self.eq_col, self.weap_col, self.oth_col):
            for ch in fr.winfo_children():
                ch.destroy()
        self.slot_frames = {}
        # playermodel + equipment slots
        mi = self.model_item(self.cfg["loadout"][t + "_model"])
        self.make_slot(self.eq_col, "__model__", mi, 76, 92, (68, 66), "player", mi["title"], col)
        for w in self.team_weapons():
            if w[4] in EQUIP_CATS:
                self.make_slot(self.eq_col, w[0], self.equipped_item(w), 76, 50, (68, 28), "weapon", w[1], col)
        # weapon columns
        for title, cats in GROUPS:
            c = tk.Frame(self.weap_col, bg=BG)
            c.pack(side="left", padx=4, anchor="n")
            tk.Label(c, text=title, bg=BG, fg=DIM, font=("Arial", 8, "bold")).pack(anchor="w", pady=(0, 3))
            for w in self.team_weapons():
                if w[4] in cats:
                    self.make_slot(c, w[0], self.equipped_item(w), 158, 52, (152, 32), "weapon", w[1], col)
        # the other team, dimmed (click to switch)
        other = "CT" if t == "T" else "T"
        ocol = CT_COL if other == "CT" else T_COL
        oc = tk.Frame(self.oth_col, bg=BG, width=200)
        oc.pack(fill="y")
        tl = tk.Label(oc, text="EQUIP " + other, bg=BG, fg=DIM, font=("Arial", 11, "bold"), cursor="hand2")
        tl.pack(pady=(4, 2))
        il = tk.Label(oc, bg=BG, cursor="hand2")
        il.pack()
        okey = self.cfg["loadout"][other + "_model"]
        self.get_thumb(il, self.player_path(okey), 200, 330, "player_dim")
        for wdg in (oc, tl, il):
            wdg.bind("<Button-1>", lambda e, o=other: self.set_inv_team(o))
        tk.Frame(oc, bg=ocol, height=3).pack(fill="x", side="bottom")

    def make_slot(self, parent, key, item, w, h, tsize, kind, name, teamcol):
        eq_custom = item["kind"] == "weapon" and item["path"]
        fr = tk.Frame(parent, bg=SLOT_BG, width=w, height=h, cursor="hand2",
                      highlightthickness=1, highlightbackground="#3b4650")
        fr.pack(pady=(0, 3))
        fr.pack_propagate(False)
        tk.Frame(fr, bg=EQUIPPED_COL if eq_custom else teamcol, height=3).pack(side="bottom", fill="x")
        shown = name if not eq_custom else "%s \u2022 %s" % (name, item["skin"])
        nl = tk.Label(fr, text=shown[:30 if w > 100 else 12], bg=SLOT_BG, fg=DIM, font=("Arial", 7))
        nl.pack(side="bottom")
        il = tk.Label(fr, bg=SLOT_BG, bd=0)
        il.pack(expand=True)
        self.get_thumb(il, item["load"], tsize[0], tsize[1], kind)
        for wdg in (fr, nl, il):
            wdg.bind("<Button-1>", lambda e, k=key: self.select_slot(k))
            wdg.bind("<Enter>", lambda e, it=item: self.hover_in(it))
            wdg.bind("<Leave>", lambda e: self.hover_out())
        self.slot_frames[key] = fr
        return fr

    def select_slot(self, key):
        if key == "__model__":
            it = self.model_item(self.cfg["loadout"][self.inv_team + "_model"])
            label = "Slot: Playermodel"
        else:
            w = WEAPON_BY_FILE[key]
            it = self.equipped_item(w)
            label = "Slot: " + w[1]
        self.filter_var.set(label)
        self.strip_mode = ("slot", key)
        self.sel = it
        self.strip_build()
        self.show_item(it)

    def set_strip_mode(self, mode):
        self.strip_mode = mode
        self.strip_build()

    def highlight(self):
        for k, fr in self.slot_frames.items():
            on = self.sel is not None and (
                (k == "__model__" and self.sel["kind"] == "model") or
                (self.sel["kind"] == "weapon" and k == self.sel["file"]))
            fr.config(highlightbackground=ACCENT if on else "#3b4650", highlightthickness=2 if on else 1)
        for it, fr in self.card_frames:
            on = self.sel is not None and it["kind"] == self.sel["kind"] and it.get("file") == self.sel.get("file") \
                and it["path"] == self.sel["path"] and it.get("key") == self.sel.get("key")
            fr.config(highlightbackground=ACCENT if on else "#3b4650", highlightthickness=2 if on else 1)

    # ----- bottom strip -----
    def strip_items(self):
        mode, val = self.strip_mode
        items = []
        weapons = WEAPONS if mode == "filter" and val in ("All Items", "Custom Skins") else self.team_weapons()
        if mode == "slot":
            if val == "__model__":
                return [self.model_item(k) for k in self.team_models()]
            weapons = [w for w in weapons if w[0] == val]
        elif val in FILTER_CATS:
            weapons = [w for w in weapons if w[4] in FILTER_CATS[val]]
        elif val == "Playermodels":
            weapons = []
        for w in weapons:
            if w in self.team_weapons():
                items.append(self.weapon_item(w, None))
            items += [self.weapon_item(w, p) for _n, p in self.skins_for(w[0])]
        if val == "Custom Skins":
            items = [i for i in items if i["quality"] == "custom"]
        if mode == "filter" and val in ("All Items", "Playermodels", "Custom Skins"):
            keys = self.team_models()
            if val in ("All Items", "Custom Skins"):
                base = os.path.join(self.cs_dir(), "models", "player")
                if os.path.isdir(base):
                    keys += [k for k in sorted(os.listdir(base)) if "__" in k and k not in keys and os.path.isfile(self.player_path(k))]
            items += [self.model_item(k) for k in keys if val != "Custom Skins" or "__" in k]
        if self.sort_var.get() == "Name":
            items.sort(key=lambda i: (i["title"].lower(), i["skin"] or ""))
        else:
            items.sort(key=lambda i: 0 if i["quality"] == "custom" else 1)
        return items

    def strip_build(self):
        for ch in self.strip_inner.winfo_children():
            ch.destroy()
        self.card_frames = []
        for it in self.strip_items():
            self.make_card(it)
        self.strip_inner.update_idletasks()
        self.strip_canvas.configure(scrollregion=self.strip_canvas.bbox("all"))
        self.strip_canvas.xview_moveto(0)
        self.highlight()

    def make_card(self, it):
        eq = self.is_equipped(it)
        bar = EQUIPPED_COL if eq else (CUSTOM_COL if it["quality"] == "custom" else "#4b5a69")
        fr = tk.Frame(self.strip_inner, bg=SLOT_BG, width=160, height=170, cursor="hand2",
                      highlightthickness=1, highlightbackground="#3b4650")
        fr.pack(side="left", padx=4, pady=8)
        fr.pack_propagate(False)
        tk.Frame(fr, bg=bar, height=4).pack(side="bottom", fill="x")
        sub = (it["skin"] or "Default") if it["kind"] == "weapon" else "Playermodel"
        if eq:
            sub += "  \u2605 EQUIPPED"
        sl = tk.Label(fr, text=sub, bg=SLOT_BG, fg=EQUIPPED_COL if eq else DIM, font=("Arial", 8))
        sl.pack(side="bottom", pady=(0, 3))
        nl = tk.Label(fr, text=it["title"], bg=SLOT_BG, fg=TXT, font=("Arial", 9, "bold"), wraplength=150)
        nl.pack(side="bottom")
        il = tk.Label(fr, bg=SLOT_BG, bd=0)
        il.pack(pady=(6, 0))
        if it["kind"] == "model":
            self.get_thumb(il, it["load"], 150, 100, "player")
        else:
            self.get_thumb(il, it["load"], 150, 100, "weapon")
        for wdg in (fr, nl, sl, il):
            wdg.bind("<Button-1>", lambda e, i=it: self.pick_card(i))
            wdg.bind("<Double-Button-1>", lambda e, i=it: self.equip(i))
            wdg.bind("<Enter>", lambda e, i=it: self.hover_in(i))
            wdg.bind("<Leave>", lambda e: self.hover_out())
            self._wheel(wdg)
        self.card_frames.append((it, fr))

    def pick_card(self, it):
        self.sel = it
        self.show_item(it)
        self.highlight()

    # ----- preview / hover -----
    def show_item(self, it):
        """Show an item in the big viewer; None = the team's playermodel."""
        if it is None:
            it = self.model_item(self.cfg["loadout"][self.inv_team + "_model"])
            shown_sel = False
        else:
            shown_sel = True
        pose = "player" if it["kind"] == "model" else "weapon"
        m, err = self.load_mdl(it["load"], pose)
        self.inv_view.set_model(m, err or "", "player" if pose == "player" else "weapon")
        self.inv_name.config(text=it["title"])
        sub = []
        if it.get("alias"):
            sub.append("Also known as " + it["alias"])
        if it["kind"] == "weapon":
            sub.append(("Skin: " + it["skin"]) if it["skin"] else "Default viewmodel")
        else:
            sub.append("Playermodel \u2022 " + ("Terrorist" if self.inv_team == "T" else "Counter-Terrorist"))
        self.inv_sub.config(text="   \u2022   ".join(sub))
        if shown_sel and it["kind"] == "weapon":
            self._inv_fp_selected = it
        self.inv_fp_restore()
        if shown_sel and self.is_equipped(it):
            self.equip_btn.config(text="\u2605 EQUIPPED", bg=PANEL)
        else:
            self.equip_btn.config(text="EQUIP " + self.inv_team, bg=GREEN)

    def hover_in(self, it):
        if self._hover_job:
            self.after_cancel(self._hover_job)
        self._hover_job = self.after(110, lambda: self.hover_show(it))

    def hover_show(self, it):
        self._hover_job = None
        pose = "player" if it["kind"] == "model" else "weapon"
        m, err = self.load_mdl(it["load"], pose)
        self.inv_view.set_model(m, err or "", pose)
        self.inv_name.config(text=it["title"])
        if pose == "weapon":
            self.inv_fp_render(m)
        else:
            self.inv_fp_restore()

    def inv_fp_restore(self):
        if self._inv_fp_selected is None:
            self.inv_fp_clear()
        else:
            m, _ = self.load_mdl(self._inv_fp_selected["load"], "weapon")
            self.inv_fp_render(m)

    def inv_fp_render(self, m):
        self.inv_fp_clear()
        if m is not None:
            try:
                width = max(120, min(640, self.inv_fp_panel.winfo_width() - 12))
                ratio = max(0.5, min(3.0, int(self.w_var.get()) / max(1, int(self.h_var.get()))))
                height = max(60, min(350, int(width / ratio)))
                image = m.render(width, height, 0, 0, ss=1.0, bg=(72, 76, 80), first_person=True)
                self.inv_fp_label._photo = ImageTk.PhotoImage(image)
                self.inv_fp_label.configure(image=self.inv_fp_label._photo, text="")
            except Exception:
                self.inv_fp_label.configure(text="Preview unavailable")

    def inv_fp_clear(self):
        self.inv_fp_label.configure(image="", text="Hover over a weapon")
        self.inv_fp_label._photo = None

    def inv_hover_reset(self):
        self._hover_job = None
        self.show_item(self.sel)

    def hover_out(self):
        if self._hover_job:
            self.after_cancel(self._hover_job)
        self._hover_job = self.after(220, self.inv_hover_reset)

    # ----- equip / import -----
    def remove_inventory_skin(self, sell=False):
        it = self.sel
        if not it or it.get('quality') != 'custom':
            messagebox.showinfo('Remove skin', 'Select a custom skin first. Default skins are protected.'); return
        path = it.get('path') or it.get('load')
        root = SKINS_DIR if it['kind'] == 'weapon' else os.path.join(self.cs_dir(), 'models', 'player')
        if not path or os.path.commonpath([os.path.realpath(root), os.path.realpath(path)]) != os.path.realpath(root):
            messagebox.showerror('Remove skin', 'Skin is outside the custom skin folder.'); return
        sell = False
        if not sell and not messagebox.askyesno('Remove skin', 'Remove '+os.path.basename(path)+' from inventory? Equipped copies will revert to default.'):
            return
        try:
            self.remove_skin_files(path)
            lo = self.cfg['loadout']
            for team, default in [('T','terror'), ('CT','urban')]:
                for key, value in list(lo[team].items()):
                    if value and os.path.normcase(os.path.abspath(value)) == os.path.normcase(os.path.abspath(path)):
                        del lo[team][key]
                if it['kind'] == 'model' and lo[team+'_model'] == it['key']:
                    lo[team+'_model'] = default
            if it['kind'] == 'model':
                try: os.rmdir(os.path.dirname(path))
                except OSError: pass
            self.save(); self.mdl_cache.clear(); self.thumbs.clear()
            self.inv_built = False; self.inv_refresh()
            self.set_status('Removed custom skin')
        except OSError as e: messagebox.showerror('Remove skin', str(e))

    def remove_skin_files(self, path):
        # Move to a recovery folder rather than permanently deleting files.
        import tempfile
        root = os.path.join(DATA_DIR, 'removed_skins')
        os.makedirs(root, exist_ok=True)
        folder = tempfile.mkdtemp(prefix='skin_', dir=root)
        moved = []
        try:
            for src in (path, path[:-4]+'T.mdl'):
                if os.path.isfile(src):
                    dst = os.path.join(folder, os.path.basename(src))
                    shutil.move(src, dst); moved.append((src,dst))
        except OSError:
            for src,dst in reversed(moved): shutil.move(dst,src)
            raise

    def equip_selected(self):
        if self.sel:
            self.equip(self.sel)

    def equip(self, it):
        t = self.inv_team
        if it["kind"] == "weapon":
            if it["path"]:
                self.cfg["loadout"][t][it["file"]] = it["path"]
            else:
                self.cfg["loadout"][t].pop(it["file"], None)
        else:
            self.cfg["loadout"][t + "_model"] = it["key"]
        self.save()
        self.sel = it
        self.set_status("Equipped %s (%s)" % (it["title"] + (" - " + it["skin"] if it.get("skin") else ""), t))
        self.inv_build()
        self.strip_build()
        self.show_item(it)

    def import_item(self):
        src = filedialog.askopenfilename(title="Select .mdl", filetypes=[("GoldSrc model", "*.mdl")])
        if not src:
            return
        name = os.path.splitext(os.path.basename(src))[0]
        it = self.sel
        if it and it["kind"] == "weapon":
            shutil.copy2(src, os.path.join(SKINS_DIR, "%s__%s.mdl" % (it["file"], name)))
        else:
            dst = os.path.join(self.cs_dir(), "models", "player", name)
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(src, os.path.join(dst, name + ".mdl"))
            tsrc = src[:-4] + "T.mdl"
            if os.path.exists(tsrc):
                shutil.copy2(tsrc, os.path.join(dst, name + "T.mdl"))
        self.strip_build()
        self.set_status("Imported " + name)

    def to_skin_maker(self):
        it = self.sel
        if it:
            self.show("SKIN MAKER")
            if it["kind"] == "model":
                self.sm_switch("Playermodels")
                self.sm_weapon_var.set(it["title"])
                self.sm_open(it["load"], it["key"], "player")
            else:
                self.sm_switch("Weapons")
                self.sm_weapon_var.set(it["title"])
                self.sm_open(it["load"], it["file"])

    # =================================================================
    #  SKIN MAKER
    # =================================================================
    def tab_skin(self, f):
        self.sm_model = None
        self.sm_gif = None
        self.sm_file = None
        self.sm_ti = 0
        self.sm_img = self.sm_orig = None
        self.sm_undo = []
        self.sm_zoom = 2
        self.col1, self.col2 = "#d02020", "#202020"
        self.stk_orig = self.stk_src = None
        self.stk_pos = (128, 128)
        self.tool_var = tk.StringVar(value="Brush")
        self.size_var = tk.IntVar(value=8)
        self.opa_var = tk.IntVar(value=100)
        self.uv_var = tk.BooleanVar(value=True)
        self.stk_size = tk.IntVar(value=30)
        self.stk_rot = tk.IntVar(value=0)
        self.stk_opa = tk.IntVar(value=100)
        self.stk_white = tk.BooleanVar(value=False)
        self.pat_var = tk.StringVar(value="Camo")
        self.pat_str = tk.IntVar(value=100)
        self.pat_size = tk.IntVar(value=35)
        self.pat_opacity = tk.IntVar(value=100)
        self.pat_matte = tk.BooleanVar(value=False)
        self.pat_reflect = tk.BooleanVar(value=False)
        self.pat_reflect_strength = tk.IntVar(value=60)
        self.pat_wire = tk.BooleanVar(value=False)
        self.pat_wire_width = tk.IntVar(value=1)
        self.pat_wire_color = "#ffffff"
        self.pat_seed = tk.StringVar(value=str(int(time.time()) % 1000000000))
        self._last = None

        left = self.panel(f); left.pack(side="left", fill="y")
        self.sm_mode = tk.StringVar(value="Weapons")
        modes = tk.Frame(left, bg=PANEL); modes.pack(fill="x", padx=8, pady=5)
        for mode in ("Weapons", "Playermodels"):
            self.btn(modes, mode.upper(), lambda m=mode: self.sm_switch(m), size=9, pad=(7,5)).pack(side="left", padx=2)
        self.sm_team = tk.StringVar(value="All teams")
        self.sm_category = tk.StringVar(value="Rifles")
        self.sm_weapon_var = tk.StringVar()
        for label, var, vals in (("TEAMS", self.sm_team, ["All teams", "Counter-terrorist", "Terrorist", "Special"]),
                                 ("WEAPONS / CATEGORY", self.sm_category, ["All weapons", "Rifles", "Pistols", "SMGs", "Snipers", "Grenades", "Shotguns", "Machine guns", "Knife", "Special: C4"])):
            self.label(left, label, fg=DIM, font=("Arial", 9, "bold")).pack(anchor="w", padx=10)
            cb = ttk.Combobox(left, textvariable=var, values=vals, state="readonly", width=30)
            cb.pack(padx=10, pady=(0,3))
            cb.bind("<<ComboboxSelected>>", lambda e: self.sm_filter(True))
            if var is self.sm_category: self.sm_cat_cb = cb
            else: self.sm_team_cb = cb
        self.sm_choice = ttk.Combobox(left, textvariable=self.sm_weapon_var, state="readonly", width=30)
        self.sm_choice.pack(padx=10)
        self.sm_choice.bind("<<ComboboxSelected>>", lambda e: self.sm_load_weapon())
        self.sm_filter(False)
        row = tk.Frame(left, bg=PANEL); row.pack(fill="x", padx=10, pady=4)
        self.btn(row, "LOAD .MDL...", self.sm_load_file, size=8, pad=(8, 4)).pack(side="left")
        self.label(left, "TEXTURE", fg=DIM, font=("Arial", 9, "bold")).pack(anchor="w", padx=10, pady=(6, 2))
        self.sm_tex_var = tk.StringVar()
        self.sm_tex_cb = ttk.Combobox(left, textvariable=self.sm_tex_var, state="readonly", width=30)
        self.sm_tex_cb.pack(padx=10)
        self.sm_tex_cb.bind("<<ComboboxSelected>>", lambda e: self.sm_pick_texture(self.sm_tex_cb.current()))
        tk.Checkbutton(left, text="Show UV wireframe", variable=self.uv_var, command=self.sm_draw_uv,
                       bg=PANEL, fg=TXT, selectcolor=PANEL2, activebackground=PANEL,
                       activeforeground=TXT).pack(anchor="w", padx=8, pady=4)

        self.btn(left, "COPY TEXTURE TO ALL (NO HANDS)", self.sm_copy_all, size=9).pack(fill="x", padx=8, pady=4)
        self.btn(left, "UNDO COPY ALL", self.sm_copy_undo, size=9).pack(fill="x", padx=8, pady=2)
        nb = ttk.Notebook(left)
        nb.pack(fill="x", padx=6, pady=4)
        pg_paint, pg_stk, pg_pat = (tk.Frame(nb, bg=PANEL) for _ in range(3))
        nb.add(pg_paint, text="PAINT"); nb.add(pg_stk, text="STICKER"); nb.add(pg_pat, text="PATTERN")
        nb.bind("<<NotebookTabChanged>>", lambda e: (self.tool_var.set(
            {0: "Brush", 1: "Sticker", 2: "Brush"}[nb.index("current")]), self.sm_redraw()))

        for t in ("Brush", "Eraser", "Fill", "Picker"):
            tk.Radiobutton(pg_paint, text=t, variable=self.tool_var, value=t, bg=PANEL, fg=TXT,
                           selectcolor=PANEL2, activebackground=PANEL, activeforeground=TXT
                           ).pack(anchor="w", padx=8)
        self._slider(pg_paint, "Size", self.size_var, 1, 64)
        self._slider(pg_paint, "Opacity", self.opa_var, 5, 100)
        cr = tk.Frame(pg_paint, bg=PANEL); cr.pack(fill="x", padx=8, pady=6)
        self.sw1 = tk.Label(cr, bg=self.col1, width=6, height=2, cursor="hand2", relief="solid", bd=1)
        self.sw2 = tk.Label(cr, bg=self.col2, width=6, height=2, cursor="hand2", relief="solid", bd=1)
        self.sw1.pack(side="left"); self.sw2.pack(side="left", padx=6)
        self.sw1.bind("<Button-1>", lambda e: self.pick_color(1))
        self.sw2.bind("<Button-1>", lambda e: self.pick_color(2))
        self.label(cr, "primary / secondary", fg=DIM, font=("Arial", 8)).pack(side="left", padx=4)

        self.btn(pg_stk, "LOAD JPG / PNG...", self.stk_load, size=9).pack(fill="x", padx=8, pady=6)
        self._slider(pg_stk, "Size %", self.stk_size, 2, 200, self.sm_redraw)
        self._slider(pg_stk, "Rotation", self.stk_rot, -180, 180, self.sm_redraw)
        self._slider(pg_stk, "Opacity", self.stk_opa, 5, 100, self.sm_redraw)
        tk.Checkbutton(pg_stk, text="Remove white background", variable=self.stk_white,
                       command=self.stk_rebuild, bg=PANEL, fg=TXT, selectcolor=PANEL2,
                       activebackground=PANEL, activeforeground=TXT).pack(anchor="w", padx=8)
        self.label(pg_stk, "Click the texture to position it.", fg=DIM, font=("Arial", 8)).pack(anchor="w", padx=8)
        self.btn(pg_stk, "STAMP ONTO TEXTURE", self.stk_stamp, GREEN, size=9).pack(fill="x", padx=8, pady=6)

        ttk.Combobox(pg_pat, textvariable=self.pat_var, state="readonly", width=24,
                     values=['Camo', 'Stripes', 'Carbon', 'Noise', 'Gradient', 'Checker', 'Dark Matter', 'Nebula', 'Molten Core', 'Damascus', 'Marble', 'Aurora', 'Crystal Fracture', 'Liquid Chrome', 'Topographic', 'Digital Glitch'] + ['Stained Glass', 'Glitch Matrix', 'Carbon Fiber', 'Geometric Mosaic', 'Circuit Board', 'Voronoi', 'Holographic', 'Obsidian', 'Oil Slick', 'Ink Splash', 'Solar Flare', 'Frost', 'Heatmap', 'Sand Dunes', 'Pearlescent', 'Coral', 'Chromatic Smoke'] + ['Terrazzo', 'Cyanotype', 'Halftone', 'Guilloche', 'Raku', 'Marquetry', 'Damascus Gold', 'Fish Scales', 'Honeycomb', 'Zebra', 'Peacock', 'Galaxy', 'Water Caustics', 'Tiger Eye', 'Rust', 'Velvet', 'Origami', 'Fingerprint', 'Paint Drips', 'Shattered Mirror', 'Bamboo', 'Agate', 'Op Art', 'Lava Lamp', 'Torn Paper', 'Embroidery', 'Engraving', 'Raindrops', 'Fractal', 'Soundwave']
                     ).pack(padx=8, pady=(8, 2))
        self.btn(pg_pat, "PATTERN GALLERY", self.pattern_gallery, size=9).pack(fill="x", padx=8)
        self._slider(pg_pat, "Strength", self.pat_str, 5, 100)
        self._slider(pg_pat, "Pattern size", self.pat_size, 1, 100)
        self._slider(pg_pat, "Texture opacity", self.pat_opacity, 0, 100)
        self._slider(pg_pat, "Wire thickness", self.pat_wire_width, 1, 5)
        opts = tk.Frame(pg_pat, bg=PANEL); opts.pack(fill="x")
        for label, var in [("Matte", self.pat_matte), ("Wireframe", self.pat_wire), ("Reflective", self.pat_reflect)]:
            tk.Checkbutton(opts, text=label, variable=var, bg=PANEL, fg=TXT, selectcolor=PANEL2).pack(side="left")
        self._slider(pg_pat, "Reflection", self.pat_reflect_strength, 0, 100)
        self.btn(pg_pat, "WIRE COLOR", self.pat_pick_wire, size=9).pack(fill="x", padx=8)
        seedrow = tk.Frame(pg_pat, bg=PANEL); seedrow.pack(fill="x", padx=8)
        tk.Entry(seedrow, textvariable=self.pat_seed, width=12).pack(side="left")
        self.btn(seedrow, "RANDOMIZE", lambda: self.pat_seed.set(str(int(np.random.default_rng().integers(0, 2**31)))), size=9).pack(side="left")
        self.label(pg_pat, "Uses primary + secondary colors.", fg=DIM, font=("Arial", 8)).pack(anchor="w", padx=8)
        self.btn(pg_pat, "APPLY PATTERN", self.pat_apply, GREEN, size=9).pack(fill="x", padx=8, pady=4)
        self.btn(pg_pat, "IMPORT GIF (PREVIEW)", self.sm_import_gif, size=9).pack(fill="x", padx=8, pady=4)
        self.btn(pg_pat, "APPLY IMAGE AS TEXTURE...", self.tex_image_apply, size=9).pack(fill="x", padx=8, pady=(2, 8))


        center = tk.Frame(f, bg=BG); center.pack(side="left", padx=10)
        self.sm_canvas = tk.Canvas(center, width=360, height=360, bg=PANEL2, highlightthickness=1,
                                   highlightbackground="#3a444e", cursor="crosshair")
        self.sm_canvas.pack()
        self.sm_info = self.label(center, "", bg=BG, fg=DIM, font=("Arial", 9))
        self.sm_info.pack(anchor="w")
        self.sm_canvas.bind("<ButtonPress-1>", lambda e: self.sm_event(e, "down"))
        self.sm_canvas.bind("<B1-Motion>", lambda e: self.sm_event(e, "move"))
        self.sm_canvas.bind("<ButtonRelease-1>", lambda e: self.sm_event(e, "up"))

        right = tk.Frame(f, bg=BG); right.pack(side="left", fill="y")
        self.label(right, "LIVE FIRST-PERSON PREVIEW", bg=BG, fg=DIM, font=("Arial", 9, "bold")).pack(anchor="w")
        self.sm_view = SkinPreview(right, 340, 255, auto=False)
        self.sm_view.pack()
        self.btn(right, "IN-GAME APPEARANCE PREVIEW", self.sm_game_preview, size=9).pack(fill="x", pady=4)
        sp = self.panel(f, "SAVE SKIN"); sp.pack(side="left", fill="x", pady=10)
        self.sm_name = tk.StringVar(value="my_skin")
        self.entry(sp, self.sm_name).pack(fill="x", padx=10, ipady=5)
        self.btn(sp, "ADD TO INVENTORY", self.sm_save, GREEN).pack(fill="x", padx=10, pady=8)
        rarity_row = tk.Frame(sp, bg=PANEL)
        rarity_row.pack(fill="x", padx=10, pady=(2, 0))
        self.label(rarity_row, "Case rarity").pack(side="left", padx=(0, 8))
        self.sm_rarity = tk.StringVar(value="Uncommon")
        self.sm_rarity_combo = ttk.Combobox(
            rarity_row, textvariable=self.sm_rarity, state="readonly",
            values=[name for name, _, _ in self.CASE_TIERS if name != "Universal"], width=14)
        self.sm_rarity_combo.pack(side="left", fill="x", expand=True)
        self.btn(sp, "ADD TO CASE", self.sm_save_case).pack(fill="x", padx=10, pady=4)
        row = tk.Frame(sp, bg=PANEL); row.pack(fill="x", padx=8, pady=6)
        self.btn(row, "UNDO", self.sm_undo_do, size=9).pack(side="left", padx=2)
        self.btn(row, "REDO", self.redo_texture, size=9).pack(side="left", padx=2)
        self.btn(row, "RESET TEXTURE", self.sm_reset, size=9).pack(side="left", padx=2)

        self.label(sp, "Saved skins appear in INVENTORY under the model,\nready to equip for T or CT.",
                   fg=DIM, font=("Arial", 8), justify="left").pack(anchor="w", padx=10, pady=(0, 8))

        generator_column = tk.Frame(f, bg=BG)
        generator_column.pack(side="left", anchor="n", padx=(12, 8))
        self.batch_window(generator_column)

    def _slider(self, parent, text, var, lo, hi, cmd=None):
        r = tk.Frame(parent, bg=PANEL); r.pack(fill="x", padx=8, pady=1)
        self.label(r, text, width=8, anchor="w", font=("Arial", 9)).pack(side="left")
        ttk.Scale(r, from_=lo, to=hi, variable=var, length=120,
                  command=(lambda v: (var.set(int(float(v))), cmd and cmd()))).pack(side="left")
        val = self.label(r, str(var.get()), width=4, font=("Arial", 9)); val.pack(side="left")
        var.trace_add("write", lambda *a: val.config(text=str(var.get())))

    def pick_color(self, n):
        c = colorchooser.askcolor(color=self.col1 if n == 1 else self.col2)[1]
        if c:
            if n == 1:
                self.col1 = c; self.sw1.config(bg=c)
            else:
                self.col2 = c; self.sw2.config(bg=c)

    def sm_switch(self, mode):
        self.sm_mode.set(mode)
        self.sm_team.set("All teams")
        self.sm_category.set("All weapons")
        self.sm_filter(True)

    def sm_filter(self, load=False):
        team = self.sm_team.get()
        player = self.sm_mode.get() == "Playermodels"
        self.sm_cat_cb.configure(state="disabled" if player else "readonly")
        self.sm_team_cb.configure(values=["All teams", "Counter-terrorist", "Terrorist"] + ([] if player else ["Special"]))
        code = {"Counter-terrorist": "CT", "Terrorist": "T"}.get(team)
        cats = {"Rifles":"RIFLES", "Pistols":"PISTOLS", "SMGs":"SUBMACHINE GUNS", "Snipers":"SNIPER RIFLES", "Shotguns":"SHOTGUNS", "Machine guns":"MACHINE GUN", "Knife":"MELEE", "Grenades":"EQUIPMENT", "Special: C4":"EQUIPMENT"}
        cat = self.sm_category.get()
        if player:
            choices = [n for k,n,t in PLAYER_MODELS if not code or t == code]
        else:
            choices = [n for k,n,alias,t,c in WEAPONS if
                       (team == "Special" and k == "v_c4" or team != "Special" and (not code or has_team(code,t)) and
                        (cat == "All weapons" or c == cats.get(cat) and (cat != "Grenades" or k != "v_c4") and (cat != "Special: C4" or k == "v_c4")))]
        self.sm_choice.configure(values=choices)
        if self.sm_weapon_var.get() not in choices:
            self.sm_weapon_var.set(choices[0] if choices else "")
        if load and choices: self.sm_load_weapon()
        elif load:
            self.sm_model = self.sm_img = self.sm_gif = None
            self.sm_view.set_model(None, "No matching models")
            self.sm_canvas.delete("all")

    def sm_load_weapon(self):
        name = self.sm_weapon_var.get()
        if self.sm_mode.get() == "Playermodels":
            for key, title, team in PLAYER_MODELS:
                if name == title:
                    self.sm_open(self.player_path(key), key, "player")
                    return
        else:
            w = next((w for w in WEAPONS if w[1] == name), None)
            if w: self.sm_open(self.weapon_default(w[0]), w[0])

    def sm_load_file(self):
        p = filedialog.askopenfilename(filetypes=[("GoldSrc model", "*.mdl")])
        if p:
            self.sm_open(p, os.path.splitext(os.path.basename(p))[0], "player" if self.sm_mode.get() == "Playermodels" else "weapon")

    def sm_game_preview(self):
        if not self.sm_model:
            return
        if self.sm_pose == "player":
            messagebox.showinfo("First-person preview", "Player models are shown in the existing 3D editor.")
            return
        model = self.sm_model
        win = tk.Toplevel(self)
        win.title("In-game viewmodel preview")
        win.configure(bg=BG)
        screen = tk.Label(win, bg=BG, bd=0)
        screen.pack()
        self.label(win, "Fixed first-person view | 90° FOV | software preview", bg=BG).pack(pady=5)
        try:
            ratio = max(0.5, min(3.0, int(self.w_var.get()) / max(1, int(self.h_var.get()))))
        except (ValueError, tk.TclError):
            ratio = 4 / 3
        width, height = 640, int(640 / ratio)
        def refresh():
            if not win.winfo_exists():
                return
            if self.sm_model is not model:
                win.destroy()
                return
            image = model.render(width, height, 0, 0, ss=1.0,
                                 bg=(72, 76, 80), first_person=True)
            screen._photo = ImageTk.PhotoImage(image)
            screen.configure(image=screen._photo)
            win.after(100, refresh)
        refresh()

    def sm_open(self, path, stem, pose="weapon"):
        self.sm_pose = pose
        self._copy_backup = None
        self.sm_gif = None
        try:
            self.sm_model = MDL(path, pose)   # fresh copy: edits never touch the cache
        except Exception as e:
            self.sm_model = self.sm_img = self.sm_orig = None
            self.sm_view.set_model(None, "Cannot load model:\n%s" % e)
            self.sm_canvas.delete("all")
            self.sm_info.config(text="Set your Half-Life folder in the PLAY tab, or use LOAD .MDL...")
            return
        self.sm_file = stem
        self.sm_img = self.sm_orig = None
        if not self.sm_model.textures:
            self.sm_info.config(text="This model has no embedded textures.")
            return
        self.sm_tex_cb.config(values=["%d: %s  (%dx%d)" % (i, t["name"], t["w"], t["h"])
                                      for i, t in enumerate(self.sm_model.textures)])
        self.sm_view.set_model(self.sm_model, "", pose)
        self.sm_pick_texture(0)

    def sm_pick_texture(self, i):
        m = self.sm_model
        if not m or i < 0 or i >= len(m.textures):
            return
        if self.sm_gif is not None and self.sm_img is not None:
            m.set_image(self.sm_ti, self.sm_img)
        self.sm_gif = None
        self.sm_ti = i
        self.sm_tex_cb.current(i)
        self.sm_img = m.get_image(i)
        self.sm_orig = self.sm_img.copy()
        self.sm_undo = []
        w, h = self.sm_img.size
        self.sm_zoom = min(280 / max(w, h), 8)
        self.sm_zoom = min(max(1,self.sm_canvas.winfo_width()) / w, max(1,self.sm_canvas.winfo_height()) / h)
        self.stk_pos = (w // 2, h // 2)
        self.sm_redraw()
        self.sm_draw_uv()

    def sm_composite(self):
        base = self.sm_img.convert("RGBA")
        if self.stk_src is not None and self.tool_var.get() == "Sticker":
            st, pos = self.stk_render()
            layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            layer.paste(st, pos)
            base = Image.alpha_composite(base, layer)
        return base

    def sm_offset(self):
        if self.sm_img is None: return (0, 0)
        return (max(0,(self.sm_canvas.winfo_width()-int(self.sm_img.width*self.sm_zoom))//2), max(0,(self.sm_canvas.winfo_height()-int(self.sm_img.height*self.sm_zoom))//2))

    def sm_redraw(self):
        if self.sm_img is None:
            return
        z = self.sm_zoom
        disp = self.sm_composite().convert("RGB").resize((max(1, int(self.sm_img.width * z)), max(1, int(self.sm_img.height * z))), Image.NEAREST)
        self._sm_photo = ImageTk.PhotoImage(disp)
        self.sm_canvas.delete("img")
        self.sm_canvas.create_image(*self.sm_offset(), image=self._sm_photo, anchor="nw", tags="img")
        self.sm_canvas.tag_lower("img")

    def sm_draw_uv(self):
        self.sm_canvas.delete("uv")
        if not self.uv_var.get() or not self.sm_model:
            return
        z, t = self.sm_zoom, self.sm_model.textures[self.sm_ti]
        for x0, y0, x1, y1 in self.sm_model.uv_edges(self.sm_ti):
            if max(x0, x1) < 2 * t["w"] and max(y0, y1) < 2 * t["h"]:
                self.sm_canvas.create_line(x0 * z + self.sm_offset()[0], y0 * z + self.sm_offset()[1], x1 * z + self.sm_offset()[0], y1 * z + self.sm_offset()[1], fill="#5c9bd1", tags="uv")

    def sm_commit(self):
        self.sm_gif = None
        if self.sm_model and self.sm_img is not None:
            self.sm_model.set_image(self.sm_ti, self.sm_img)
            self.sm_view.draw(False)

    def push_undo(self):
        self.sm_undo.append(self.sm_img.copy())
        del self.sm_undo[:-20]

    def sm_undo_do(self):
        if self.sm_undo:
            self.sm_img = self.sm_undo.pop()
            self.sm_redraw(); self.sm_commit()

    def sm_reset(self):
        if self.sm_orig is not None:
            self.push_undo()
            self.sm_img = self.sm_orig.copy()
            self.sm_redraw(); self.sm_commit()

    def sm_event(self, e, kind):
        if self.sm_img is None:
            return
        W, H = self.sm_img.size
        x = max(0, min(W - 1, int((e.x - self.sm_offset()[0]) / self.sm_zoom)))
        y = max(0, min(H - 1, int((e.y - self.sm_offset()[1]) / self.sm_zoom)))
        self.sm_info.config(text="x=%d  y=%d   (%dx%d)" % (x, y, W, H))
        tool = self.tool_var.get()
        if tool in ("Brush", "Eraser"):
            if kind == "down":
                self.push_undo(); self._last = (x, y)
            if self._last:
                self.stroke(self._last, (x, y), tool == "Eraser")
                self._last = (x, y)
                self.sm_redraw()
            if kind == "up":
                self._last = None
                self.sm_commit()
        elif tool == "Fill" and kind == "down":
            self.push_undo()
            ImageDraw.floodfill(self.sm_img, (x, y), self._rgb(self.col1), thresh=24)
            self.sm_redraw(); self.sm_commit()
        elif tool == "Picker" and kind == "down":
            r, g, b = self.sm_img.getpixel((x, y))
            self.col1 = "#%02x%02x%02x" % (r, g, b)
            self.sw1.config(bg=self.col1)
        elif tool == "Sticker" and kind in ("down", "move"):
            self.stk_pos = (x, y)
            self.sm_redraw()

    @staticmethod
    def _rgb(h):
        return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

    def stroke(self, a, b, erase):
        r = max(1, self.size_var.get() // 2)
        op = self.opa_var.get() / 100.0
        d = 2 * r + 1
        mask = Image.new("L", (d, d), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, d - 1, d - 1), fill=int(255 * op))
        steps = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / max(1, r / 2)))
        col = self._rgb(self.col1)
        W, H = self.sm_img.size
        for k in range(steps + 1):
            t = k / steps
            x, y = int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t)
            box = (max(x - r, 0), max(y - r, 0), min(x - r + d, W), min(y - r + d, H))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            m = mask.crop((box[0] - (x - r), box[1] - (y - r), box[2] - (x - r), box[3] - (y - r)))
            if erase:
                self.sm_img.paste(self.sm_orig.crop(box), box, m)
            else:
                self.sm_img.paste(col, box, m)

    def stk_load(self):
        p = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if not p:
            return
        self.stk_orig = Image.open(p).convert("RGBA")
        self.stk_rebuild()
        self.tool_var.set("Sticker")
        self.sm_redraw()

    def stk_rebuild(self):
        if self.stk_orig is None:
            return
        im = self.stk_orig.copy()
        if self.stk_white.get():
            a = np.array(im)
            a[(a[..., :3] > 235).all(-1), 3] = 0
            im = Image.fromarray(a, "RGBA")
        self.stk_src = im
        self.sm_redraw()

    def stk_render(self):
        src = self.stk_src
        w = max(2, int(self.sm_img.width * self.stk_size.get() / 100))
        h = max(2, int(src.height * w / src.width))
        st = src.resize((w, h), Image.LANCZOS).rotate(self.stk_rot.get(), expand=True, resample=Image.BICUBIC)
        k = self.stk_opa.get() / 100.0
        st.putalpha(st.getchannel("A").point(lambda v: int(v * k)))
        return st, (self.stk_pos[0] - st.width // 2, self.stk_pos[1] - st.height // 2)

    def stk_stamp(self):
        if self.stk_src is None or self.sm_img is None:
            return
        self.push_undo()
        self.sm_img = self.sm_composite().convert("RGB")
        self.sm_redraw(); self.sm_commit()

    def pat_pick_wire(self):
        c = colorchooser.askcolor(color=self.pat_wire_color, parent=self)[1]
        if c: self.pat_wire_color = c

    def pattern_gallery(self):
        win = tk.Toplevel(self); win.title("Pattern gallery")
        canvas = tk.Canvas(win, width=620, height=550); canvas.pack(side="left", fill="both", expand=True)
        bar = ttk.Scrollbar(win, command=canvas.yview); bar.pack(side="right", fill="y")
        canvas.configure(yscrollcommand=bar.set)
        panel = tk.Frame(canvas); canvas.create_window((0,0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        names = ['Camo', 'Stripes', 'Carbon', 'Noise', 'Gradient', 'Checker', 'Dark Matter', 'Nebula', 'Molten Core', 'Damascus', 'Marble', 'Aurora', 'Crystal Fracture', 'Liquid Chrome', 'Topographic', 'Digital Glitch', 'Stained Glass', 'Glitch Matrix', 'Carbon Fiber', 'Geometric Mosaic', 'Circuit Board', 'Voronoi', 'Holographic', 'Obsidian', 'Oil Slick', 'Ink Splash', 'Solar Flare', 'Frost', 'Heatmap', 'Sand Dunes', 'Pearlescent', 'Coral', 'Chromatic Smoke'] + ['Terrazzo', 'Cyanotype', 'Halftone', 'Guilloche', 'Raku', 'Marquetry', 'Damascus Gold', 'Fish Scales', 'Honeycomb', 'Zebra', 'Peacock', 'Galaxy', 'Water Caustics', 'Tiger Eye', 'Rust', 'Velvet', 'Origami', 'Fingerprint', 'Paint Drips', 'Shattered Mirror', 'Bamboo', 'Agate', 'Op Art', 'Lava Lamp', 'Torn Paper', 'Embroidery', 'Engraving', 'Raindrops', 'Fractal', 'Soundwave']
        for i, name in enumerate(names):
            photo = ImageTk.PhotoImage(self.make_pattern(name, (140,100)))
            btn = tk.Button(panel, image=photo, text=name, compound="top", command=lambda n=name: (self.pat_var.set(n), win.destroy()))
            btn.image = photo; btn.grid(row=i//4, column=i%4, padx=3, pady=3)
        def wheel(e):
            canvas.yview_scroll(-1 if getattr(e,"num",0)==4 or getattr(e,"delta",0)>0 else 1,"units")
            return "break"
        for widget in [win, canvas, panel, *panel.winfo_children()]:
            for event in ("<MouseWheel>","<Button-4>","<Button-5>"): widget.bind(event,wheel)

    def make_pattern(self, kind, size):
        w, h = size
        y, x = np.mgrid[0:h, 0:w]
        c1 = np.array(self._rgb(self.col1), float)
        c2 = np.array(self._rgb(self.col2), float)
        import zlib
        rng = np.random.default_rng(zlib.crc32(self.pat_seed.get().encode()))
        scale = 2 +  (self.pat_size.get()/100)**2 * max(w,h)*0.7
        def noise(factor=1):
            nw = max(2, min(w, int(w/scale*factor)+2))
            nh = max(2, min(h, int(h/scale*factor)+2))
            im = Image.fromarray((rng.random((nh,nw))*255).astype('uint8'))
            return np.asarray(im.resize((w,h), Image.BICUBIC),float)/255
        n = noise(); m = noise(3); q = noise(8)
        f = .6*n+.3*m+.1*q
        if kind == 'Camo': t = np.digitize(f,[.4,.6])/2
        elif kind == 'Stripes': t = .5+.5*np.sin((x+y)/scale*5+n*5)
        elif kind == 'Carbon': t = .5+.5*np.sin(x/scale*12+n)*np.sin(y/scale*12+m)
        elif kind == 'Noise': t = f
        elif kind == 'Gradient': t = np.clip(y/max(1,h-1)+.15*(n-.5),0,1)
        elif kind == 'Checker': t = (np.sin(x/scale*5+n)*np.sin(y/scale*5+m)>0).astype(float)
        elif kind == 'Dark Matter':
            c1,c2=np.array([5,4,12]),np.array([115,45,180]); t=f**2
        elif kind == 'Nebula': t=np.clip(f*1.5-.2,0,1)
        elif kind == 'Molten Core':
            c1,c2=np.array([18,9,7]),np.array([255,105,12]); t=np.exp(-abs(n-.5)*35)
        elif kind == 'Damascus': t=.5+.5*np.sin(20*n+5*m)
        elif kind == 'Marble': t=np.exp(-abs(np.sin(10*n+3*m))*7)
        elif kind == 'Aurora': t=.5+.5*np.sin(y/scale+8*n+2*m)
        elif kind == 'Crystal Fracture': t=np.floor(f*9)/9
        elif kind == 'Liquid Chrome': t=.5+.5*np.sin(16*f)
        elif kind == 'Topographic': t=(np.mod(n*9+m,1)<.12).astype(float)
        elif kind in ('Stained Glass','Voronoi','Obsidian'):
            best=np.full((h,w),np.inf); second=best.copy(); t=np.zeros((h,w))
            for _ in range(min(160,max(8,int(w*h/scale**2)))):
                d=(x-rng.uniform(0,w))**2+(y-rng.uniform(0,h))**2
                hit=d<best; second=np.where(hit,best,np.minimum(second,d)); best=np.minimum(best,d); t=np.where(hit,rng.random(),t)
            if kind=='Stained Glass': t=np.where(second-best<scale*2,0,t)
            elif kind=='Voronoi': t=np.clip(np.sqrt(best)/scale,0,1)
            else: t=t*.35+np.where(second-best<scale, .5,0)
        elif kind=='Glitch Matrix': t=(np.mod(x,max(3,scale/3))<2)*(q>.48)*(m>.35)
        elif kind=='Carbon Fiber': t=(.5+.5*np.sin(x*2/scale*12))*np.where((np.floor(x/scale)+np.floor(y/scale))%2==0,.9,.3)
        elif kind=='Geometric Mosaic': t=np.mod(np.floor(x/scale)+2*np.floor(y/scale)+(np.mod(x,scale)>np.mod(y,scale)),5)/4
        elif kind=='Circuit Board': t=((np.mod(x,scale)<2)&(m>.35))|((np.mod(y,scale)<2)&(n>.45))
        elif kind=='Holographic': t=.5+.5*np.sin((x+y*.3)/scale*8)
        elif kind=='Oil Slick': t=.5+.5*np.sin(35*n+12*m)
        elif kind=='Ink Splash': t=(f>.56).astype(float)
        elif kind=='Solar Flare': t=np.exp(-abs(np.sin(np.hypot(x-w*.5,y-h*.5)/scale+5*n))*5)
        elif kind=='Frost': t=np.exp(-abs(np.sin(x/scale*4+y/scale*2+10*m))*12)*q
        elif kind=='Heatmap': t=np.floor(n*6)/5
        elif kind=='Sand Dunes': t=.5+.5*np.sin(y/scale*3+5*n)
        elif kind=='Pearlescent': t=.5+.5*np.sin(4*n+2*y/h)
        elif kind=='Coral': t=np.exp(-abs(np.sin(18*n+8*m))*4)
        elif kind=='Chromatic Smoke': t=np.clip((n-.4)*2,0,1)**2
        elif kind in EXTRA_PATTERNS:
            u=x/scale; v=y/scale; r=np.hypot(u-w/scale/2,v-h/scale/2); a=np.arctan2(v-h/scale/2,u-w/scale/2)
            z=np.sin(u*3+v*2); k=np.cos(v*4-u); frac=lambda a: np.mod(a,1)
            if kind=='Terrazzo': t=(q>.57)*np.floor(m*5)/5
            elif kind=='Cyanotype': t=(abs(np.sin(u+v*.3))<.08)|((abs(np.sin(v*4+u*2))<.25)&(abs(np.sin(u+v*.3))<.6))
            elif kind=='Halftone': t=np.hypot(frac(u*2)-.5,frac(v*2)-.5)<(.1+.35*n)
            elif kind=='Guilloche': t=np.exp(-20*abs(np.sin(r*5+3*np.sin(a*7))))
            elif kind=='Raku': t=np.exp(-30*abs(np.sin(n*14+m*3)))
            elif kind=='Marquetry': t=frac(np.floor(u)+np.floor(v)*2)/2+.4*(.5+.5*np.sin(u*40+n*8))
            elif kind=='Damascus Gold': t=.5+.5*np.sin(v*3+20*n); c2=np.array([240,185,55])
            elif kind=='Fish Scales': t=np.exp(-20*abs(np.hypot(frac(u+.5*(np.floor(v)%2))-.5,frac(v))-.65))
            elif kind=='Honeycomb': t=np.exp(-20*abs(np.maximum(abs(frac(u)-.5),abs(frac(v)-.5)*.58+abs(frac(u)-.5)*.5)-.4))
            elif kind=='Zebra': t=np.sin(u*3+10*n)>0
            elif kind=='Peacock': t=.5+.5*np.cos(20*np.hypot(frac(u)-.5,(frac(v)-.5)*.6))
            elif kind=='Galaxy': t=np.clip(n**4+(rng.random((h,w))>.996),0,1)
            elif kind=='Water Caustics': t=np.exp(-8*abs(z+k+2*n-1))
            elif kind=='Tiger Eye': t=(.5+.5*np.sin(v*9+n*12))**3
            elif kind=='Rust': t=(n>.48)*(.3+.7*q)
            elif kind=='Velvet': t=np.clip(.7*n+.3*rng.random((h,w)),0,1)
            elif kind=='Origami': t=np.where(frac(u)>frac(v),.8,.2)*(.5+.5*m)
            elif kind=='Fingerprint': t=np.exp(-12*abs(np.sin(r*9+a+2*n)))
            elif kind=='Paint Drips': t=(v<np.floor(u*2)%5+3*n).astype(float)
            elif kind=='Shattered Mirror': t=np.floor((z+k+2)*2)/8
            elif kind=='Bamboo': t=(frac(u)<.65)*(.4+.6*(frac(v/3)>.07))
            elif kind=='Agate': t=np.floor((.5+.5*np.sin(r*3+n*5))*8)/8
            elif kind=='Op Art': t=np.sin(u*6+4*np.sin(v*2))>0
            elif kind=='Lava Lamp': t=np.clip((n-.45)*8,0,1)
            elif kind=='Torn Paper': t=np.floor(v+n*2)%3/2
            elif kind=='Embroidery': t=(abs(z)<.2)*(frac(v*8)<.7)
            elif kind=='Engraving': t=frac(u*12+v*3)<n
            elif kind=='Raindrops': t=np.exp(-20*abs(np.hypot(frac(u)-.5,frac(v)-.5)-.25))
            elif kind=='Fractal': t=((np.floor(u*8).astype(int)&np.floor(v*8).astype(int))==0).astype(float)
            else: t=np.exp(-12*abs(np.sin(v*4)-np.sin(u*3)*n))
            t=np.clip(t,0,1)
        else: t=np.floor(noise(5)*6)/5
        out=c1+(c2-c1)*t[...,None]
        if self.pat_matte.get():
            out=out*.72+np.mean(out,axis=2,keepdims=True)*.12+18
        if self.pat_reflect.get():
            shine=(.5+.5*np.sin(x/scale+y/scale*.4+n*5))**12
            amount=shine[...,None]*self.pat_reflect_strength.get()/100
            out=out*(1-amount)+255*amount
        if self.pat_wire.get():
            spacing=max(5,scale)
            thick=self.pat_wire_width.get()
            mask=(np.mod(x,spacing)<thick)|(np.mod(y,spacing)<thick)|(np.mod(x+y,spacing)<thick)
            out[mask]=self._rgb(self.pat_wire_color)
        return Image.fromarray(np.clip(out,0,255).astype('uint8'),'RGB')

    def pat_apply(self):
        if self.sm_img is None: return
        self.push_undo()
        pat=self.make_pattern(self.pat_var.get(),self.sm_img.size)
        alpha=self.pat_str.get()*self.pat_opacity.get()/10000.0
        self.sm_img=Image.blend(self.sm_img.convert('RGB'),pat,alpha)
        self.sm_redraw(); self.sm_commit()

    def tex_image_apply(self):
        if self.sm_img is None:
            return
        p = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if not p:
            return
        im = Image.open(p).convert("RGB")
        self.push_undo()
        self.sm_img = Image.blend(self.sm_img, im.resize(self.sm_img.size, Image.LANCZOS),
                                  self.pat_str.get() / 100.0)
        self.sm_redraw(); self.sm_commit()

    def sm_import_gif(self):
        if self.sm_img is None or not self.sm_model:
            return
        path = filedialog.askopenfilename(filetypes=[("GIF images", "*.gif")])
        if not path:
            return
        try:
            frames = []
            with Image.open(path) as im:
                for i in range(min(im.n_frames, 120)):
                    im.seek(i)
                    frames.append((im.convert("RGB").resize(self.sm_img.size, Image.LANCZOS),
                                   max(40, int(im.info.get("duration", 100)))))
            self.push_undo()
            self.sm_img = frames[0][0].copy()
            self.sm_commit()
            self.sm_gif = frames
            self.sm_gif_tick(frames, 0)
            self.sm_info.config(text="GIF preview only; game export uses first frame.")
        except Exception as e:
            messagebox.showerror("GIF import", str(e))

    def sm_gif_tick(self, frames, i):
        if self.sm_gif is not frames or not self.sm_model:
            return
        frame, delay = frames[i]
        if self.sm_view.winfo_ismapped():
            self.sm_model.set_image(self.sm_ti, frame)
            self.sm_view.draw(True)
        self.after(delay, lambda: self.sm_gif_tick(frames, (i + 1) % len(frames)))

    def sm_save_case(self):
        if not self.sm_model or not self.sm_file: return
        rarity = self.sm_rarity.get()
        if rarity not in [t[0] for t in self.CASE_TIERS if t[0] != 'Universal']:
            messagebox.showerror("Rarity", "Choose a listed rarity."); return
        name = "".join(c for c in self.sm_name.get() if c.isalnum() or c in "-_ ").strip().replace(" ", "_")
        if not name: messagebox.showinfo("Save", "Enter a skin name."); return
        key = self.sm_file + "__" + name
        folder = os.path.join(DATA_DIR, 'case_skins', rarity)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, key + '.mdl')
        try:
            self.sm_commit(); self.sm_model.save(path)
            pool = self.case_data.setdefault('skins', [])
            pool[:] = [x for x in pool if x['path'] != path]
            pool.append(dict(path=path, key=key, rarity=rarity, pose=self.sm_pose))
            self.save(); self.case_refresh()
            self.set_status('Added to '+rarity+' collection: '+name)
        except Exception as e: messagebox.showerror('Save failed', str(e))

    def case_claim_skin(self, item, purchased=False):
        src = item['path']; key = item['key']
        folder = SKINS_DIR if item['pose'] != 'player' else os.path.join(self.cs_dir(), 'models', 'player', key)
        os.makedirs(folder, exist_ok=True)
        dst = os.path.join(folder, key+'.mdl')
        if os.path.exists(dst):
            if not purchased: return False
            base = key
            i = 2
            while os.path.exists(dst):
                key = base + '_copy%d' % i
                folder = SKINS_DIR if item['pose'] != 'player' else os.path.join(self.cs_dir(), 'models', 'player', key)
                dst = os.path.join(folder, key+'.mdl')
                i += 1
            os.makedirs(folder, exist_ok=True)
        shutil.copy2(src, dst)
        if os.path.isfile(src[:-4]+'T.mdl'): shutil.copy2(src[:-4]+'T.mdl', dst[:-4]+'T.mdl')
        self.cfg.setdefault("skin_rarities",{})[os.path.normcase(os.path.abspath(dst))]=item["rarity"]
        self.inv_built = False; self.mdl_cache.clear()
        return True

    def sm_save(self):
        if not self.sm_model or not self.sm_file:
            return
        name = "".join(c for c in self.sm_name.get() if c.isalnum() or c in "-_ ").strip().replace(" ", "_")
        if not name:
            messagebox.showinfo("Save", "Enter a skin name.")
            return
        out = os.path.join(SKINS_DIR, "%s__%s.mdl" % (self.sm_file, name))
        if getattr(self, "sm_pose", "weapon") == "player":
            key = self.sm_file + "__" + name
            folder = os.path.join(self.cs_dir(), "models", "player", key)
            os.makedirs(folder, exist_ok=True)
            out = os.path.join(folder, key + ".mdl")
        if os.path.exists(out):
            messagebox.showinfo("Save", "Choose a new skin name; this one already exists."); return
        self.sm_commit()
        try:
            self.sm_model.save(out)
        except Exception as e:
            messagebox.showerror("Save failed", str(e))
            return
        self.inv_built = False
        self.mdl_cache.clear()
        self.cfg.setdefault("skin_rarities",{})[os.path.normcase(os.path.abspath(out))]=self.sm_rarity.get()
        self.save()
        self.set_status("Saved skin '%s' - find it in INVENTORY" % name)

    # =================================================================
    #  VIDEO  (with live monitor / aspect preview)
    # =================================================================
    def tab_video(self, f):
        left = tk.Frame(f, bg=BG); left.pack(side="left", fill="y", padx=(0, 10))
        p = self.panel(left, "RESOLUTION & ASPECT")
        p.pack(fill="x", pady=6)
        g = tk.Frame(p, bg=PANEL); g.pack(fill="x", padx=10, pady=(0, 10))
        self.w_var = tk.StringVar(value=str(self.cfg["width"]))
        self.h_var = tk.StringVar(value=str(self.cfg["height"]))
        self.mode_var = tk.StringVar(value=self.cfg["mode"])
        self.pv_scale = tk.StringVar(value=self.cfg["pv_scale"])
        self.label(g, "Width").grid(row=0, column=0, sticky="w")
        self.label(g, "Height").grid(row=0, column=1, sticky="w", padx=10)
        self.label(g, "Mode").grid(row=0, column=2, sticky="w", padx=10)
        for i, v in enumerate((self.w_var, self.h_var)):
            tk.Entry(g, textvariable=v, width=8, bg=PANEL2, fg=TXT, insertbackground=TXT, relief="flat",
                     font=("Arial", 11)).grid(row=1, column=i, padx=(0 if i == 0 else 10, 0), ipady=5)
        ttk.Combobox(g, textvariable=self.mode_var, values=["Fullscreen", "Windowed", "Borderless window"],
                     state="readonly", width=18).grid(row=1, column=2, padx=10)
        pr = tk.Frame(p, bg=PANEL); pr.pack(fill="x", padx=10, pady=(0, 6))
        for w, h in [(800, 600), (1024, 768), (800, 800), (900, 900), (1080, 1080), (1280, 960), (1920, 1080)]:
            self.btn(pr, f"{w}x{h}", lambda w=w, h=h: (self.w_var.set(w), self.h_var.set(h)),
                     PANEL2, size=8, pad=(7, 5)).pack(side="left", padx=2)
        self.label(p, "Fullscreen scaling (engine / GPU driver dependent):", fg=DIM,
                   font=("Arial", 8)).pack(anchor="w", padx=10)
        sr = tk.Frame(p, bg=PANEL); sr.pack(fill="x", padx=10, pady=(0, 8))
        for txt in ("Stretch", "Keep aspect", "No scaling"):
            tk.Radiobutton(sr, text=txt, variable=self.pv_scale, value=txt, bg=PANEL, fg=TXT,
                           selectcolor=PANEL2, activebackground=PANEL, activeforeground=TXT
                           ).pack(side="left", padx=(0, 10))
        self.label(p, "Stretch requests engine scaling; unsupported modes may fall back. Set GPU scaling to 'Full-screen'\n"
                      "(NVIDIA: Adjust desktop size > Aspect ratio / AMD: GPU scaling).",
                   fg=DIM, font=("Arial", 8), justify="left").pack(anchor="w", padx=10, pady=(0, 8))

        p2 = self.panel(left, "FRAME RATE")
        p2.pack(fill="x", pady=6)
        g = tk.Frame(p2, bg=PANEL); g.pack(fill="x", padx=10, pady=(0, 10))
        self.fps_var = tk.StringVar(value=str(self.cfg["fps_max"]))
        self.fpso_var = tk.BooleanVar(value=self.cfg["fps_override"])
        self.label(g, "fps_max").pack(side="left")
        tk.Entry(g, textvariable=self.fps_var, width=7, bg=PANEL2, fg=TXT, insertbackground=TXT,
                 relief="flat", font=("Arial", 11)).pack(side="left", padx=8, ipady=5)
        tk.Checkbutton(g, text="Unlock FPS (fps_override 1)", variable=self.fpso_var, bg=PANEL, fg=TXT,
                       selectcolor=PANEL2, activebackground=PANEL, activeforeground=TXT).pack(side="left", padx=14)

        p3 = self.panel(left, "MODEL VIEWER")
        p3.pack(fill="x", pady=6)
        g = tk.Frame(p3, bg=PANEL); g.pack(fill="x", padx=10, pady=(0, 10))
        self.vq_var = tk.StringVar(value=self.cfg["viewer"]["quality"])
        self.vf_var = tk.StringVar(value=str(self.cfg["viewer"]["fps"]))
        self.label(g, "Quality").grid(row=0, column=0, sticky="w")
        self.label(g, "FPS cap").grid(row=0, column=1, sticky="w", padx=10)
        q = ttk.Combobox(g, textvariable=self.vq_var, values=list(QUALITY), state="readonly", width=14)
        q.grid(row=1, column=0)
        fp = ttk.Combobox(g, textvariable=self.vf_var, values=["30", "60", "90", "120", "144", "165", "240"], state="readonly", width=8)
        fp.grid(row=1, column=1, padx=10)
        for c in (q, fp):
            c.bind("<<ComboboxSelected>>", lambda e: self.viewer_settings())
        self.label(p3, "Performance = 1x  |  High = 2x anti-aliasing  |  Ultra = 3x anti-aliasing (when idle).\n"
                       "While spinning, the viewer lowers its resolution automatically to hold the FPS cap.",
                   fg=DIM, font=("Arial", 8), justify="left").pack(anchor="w", padx=10, pady=(0, 8))

        prev = self.panel(f, "PREVIEW")
        prev.pack(side="left", fill="both", expand=True, pady=6)
        self.pv_canvas = tk.Canvas(prev, width=560, height=340, bg=PANEL2, highlightthickness=0)
        self.pv_canvas.pack(padx=10, pady=(0, 6))
        self.pv_info = self.label(prev, "", fg=TXT, justify="left", font=("Arial", 9))
        self.pv_info.pack(anchor="w", padx=12)
        self.pv_note = self.label(prev, "", fg=DIM, justify="left", font=("Arial", 8))
        self.pv_note.pack(anchor="w", padx=12, pady=(2, 8))

    def viewer_settings(self):
        self.cfg["viewer"] = {"quality": self.vq_var.get(), "fps": int(self.vf_var.get())}
        apply_viewer_cfg(self.cfg)
        self.save()

    def queue_preview(self):
        if self._pv_job:
            self.after_cancel(self._pv_job)
        self._pv_job = self.after(150, self.video_preview)

    def scene_image(self, gw, gh):
        if gw >= gh:
            W, H = 420, max(64, round(420 * gh / gw))
        else:
            W, H = max(64, round(420 * gw / gh)), 420
        path = self.weapon_default("v_ak47")
        key = (W, H, path, os.path.exists(path))
        if key not in self._scene_cache:
            m, _e = self.load_mdl(path)
            if m is not None:
                img = m.render(W, H, 0.55, 0.12, 1.0, ss=1)
            else:
                t = np.linspace(0, 1, H)[:, None, None]
                arr = (np.array([60, 72, 86]) * (1 - t) + np.array([28, 33, 40]) * t) * np.ones((1, W, 1))
                img = Image.fromarray(arr.astype("uint8"), "RGB")
            d = ImageDraw.Draw(img)
            for gx in range(0, W, 40):
                d.line((gx, 0, gx, H), fill=(64, 76, 90))
            for gy in range(0, H, 40):
                d.line((0, gy, W, gy), fill=(64, 76, 90))
            cx, cy, r = W // 2, H // 2, int(min(W, H) * 0.16)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 255, 255), width=2)
            d.line((cx - 10, cy, cx + 10, cy), fill=(80, 255, 80), width=2)
            d.line((cx, cy - 10, cx, cy + 10), fill=(80, 255, 80), width=2)
            d.text((10, H - 18), "100", fill=(255, 190, 30))
            d.text((W - 72, H - 18), "30 | 90", fill=(255, 190, 30))
            self._scene_cache[key] = img
            if len(self._scene_cache) > 12:
                self._scene_cache.pop(next(iter(self._scene_cache)))
        return self._scene_cache[key].copy()

    def video_preview(self):
        c = self.pv_canvas
        c.delete("all")
        try:
            gw, gh = max(64, int(self.w_var.get())), max(64, int(self.h_var.get()))
        except ValueError:
            self.pv_info.config(text="Enter a numeric width and height.")
            return
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        mode, scal = self.mode_var.get(), self.pv_scale.get()
        CW, CH = 560, 340
        k = min((CW - 40) / sw, (CH - 56) / sh)
        mw, mh = int(sw * k), int(sh * k)
        mx, my = (CW - mw) // 2, 14
        c.create_rectangle(mx - 7, my - 7, mx + mw + 7, my + mh + 7, fill="#0c0f12", outline="#3a444e")
        c.create_rectangle(mx, my, mx + mw, my + mh, fill="#000000", outline="")
        c.create_rectangle(CW // 2 - 40, my + mh + 7, CW // 2 + 40, my + mh + 15, fill="#1a1f25", outline="")
        c.create_rectangle(CW // 2 - 70, my + mh + 15, CW // 2 + 70, my + mh + 19, fill="#14181d", outline="")

        if mode == "Fullscreen":
            if scal == "Stretch":
                rw, rh = mw, mh
            elif scal == "Keep aspect":
                s = min(mw / gw, mh / gh)
                rw, rh = gw * s, gh * s
            else:
                rw, rh = gw * k, gh * k
        else:
            rw, rh = gw * k, gh * k
        if rw > mw or rh > mh:
            s = min(mw / rw, mh / rh)
            rw, rh = rw * s, rh * s
        rw, rh = max(8, int(rw)), max(8, int(rh))
        title = 9 if mode == "Windowed" else 0
        rx, ry = mx + (mw - rw) // 2, my + (mh - rh - title) // 2 + title

        img = self.scene_image(gw, gh)
        arr = np.asarray(img, np.float32) / 255.0
        arr = np.clip((arr ** (2.5 / max(self.gam_var.get(), 0.5))) * self.bri_var.get(), 0, 1)
        img = Image.fromarray((arr * 255).astype(np.uint8), "RGB").resize((rw, rh), Image.BILINEAR)
        self._pv_photo = ImageTk.PhotoImage(img)
        if title:
            c.create_rectangle(rx, ry - title, rx + rw, ry, fill="#2b6cb0", outline="")
            c.create_text(rx + 4, ry - title // 2, text="Counter-Strike", anchor="w", fill="#ffffff",
                          font=("Arial", 6))
        c.create_image(rx, ry, anchor="nw", image=self._pv_photo)

        g = math.gcd(gw, gh)
        ratio = "%d:%d" % (gw // g, gh // g) if gw // g <= 32 else "%.2f:1" % (gw / gh)
        info = "Monitor %dx%d   |   Game %dx%d (%s)   |   %s" % (sw, sh, gw, gh, ratio, mode)
        note = ""
        if mode == "Fullscreen" and scal == "Stretch":
            fx, fy = sw / gw, sh / gh
            d = (fx / fy - 1) * 100
            note = "Image is scaled x%.2f horizontally and x%.2f vertically -> everything looks %d%% %s." % (
                fx, fy, abs(round(d)), "wider" if d > 0 else "taller") if abs(d) > 1 else "Aspect ratios match - no distortion."
        elif mode == "Fullscreen" and scal == "Keep aspect":
            note = "Black bars fill the unused screen area; no distortion."
        elif mode == "Fullscreen":
            note = "Image shown at native size, centered (needs 'No scaling' in the GPU driver)."
        else:
            note = "Window shown at native size%s." % (" (clamped to the monitor)" if gw > sw or gh > sh else "")
        self.pv_info.config(text=info)
        self.pv_note.config(text=note + "   Brightness / gamma are applied to the preview.")

    # =================================================================
    #  EFFECTS
    # =================================================================
    EFFECT_CMDS = {
        "Dynamic lighting": ("r_dynamic", "1", "0"),
        "Shadows": ("r_shadows", "1", "0"),
        "Weather / rain": ("cl_weather", "1", "0"),
        "Fast sprites (simple smoke)": ("fastsprites", "2", "0"),
        "Smoke puffs": ("max_smokepuffs", "100", "0"),
        "Decals / bullet holes": ("r_decals", "4096", "0"),
        "Muzzle flash light": ("cl_muzzleflash", "1", "0"),
    }

    def tab_effects(self, f):
        p = self.panel(f, "SCREEN EFFECT MANAGER")
        p.pack(fill="x", pady=6)
        self.eff_vars = {}
        for name in self.EFFECT_CMDS:
            v = tk.BooleanVar(value=self.cfg["effects"].get(name, True))
            self.eff_vars[name] = v
            tk.Checkbutton(p, text=name, variable=v, bg=PANEL, fg=TXT, selectcolor=PANEL2,
                           activebackground=PANEL, activeforeground=TXT, font=("Arial", 10)
                           ).pack(anchor="w", padx=14, pady=2)
        p2 = self.panel(f, "LIGHTING  (also shown live in the VIDEO preview)")
        p2.pack(fill="x", pady=6)
        for text, var, lo, hi in [("Brightness", self.bri_var, 0.5, 3.0), ("Gamma", self.gam_var, 1.8, 3.0)]:
            r = tk.Frame(p2, bg=PANEL); r.pack(fill="x", padx=10, pady=4)
            self.label(r, text, width=12, anchor="w").pack(side="left")
            ttk.Scale(r, from_=lo, to=hi, variable=var, length=300).pack(side="left")
            val = self.label(r, f"{var.get():.2f}", width=6); val.pack(side="left", padx=8)
            var.trace_add("write", lambda *a, v=var, l=val: l.config(text=f"{v.get():.2f}"))

    # =================================================================
    #  LAUNCH
    # =================================================================
    def collect(self):
        self.cfg["game_dir"] = self.dir_var.get()
        self.cfg["width"] = int(self.w_var.get()); self.cfg["height"] = int(self.h_var.get())
        self.cfg["mode"] = self.mode_var.get(); self.cfg["pv_scale"] = self.pv_scale.get()
        self.cfg["fps_max"] = int(self.fps_var.get()); self.cfg["fps_override"] = self.fpso_var.get()
        self.cfg["effects"] = {k: v.get() for k, v in self.eff_vars.items()}
        self.cfg["brightness"] = round(self.bri_var.get(), 2); self.cfg["gamma"] = round(self.gam_var.get(), 2)
        self.cfg["last_map"] = self.map_var.get().strip()
        self.cfg["play_team"] = self.team_var.get()
        self.cfg["match"] = dict(mode=self.match_mode.get(), bots=int(self.match_bots.get()),
            money=int(self.match_money.get()), footsteps=self.match_steps.get())

    def apply_loadout(self):
        models = os.path.join(self.cs_dir(), "models")
        if not os.path.isdir(models):
            return
        pt = self.cfg["play_team"]
        other = "CT" if pt == "T" else "T"
        for file, _n, _a, teams, _c in WEAPONS:
            src_team = pt if has_team(pt, teams) else other
            path = self.cfg["loadout"][src_team].get(file)
            target = os.path.join(models, file + ".mdl")
            backup = target + ".orig"
            if path and os.path.exists(path):
                if os.path.exists(target) and not os.path.exists(backup):
                    shutil.copy2(target, backup)
                shutil.copy2(path, target)
            elif os.path.exists(backup):
                shutil.copy2(backup, target)
        self.mdl_cache.clear()

    def write_cfg(self):
        lines = [f"fps_max {self.cfg['fps_max']}", f"brightness {self.cfg['brightness']}",
                 f"gamma {self.cfg['gamma']}"]
        if self.cfg["fps_override"]:
            lines.append("fps_override 1")
        for name, (cvar, on, off) in self.EFFECT_CMDS.items():
            lines.append(f"{cvar} {on if self.cfg['effects'].get(name, True) else off}")
        lines.append("model %s" % self.cfg["loadout"][self.cfg["play_team"] + "_model"])
        c = self.cross_cfg
        lines += ['cl_crosshair_color "%s"' % c['color'], 'cl_crosshair_size %s' % c['size'],
                  'cl_crosshair_translucent %d' % int(c['translucent']), 'cl_dynamiccrosshair %d' % int(c['dynamic'])]
        os.makedirs(self.cs_dir(), exist_ok=True)
        with open(os.path.join(self.cs_dir(), "launcher.cfg"), "w") as f:
            f.write("\n".join(lines) + "\n")

    def play(self, local_match=False):
        try:
            self.collect()
            exe = os.path.join(self.cfg["game_dir"], "cstrike.exe")
            if not os.path.exists(exe):
                exe = os.path.join(self.cfg["game_dir"], "hl.exe")
            if not os.path.exists(exe):
                messagebox.showerror("Error", f"cstrike.exe not found in:\n{self.cfg['game_dir']}")
                return
            m = self.cfg["match"]
            if local_match and (not 0 <= m["bots"] <= 31 or not 800 <= m["money"] <= 16000):
                messagebox.showerror("Match settings", "Bots must be 0–31 and money $800–$16000."); return
            name = self.cfg["last_map"] if local_match else ""
            if local_match and not name:
                messagebox.showerror("Map", "Select an installed map first."); return
            prefix = {"Bomb defusal": "de_", "Hostage rescue": "cs_", "Assassination": "as_"}.get(m["mode"])
            if local_match and prefix and not name.lower().startswith(prefix):
                messagebox.showerror("Match settings", "Select a map matching the game mode."); return
            if name and (not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not os.path.isfile(os.path.join(self.cs_dir(), "maps", name + ".bsp"))):
                messagebox.showerror("Map", "Select an installed map."); return
            width, height = self.cfg["width"], self.cfg["height"]
            if width < 320 or height < 200:
                raise ValueError("Invalid resolution")
            self.apply_loadout()
            self.write_cfg()
            args = [exe, "-game", "cstrike", "-w", str(width), "-h", str(height), "-gl"]
            if self.cfg["mode"] == "Fullscreen":
                args.append("-fullscreen")
                if self.cfg["pv_scale"] == "Stretch":
                    args.append("-stretchaspect")
            else:
                args.append("-windowed")
                if self.cfg["mode"] == "Borderless window":
                    args.append("-noborder")
            args += ["+exec", "launcher.cfg"]
            if name:
                commands = ["log on", f"mp_footsteps {int(m['footsteps'])}", f"mp_startmoney {m['money']}",
                            "mp_autoteambalance 1", "mp_limitteams 1", "bot_join_after_player 0",
                            "bot_quota_mode normal", f"bot_quota {m['bots']}", "sv_restart 1"]
                with open(os.path.join(self.cs_dir(), "launcher_match.cfg"), "w") as f:
                    f.write("\n".join(commands) + "\n")
                # GoldSrc executes listenserver.cfg when starting a local server.
                # Use a separate config to avoid overwriting the user's file.
                args += ["+maxplayers", str(max(2, m["bots"] + 1)),
                         "+lservercfgfile", "launcher_match.cfg", "+map", name]
            if local_match:
                args += ["+log", "on"]
            self.proc = subprocess.Popen(args, cwd=self.cfg["game_dir"],
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.save(); self.set_status("Game running...")
        except ValueError:
            messagebox.showerror("Error", "Video and match settings must contain valid numbers.")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def sm_copy_all(self):
        if not self.sm_model or self.sm_img is None:
            messagebox.showinfo("Texture copy", "Select a texture first."); return
        m = self.sm_model
        protected = re.compile(r"view_skin|hand(?!le)|glove|finger", re.I)
        targets = [i for i,t in enumerate(m.textures) if i != self.sm_ti and not protected.search(t['name'])]
        if not targets:
            messagebox.showinfo("Texture copy", "No eligible texture slots found."); return
        names = ", ".join(m.textures[i]['name'] for i in targets)
        if not messagebox.askokcancel("Copy texture", "Replace these textures? Protected skin, hand, glove and finger textures are excluded:\n" + names): return
        self._copy_backup = (m, {i:m.get_image(i) for i in targets})
        source = self.sm_composite().convert("RGB")
        for i in targets: m.set_image(i, source)
        self.sm_view.draw(False)
        self.set_status("Copied texture to %d slots" % len(targets))

    def sm_copy_undo(self):
        backup = getattr(self, '_copy_backup', None)
        if not backup or backup[0] is not self.sm_model: return
        for i,img in backup[1].items(): self.sm_model.set_image(i,img)
        self._copy_backup = None
        self.sm_pick_texture(self.sm_ti)

    def tab_crosshair(self, f):
        self.cross_cfg = self.cfg.setdefault('crosshair', {})
        defaults = dict(color='50 250 50', size='auto', translucent=False, dynamic=True,
                        gap=4, thickness=2, length=9, t_style=False, dot=False,
                        dot_style='Square', lines=True, follow_recoil=False)
        for k,v in defaults.items(): self.cross_cfg.setdefault(k,v)
        p = self.panel(f, 'CROSSHAIR SETTINGS'); p.pack(anchor='nw', padx=12, pady=12)
        self.cross_canvas = tk.Canvas(p, width=420, height=180, bg='#68716b', highlightthickness=0)
        self.cross_canvas.pack(padx=12,pady=8)
        self.cross_vars = {}
        controls = tk.Frame(p,bg=PANEL); controls.pack(fill='x',padx=12)
        for i,(key,label,lo,hi) in enumerate([('gap','Gap',0,30),('thickness','Thickness',1,12),('length','Size / line length',1,40)]):
            v=tk.IntVar(value=self.cross_cfg[key]); self.cross_vars[key]=v
            self.label(controls,label).grid(row=i,column=0,sticky='w')
            tk.Scale(controls,from_=lo,to=hi,orient='horizontal',variable=v,length=220,bg=PANEL,fg=TXT,highlightthickness=0).grid(row=i,column=1,sticky='ew')
        for i,(key,label) in enumerate([('t_style','T style'),('lines','Lines on'),('dot','Dot on'),('follow_recoil','Follow recoil (preview)'),('translucent','Translucent')]):
            v=tk.BooleanVar(value=self.cross_cfg[key]); self.cross_vars[key]=v
            tk.Checkbutton(controls,text=label,variable=v,bg=PANEL,fg=TXT,selectcolor=PANEL2).grid(row=3+i//2,column=i%2,sticky='w')
        for i,(key,label,choices) in enumerate([('dot_style','Dot style',['Square','Round']),('size','In-game size',['auto','small','medium','large'])],6):
            v=tk.StringVar(value=self.cross_cfg[key]); self.cross_vars[key]=v
            self.label(controls,label).grid(row=i,column=0,sticky='w')
            ttk.Combobox(controls,textvariable=v,values=choices,state='readonly').grid(row=i,column=1,sticky='ew')
        v=tk.BooleanVar(value=self.cross_cfg['dynamic']); self.cross_vars['dynamic']=v
        for i,(label,value) in enumerate([('Static',False),('Dynamic',True)]):
            tk.Radiobutton(controls,text=label,variable=v,value=value,bg=PANEL,fg=TXT,selectcolor=PANEL2).grid(row=8,column=i,sticky='w')
        self.btn(p,'CHOOSE COLOR',self.cross_color).pack(pady=5)
        self.label(p,'Color, in-game size, transparency and static/dynamic apply on launch.\nOther controls are preview-only in standard CS 1.6.',justify='left').pack(padx=12,pady=8)
        for v in self.cross_vars.values(): v.trace_add('write',lambda *args:self.cross_update())
        self.cross_update(False)

    def cross_color(self):
        rgb,_ = colorchooser.askcolor(parent=self)
        if rgb: self.cross_cfg['color']=' '.join(str(int(x)) for x in rgb); self.cross_update()

    def cross_update(self, persist=True):
        self.cross_cfg.update({k:v.get() for k,v in self.cross_vars.items()})
        q=self.cross_cfg; c=self.cross_canvas; c.delete('all')
        rgb=tuple(map(int,q['color'].split()))
        if q['translucent']: rgb=tuple(int(x*.5+105*.5) for x in rgb)
        color='#%02x%02x%02x'%rgb
        x,y=210,90; g=q['gap']; n=q['length']; w=q['thickness']
        if q['lines']:
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                if q['t_style'] and dy==-1: continue
                c.create_line(x+dx*g,y+dy*g,x+dx*(g+n),y+dy*(g+n),fill=color,width=w)
        if q['dot']:
            r=max(1,w/2); draw=c.create_oval if q['dot_style']=='Round' else c.create_rectangle
            draw(x-r,y-r,x+r,y+r,fill=color,outline='')
        c.create_text(210,160,text=('Dynamic' if q['dynamic'] else 'Static')+(' | Follow recoil selected (not simulated)' if q['follow_recoil'] else ''),fill='white')
        if persist: self.save()

    SELL_VALUES = dict(Uncommon=2,Rare=4,Epic=9,Legendary=25,Mythic=53,Mystical=150)
    CASE_TIERS = [('Universal',5,'#aeb9c4'),('Uncommon',10,'#72b87b'),('Rare',20,'#559ce8'),('Epic',30,'#a46ce3'),('Legendary',40,'#e6ad45'),('Mythic',50,'#dc64ae'),('Mystical',60,'#ef6464')]

    def tab_cases(self,f):
        self.case_data=self.cfg.setdefault('cases',{'kills':0,'opened':[],'name':''})
        self.case_offsets={}; self.case_busy=False
        self.case_data.setdefault('universal_opened', 0)
        self.case_data.setdefault('skins', [])
        self.case_data.setdefault('opened', [])
        p=self.panel(f,'CASE COLLECTION'); p.pack(fill='both',expand=True)
        self.case_name=tk.StringVar(value=self.case_data.get('name',''))
        row=tk.Frame(p,bg=PANEL); row.pack(fill='x',padx=12,pady=8)
        self.label(row,'Exact in-game player name:').pack(side='left'); self.entry(row,self.case_name).pack(side='left',padx=8)
        self.btn(row,'SAVE NAME',self.case_set_name).pack(side='left')
        self.case_status=self.label(p,''); self.case_status.pack(anchor='w',padx=12)
        self.case_cards=tk.Frame(p,bg=PANEL); self.case_cards.pack(padx=12,pady=8,anchor='w')
        self.label(p, 'Rewards are fixed collections, not random draws.').pack(anchor='w',padx=12)
        self.label(p,'Free collection unlocks. Universal every 5 kills; other tiers once. Local logs required.').pack(anchor='w',padx=12,pady=8)
        self.case_refresh()

    def case_set_name(self):
        self.case_data['name']=self.case_name.get().strip(); self.save(); self.case_refresh()

    def repair_case_paths(self):
        """Reconnect saved collection entries to existing local model files."""
        root = os.path.join(DATA_DIR, 'case_skins')
        index = {}
        for folder, dirs, files in os.walk(root):
            parts = os.path.relpath(folder, root).split(os.sep)
            for filename in files:
                if filename.lower().endswith('.mdl'):
                    index.setdefault(filename.casefold(), []).append((parts, os.path.join(folder, filename)))
        changed = False
        for item in self.case_data.get('skins', []):
            key = item.get('key', '')
            rarity = item.get('rarity', '')
            if not key or not rarity: continue
            candidates = index.get((key + '.mdl').casefold(), [])
            matches = [path for parts, path in candidates if rarity.casefold() in [part.casefold() for part in parts]]
            expected = os.path.join(root, rarity, key + '.mdl')
            old = item.get('path', '')
            if os.path.isfile(expected): new = expected
            elif len(matches) == 1: new = matches[0]
            elif os.path.isfile(old): continue
            else: continue
            if old != new:
                item['path'] = new
                changed = True
        if changed:
            self.mdl_cache.clear()
            self.save()
        return changed

    def case_refresh(self):
        self.repair_case_paths()
        self.case_status.config(text='Recorded eliminations: %d | %s'%(self.case_data['kills'], 'Monitoring local logs'))
        for w in self.case_cards.winfo_children(): w.destroy()
        for i,(name,goal,color) in enumerate(self.CASE_TIERS):
            fr=tk.Frame(self.case_cards,bg=PANEL2); fr.grid(row=i//3,column=i%3,padx=5,pady=5)
            c=tk.Canvas(fr,width=170,height=85,bg=PANEL2,highlightthickness=0); c.pack()
            c.create_rectangle(19,22,151,73,fill='#343e49',outline=color,width=3); c.create_rectangle(19,22,151,40,fill=color,outline=color); c.create_rectangle(76,38,94,53,fill='#20252a',outline=color); c.create_rectangle(65,13,105,22,outline=color,width=3)
            c.configure(cursor='hand2')
            c.bind('<Button-1>', lambda e,n=name:self.case_inspect(n))
            title = self.label(fr,'%s | %d'%(name,goal),bg=PANEL2,fg=color)
            title.pack(); title.configure(cursor='hand2')
            title.bind('<Button-1>', lambda e,n=name:self.case_inspect(n))
            self.btn(fr,'PREVIEW CONTENTS',lambda n=name:self.case_inspect(n),size=9).pack(pady=2)
            opened=name in self.case_data['opened']; ready=self.case_data['kills']>=goal
            if name == 'Universal':
                opened=False; ready=self.case_data['kills']//5 > self.case_data['universal_opened']
                progress='%d available | %d/5' % (max(0,self.case_data['kills']//5-self.case_data['universal_opened']), self.case_data['kills']%5)
            else: progress='%d/%d' % (min(goal,self.case_data['kills']),goal)
            self.label(fr,progress,bg=PANEL2).pack()
            self.label(fr,'%d skins' % sum(name=='Universal' or x['rarity']==name for x in self.case_data['skins']),bg=PANEL2).pack()
            self.btn(fr,'COLLECTED' if opened else 'CLAIM' if ready else 'LOCKED',lambda n=name:self.case_open(n),size=9).pack(pady=5)

    def case_owned(self,item):
        key=item["key"]
        folder=SKINS_DIR if item["pose"] != "player" else os.path.join(self.cs_dir(),"models","player",key)
        return os.path.isfile(os.path.join(folder,key+".mdl"))

    def case_inspect(self, name):
        self.repair_case_paths()
        win = tk.Toplevel(self)
        win.title(name + " — Case contents")
        win.configure(bg=BG)
        win.geometry("850x560")
        outer = tk.Frame(win, bg=BG); outer.pack(fill="both", expand=True, padx=10, pady=10)
        left = tk.Frame(outer, bg=PANEL); left.pack(side="left", fill="both", expand=True)
        right = tk.Frame(outer, bg=PANEL2); right.pack(side="right", fill="both", expand=True)
        self.label(left, name + " COLLECTION").pack(pady=8)
        listing = tk.Frame(left, bg=PANEL); listing.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(listing); scroll.pack(side="right", fill="y")
        lb = tk.Listbox(listing, bg=PANEL2, fg=TXT, width=34, exportselection=False, yscrollcommand=scroll.set)
        lb.pack(side="left", fill="both", expand=True); scroll.config(command=lb.yview)
        info = self.label(right, "Select a skin", bg=PANEL2); info.pack(pady=8)
        view = Viewer(right, w=440, h=330, auto=False); view.pack(padx=5, pady=5)
        items = []
        colors = {n:c for n,_,c in self.CASE_TIERS}
        def select(event=None):
            sel = lb.curselection()
            if not sel: return
            item = items[sel[0]]
            if not os.path.isfile(item['path']):
                self.repair_case_paths()
            model, error = self.load_mdl(item['path'], item.get('pose','weapon'))
            if not os.path.isfile(item['path']):
                error = 'Case model missing: ' + item['key'] + '.mdl'
            info.config(text=item['key'].replace('__',' | ') + ' — ' + item['rarity'], fg=colors.get(item['rarity'],TXT))
            view.set_model(model, error or 'Model unavailable', item.get('pose','weapon'))
        def refresh():
            self.repair_case_paths()
            selected = lb.curselection()
            previous = items[selected[0]].get('path') if selected and selected[0] < len(items) else None
            items[:] = [x for x in self.case_data['skins'] if name == 'Universal' or x['rarity'] == name]
            lb.delete(0,'end')
            for i,item in enumerate(items):
                lb.insert('end', item['key'].replace('__',' | ') + ' [' + item['rarity'] + ']')
                lb.itemconfig(i, fg=colors.get(item['rarity'],TXT))
            if items:
                idx = next((i for i,x in enumerate(items) if x['path']==previous),0)
                lb.selection_set(idx); lb.see(idx); select()
            else:
                info.config(text='No skins yet. Add skins in Skin Maker.', fg=TXT)
                view.set_model(None, 'Empty collection')
        def remove_selected():
            sel = lb.curselection()
            if not sel: return
            if self.case_busy:
                messagebox.showinfo('Remove skin', 'Wait until the collection finishes opening.'); return
            item = items[sel[0]]
            if not messagebox.askyesno('Remove skin', 'Remove '+item['key']+' from '+item['rarity']+'? Inventory copies will remain.', parent=win): return
            try:
                path = item['path']
                root = os.path.realpath(os.path.join(DATA_DIR, 'case_skins'))
                if os.path.commonpath([root, os.path.realpath(path)]) != root:
                    raise OSError('Skin is outside the case folder.')
                self.remove_skin_files(path)
                self.case_data['skins'][:] = [x for x in self.case_data['skins'] if x['path'] != path]
                self.save(); self.mdl_cache.clear(); self.case_refresh(); refresh()
            except OSError as e: messagebox.showerror('Remove skin', str(e), parent=win)
        lb.bind('<<ListboxSelect>>', select)
        self.btn(left, 'REMOVE SKIN', remove_selected).pack(pady=6)
        self.btn(left, 'REFRESH CONTENTS' , refresh).pack(pady=6)
        self.btn(left, 'CLOSE', win.destroy).pack(pady=6)
        refresh()

    def case_open(self,name):
        tier=next(t for t in self.CASE_TIERS if t[0]==name)
        if self.case_busy or self.case_data['kills']<tier[1]: return
        if name == 'Universal':
            if self.case_data['kills']//5 <= self.case_data['universal_opened']: return
        elif name in self.case_data['opened']: return
        pool = [x for x in self.case_data['skins'] if (name=='Universal' or x['rarity']==name) and os.path.isfile(x['path'])]
        if not pool: messagebox.showinfo('Collection','Add skins to this collection in Skin Maker first.'); return
        pool = [item for item in pool if not self.case_owned(item)]
        if not pool:
            messagebox.showinfo('Collection', 'All available designs are already owned.'); return
        self.case_busy = True
        try:
            for item in pool: self.case_claim_skin(item)
            if name == 'Universal': self.case_data['universal_opened'] += 1
            else: self.case_data['opened'].append(name)
            self.save(); self.set_status('Collection unlocked: %d skins' % len(pool))
        except OSError as e: messagebox.showerror('Collection', str(e))
        finally: self.case_busy=False; self.case_refresh()

    def reveal_skin(self, item, pool):
        win=tk.Toplevel(self); win.title('Purchased skin reveal')
        c=tk.Canvas(win,width=620,height=130,bg=PANEL2); c.pack()
        cards=[pool[j%len(pool)] if pool else item for j in range(12)]; cards[8]=item
        photos=[]
        for card in cards:
            try:
                model=MDL(card["path"],card["pose"])
                photos.append(ImageTk.PhotoImage(model.render(104,65,.35,.1,fit=True)))
            except Exception: photos.append(None)
        win._reveal_photos=photos
        colors={n:col for n,_,col in self.CASE_TIERS}
        def frame(i):
            if not win.winfo_exists(): return
            c.delete('all'); offset=960*(1-(1-i/40)**3)
            for j in range(12):
                x=310+j*120-offset
                c.create_rectangle(x-57,20,x+57,105,fill=colors[item['rarity']] if j==8 else PANEL,outline=DIM)
                if photos[j]: c.create_image(x,53,image=photos[j])
                c.create_text(x,94,text=cards[j]['key'][:18],width=110,fill=TXT)
            c.create_line(310,0,310,130,fill='white',width=2)
            if i<40: win.after(30,lambda:frame(i+1))
        frame(0)

    def batch_window(self, parent):
        import uuid
        win=self.panel(parent, "SKIN RANDOMIZER"); win.pack(fill="x", padx=6, pady=4)
        count=tk.IntVar(value=3)
        self._slider(win, "Quantity", count, 1, 10)
        flags={r:tk.BooleanVar(value=True) for r in self.SELL_VALUES}
        for r,v in flags.items():
            tk.Checkbutton(win, text=r, variable=v, bg=PANEL, fg=TXT, selectcolor=PANEL2, activebackground=PANEL, activeforeground=TXT, font=('Arial', 10), highlightthickness=0).pack(anchor='w', padx=10, pady=2)
        generated=[]; status=self.label(win, 'Generate free cosmetic designs', fg=DIM, wraplength=250); status.pack(fill='x', padx=10, pady=8)
        palettes=['#659b73','#528bd1','#a45ce0','#e4ad43','#df62b1','#ef6464']
        def generate():
            if not getattr(self,"sm_model",None) or not self.sm_file:
                status.config(text="Select a model first"); return
            allowed=[r for r,v in flags.items() if v.get()]
            if not allowed: return
            rng=np.random.default_rng(); generated.clear()
            old=(self.col1,self.col2,self.pat_seed.get())
            try:
                for _ in range(count.get()):
                    r=str(rng.choice(allowed)); rank=list(flags).index(r)
                    self.col1=palettes[rank]; self.col2='#%06x'%int(rng.integers(0,16777216)); self.pat_seed.set(str(rng.integers(0,2**31)))
                    pattern=str(rng.choice(EXTRA_PATTERNS if rank>=3 else ['Camo','Stripes','Marble','Aurora','Gradient']))
                    model=MDL(self.sm_model.path,self.sm_pose)
                    for i,t in enumerate(model.textures):
                        if not re.search(r'view_skin|hand(?!le)|glove|finger',t['name'],re.I): model.set_image(i,self.make_pattern(pattern,(t['w'],t['h'])))
                    key=self.sm_file+'__'+pattern.replace(' ','_')+'_'+uuid.uuid4().hex[:8]
                    generated.append((model,key,r,self.sm_pose))
                status.config(text='Generated '+str(len(generated))+' designs')
            except Exception as e: messagebox.showerror('Generator',str(e),parent=self)
            finally: self.col1,self.col2=old[:2]; self.pat_seed.set(old[2])
        def add(case):
            try:
                for model,key,r,pose in generated:
                    folder=os.path.join(DATA_DIR,'case_skins',r) if case else (os.path.join(self.cs_dir(),'models','player',key) if pose=='player' else SKINS_DIR)
                    os.makedirs(folder,exist_ok=True); path=os.path.join(folder,key+'.mdl'); model.save(path)
                    if case:
                        pool=self.case_data['skins']; pool[:]=[x for x in pool if x['path']!=path]; pool.append(dict(path=path,key=key,rarity=r,pose=pose))
                    else: self.cfg.setdefault('skin_rarities',{})[os.path.normcase(os.path.abspath(path))]=r
                self.inv_built=False; self.mdl_cache.clear(); self.save(); self.case_refresh(); status.config(text='Saved '+str(len(generated))+' designs')
            except Exception as e: messagebox.showerror('Generator',str(e),parent=self)
        b=self.btn(win, 'GENERATE 3 SKINS', generate, GREEN, size=10); b.pack(fill='x', padx=10, pady=4)
        count.trace_add('write',lambda *a:b.config(text='GENERATE %d SKINS'%count.get()))
        self.btn(win, 'ADD GENERATED TO INVENTORY', lambda:add(False), size=9).pack(fill='x', padx=10, pady=4)
        self.btn(win, 'ADD GENERATED TO CASE', lambda:add(True), size=9).pack(fill='x', padx=10, pady=(4,10))

    def case_baseline(self):
        from pathlib import Path
        self.case_offsets={str(p):p.stat().st_size for p in Path(self.cs_dir(),'logs').glob('*.log')}

    def case_poll(self):
        from pathlib import Path
        try:
            if True:
                name=self.case_data.get('name',''); count=0
                for p in Path(self.cs_dir(),'logs').glob('*.log'):
                    key=str(p); pos=self.case_offsets.get(key,0)
                    with p.open('rb') as f:
                        if p.stat().st_size<pos: pos=0
                        f.seek(pos); data=f.read(1024*1024)
                    end=data.rfind(b'\n')+1; self.case_offsets[key]=pos+end
                    for line in data[:end].decode('latin1').splitlines():
                        m=re.search(r'"(.*?)<\d+><[^>]*><[^>]*>" killed "(.*?)<\d+><[^>]*><[^>]*>"',line)
                        if name and m and m[1]==name and m[2]!=name: count+=1
                if count: self.case_data['kills']+=count; self.save(); self.case_refresh()
            self.case_status.config(text='Recorded eliminations: %d | %s'%(self.case_data['kills'],'Monitoring local logs'))
        except OSError as e: self.case_status.config(text='Log unavailable: '+str(e))
        finally: self.after(1000,self.case_poll)

    def shutdown_game(self):
        killed = False
        if self.proc and self.proc.poll() is None:
            self.proc.kill(); killed = True
        if sys.platform.startswith("win"):
            r = subprocess.run(["taskkill", "/F", "/IM", "cstrike.exe"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            killed = killed or r.returncode == 0
        else:
            subprocess.run(["pkill", "-9", "hl_linux"], capture_output=True)
        self.set_status("Game terminated." if killed else "No game process found.")

    def save(self):
        try:
            with open(CONFIG_FILE+".tmp", "w") as f:
                json.dump(self.cfg, f, indent=2)
            os.replace(CONFIG_FILE+".tmp", CONFIG_FILE)
        except Exception:
            pass

    def close(self):
        try:
            self.collect()
        except Exception:
            pass
        self.save(); self.destroy()



class StudioLauncher(Launcher):
    LAYOUTS = ("Top tabs", "Left rail", "Right rail", "Bottom dock", "Compact dropdown", "Two-row dashboard", "Left compact", "Right compact", "Top centered", "Bottom centered")
    PAGES = ("PLAY", "INVENTORY", "SKIN MAKER", "VIDEO", "EFFECTS", "APPEARANCE", "CASES", "CROSSHAIR", "GAME")

    def _topbar(self):
        self.menu_frame = tk.Frame(self, bg=TOPBAR)
        self.menu_frame.pack(side="top", fill="x")
        self.nav = {}
        self.compact_nav = ttk.Combobox(self.menu_frame, state="readonly", values=self.PAGES)
        self.compact_nav.set("PLAY")
        self.compact_nav.bind("<<ComboboxSelected>>", lambda e: self.show(self.compact_nav.get()))
        self.layout_var = tk.StringVar(value=self.cfg.get("menu_layout", self.LAYOUTS[0]))
        if self.layout_var.get() not in self.LAYOUTS: self.layout_var.set(self.LAYOUTS[0])
        self.layout_picker = ttk.Combobox(self.menu_frame, state="readonly", values=self.LAYOUTS, textvariable=self.layout_var, width=20)
        self.layout_picker.bind("<<ComboboxSelected>>", lambda e: self.relayout())
        self.nav_area = tk.Frame(self.menu_frame, bg=TOPBAR)
        self.relayout()

    def relayout(self):
        i = self.LAYOUTS.index(self.layout_var.get())
        self.cfg["menu_layout"] = self.layout_var.get()
        for w in self.nav_area.winfo_children(): w.destroy()
        self.nav = {}
        self.menu_frame.pack_forget()
        side = {1:"left",2:"right",3:"bottom",6:"left",7:"right",9:"bottom"}.get(i,"top")
        self.menu_frame.pack(side=side, fill="y" if side in ("left","right") else "x", **({"before": self.pack_slaves()[0]} if self.pack_slaves() else {}))
        for w in (self.layout_picker,self.compact_nav,self.nav_area): w.pack_forget()
        self.layout_picker.pack(side="top" if side in ("left","right") or i==5 else "right", padx=4,pady=4)
        if i in (4,6,7):
            self.compact_nav.pack(side="top" if i!=4 else "left",padx=4,pady=4)
        else:
            self.nav_area.pack(side="top" if i in (1,2,5,8,9) else "left", padx=3,pady=3)
            for j,n in enumerate(self.PAGES):
                b=tk.Label(self.nav_area,text=n,bg=TOPBAR,fg=TXT,font=("Consolas" if i in (1,5,8) else "Arial",9 if i!=5 else 11,"bold"),padx=5,pady=7,cursor="hand2")
                b.bind("<Button-1>",lambda e,n=n:self.show(n)); self.nav[n]=b
                if i==5: b.grid(row=j//4,column=j%4,sticky="ew")
                else: b.pack(side="top" if i in (1,2) else "left",fill="x")
        if hasattr(self,"tabs"):
            self.save()
            self.after_idle(self._resize_page)

    def tab_appearance(self, f):
        super().tab_appearance(f)
        p=self.panel(f,"WORKSPACE UTILITIES")
        p.pack(fill="x",padx=8,pady=8)
        self.btn(p,"EXPORT SETTINGS",self.export_settings).pack(side="left",padx=4,pady=6)
        self.btn(p,"COPY DIAGNOSTICS",self.diagnostics).pack(side="left",padx=4,pady=6)
        self.btn(p,"CLEAR PREVIEW CACHE",self.clear_cache).pack(side="left",padx=4,pady=6)
        self.btn(p,"RESET WINDOW SIZE",self.reset_window).pack(side="left",padx=4,pady=6)
        tools = self.panel(f, "MAINTENANCE")
        tools.pack(fill="x", padx=8, pady=8)
        for i,(label,action) in enumerate((("Validate installation",self.validate_install),("Open data folder",lambda:self.open_folder(DATA_DIR)),("Open skin folder",lambda:self.open_folder(SKINS_DIR)),("Save settings now",self.save),("Copy game path",self.copy_game_path),("Disable animations",self.disable_animations))):
            self.btn(tools,label,action).pack(side="left",padx=4,pady=4)

    def validate_install(self):
        root=self.cfg.get("game_dir", "")
        checks=[("Game directory",os.path.isdir(root)),("Game executable",any(os.path.isfile(os.path.join(root,n)) for n in ("hl.exe","cstrike.exe","hl_linux"))),("Game resources",os.path.isdir(self.cs_dir())),("Models folder",os.path.isdir(os.path.join(self.cs_dir(),"models")))]
        messagebox.showinfo("Installation check", "\n".join(("OK: " if ok else "Missing: ")+name for name,ok in checks))

    def open_folder(self,path):
        try:
            os.makedirs(path,exist_ok=True)
            if sys.platform.startswith("win"): os.startfile(path)
            else: subprocess.Popen(["open" if sys.platform=="darwin" else "xdg-open",path])
        except OSError as e: messagebox.showerror("Folder",str(e))

    def copy_game_path(self):
        self.clipboard_clear(); self.clipboard_append(self.cs_dir()); self.set_status("Game path copied")

    def disable_animations(self):
        self.ap["animations"]=False
        self.ap["wallpaper_on"]=False
        self.apply_appearance(); self.save()
        self.set_status("Animations and wallpaper disabled")


    def export_settings(self):
        path=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("JSON","*.json")])
        if path:
            try:
                self.collect()
                with open(path,"w",encoding="utf8") as f: json.dump(self.cfg,f,indent=2)
                self.set_status("Settings exported")
            except Exception as e: messagebox.showerror("Export",str(e))

    def diagnostics(self):
        text=f"Python {sys.version.split()[0]} | Tk {tk.TkVersion} | NumPy {np.__version__} | Window {self.winfo_width()}x{self.winfo_height()} | Game folder exists: {os.path.isdir(self.cs_dir())}"
        self.clipboard_clear(); self.clipboard_append(text); self.set_status("Diagnostics copied")

    def clear_cache(self):
        self.mdl_cache.clear(); self._scene_cache.clear(); self.thumbs.clear(); self.inv_built=False
        self.set_status("Preview cache cleared")

    def reset_window(self):
        self.attributes("-fullscreen",False)
        self.geometry(f"{min(1200,self.winfo_screenwidth()-80)}x{min(800,self.winfo_screenheight()-100)}")

    def shutdown_game(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate(); self.set_status("Stop requested for launched game")
        else: self.set_status("No launcher-owned game process running")



class SingleFileLauncher(StudioLauncher):
    THEMES = dict(StudioLauncher.THEMES, Matrix="#39ff14")

    def _appearance_init(self):
        self.cfg.setdefault("appearance", {}).setdefault("theme", "Matrix")
        super()._appearance_init()

    def report_callback_exception(self, exc, value, tb):
        import traceback
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(os.path.join(DATA_DIR, "errors.log"), "a", encoding="utf8") as f:
            traceback.print_exception(exc, value, tb, file=f)
        messagebox.showerror("Launcher error", str(value), parent=self)

    def tab_skin(self, f):
        super().tab_skin(f)
        self.sm_redo_stack = []
        self.symmetry = tk.BooleanVar(value=False)
        p = self.panel(f, "TEXTURE WORKSHOP")
        p.pack(side="left", fill="y", padx=6)
        tk.Checkbutton(p, text="Mirror brush", variable=self.symmetry, bg=PANEL, fg=TXT, selectcolor=PANEL2).pack(anchor="w")
        for name, fn in [("Redo", self.redo_texture), ("Compare original", self.compare_texture), ("Export PNG", self.export_texture), ("Add text", self.text_texture), ("Gradient", self.gradient_texture), ("Random palette", self.random_palette)]:
            self.btn(p, name, fn).pack(fill="x", padx=5, pady=2)
        from PIL import ImageFilter
        for name, fn in [("Grayscale", ImageOps.grayscale), ("Invert", ImageOps.invert), ("Autocontrast", ImageOps.autocontrast), ("Equalize", ImageOps.equalize), ("Flip horizontal", ImageOps.mirror), ("Flip vertical", ImageOps.flip), ("Sharpen", lambda im: im.filter(ImageFilter.SHARPEN)), ("Smooth", lambda im: im.filter(ImageFilter.SMOOTH)), ("Emboss", lambda im: im.filter(ImageFilter.EMBOSS)), ("Posterize", lambda im: ImageOps.posterize(im, 4))]:
            self.btn(p, name, lambda fn=fn: self.transform_texture(fn)).pack(fill="x", padx=5, pady=2)

    def sm_pick_texture(self, i):
        super().sm_pick_texture(i)
        self.sm_redo_stack = []

    def push_undo(self):
        super().push_undo()
        self.sm_redo_stack = []

    def sm_undo_do(self):
        if self.sm_undo:
            self.sm_redo_stack.append(self.sm_img.copy())
        super().sm_undo_do()

    def redo_texture(self):
        if self.sm_redo_stack:
            self.sm_undo.append(self.sm_img.copy())
            self.sm_img = self.sm_redo_stack.pop()
            self.sm_redraw(); self.sm_commit()

    def stroke(self, a, b, erase):
        super().stroke(a, b, erase)
        if self.symmetry.get():
            w = self.sm_img.width - 1
            super().stroke((w-a[0], a[1]), (w-b[0], b[1]), erase)

    def transform_texture(self, fn):
        if self.sm_img is None: return
        result = fn(self.sm_img.copy().convert("RGB")).convert("RGB")
        self.push_undo(); self.sm_img = result
        self.sm_redraw(); self.sm_commit()

    def gradient_texture(self):
        self.transform_texture(lambda im: ImageOps.colorize(Image.linear_gradient("L").resize(im.size), self.col1, self.col2))

    def random_palette(self):
        rng = np.random.default_rng()
        self.col1, self.col2 = ["#%02x%02x%02x" % tuple(int(v) for v in rng.integers(0,256,3)) for _ in range(2)]
        self.sw1.config(bg=self.col1); self.sw2.config(bg=self.col2)

    def text_texture(self):
        if self.sm_img is None: return
        from tkinter import simpledialog
        from PIL import ImageFont
        text = simpledialog.askstring("Texture text", "Text to add:", parent=self)
        if not text: return
        size = simpledialog.askinteger("Text size", "Font size in pixels", minvalue=6, maxvalue=256, initialvalue=24, parent=self)
        if size is None: return
        path = filedialog.askopenfilename(title="Optional custom font (Cancel for default)", filetypes=[("Fonts", "*.ttf *.otf")])
        font = ImageFont.truetype(path, size) if path else ImageFont.load_default()
        def draw(im):
            ImageDraw.Draw(im).text((im.width//2, im.height//2), text, fill=self.col1, font=font, anchor="mm" if path else None)
            return im
        self.transform_texture(draw)

    def export_texture(self):
        if self.sm_img is None: return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path: self.sm_img.save(path)

    def compare_texture(self):
        if self.sm_img is None: return
        win = tk.Toplevel(self); win.title("Original / edited")
        win.photos = []
        for name, im in [("Original", self.sm_orig), ("Edited", self.sm_img)]:
            pic = im.copy(); pic.thumbnail((400,400)); photo = ImageTk.PhotoImage(pic); win.photos.append(photo)
            tk.Label(win, text=name, image=photo, compound="top").pack(side="left", padx=8, pady=8)



class ExtendedLauncher(SingleFileLauncher):
    def tab_skin(self, f):
        super().tab_skin(f)
        p = self.panel(f, "PROJECT TOOLS")
        p.pack(side="left", fill="y", padx=4)
        for name, fn in [("Save texture project", self.project_save), ("Restore texture project", self.project_load), ("Random gradient", self.random_gradient), ("Rotate colors", self.rotate_colors), ("Texture information", self.texture_info)]:
            self.btn(p, name, fn).pack(fill="x", padx=4, pady=3)

    def random_gradient(self):
        self.random_palette(); self.gradient_texture()

    def rotate_colors(self):
        self.transform_texture(lambda im: Image.merge("RGB", (im.split()[1], im.split()[2], im.split()[0])))

    def texture_info(self):
        if self.sm_img is not None:
            messagebox.showinfo("Texture", f"{self.sm_img.width} × {self.sm_img.height} pixels\nMode: {self.sm_img.mode}\nTexture index: {self.sm_ti}")

    def project_save(self):
        if self.sm_img is None: return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG texture project", "*.png")])
        if path: self.sm_img.save(path)

    def project_load(self):
        if self.sm_img is None: return
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.bmp")])
        if path:
            with Image.open(path) as im: result = im.convert("RGB").resize(self.sm_img.size)
            self.transform_texture(lambda _: result)

    def tab_appearance(self, f):
        super().tab_appearance(f)
        p = self.panel(f, "EXTRA WORKSPACE TOOLS")
        p.pack(fill="x", padx=8, pady=8)
        for name, fn in [("Inspect settings backup", self.settings_backup), ("Screenshot gallery", self.gallery), ("Safe appearance", self.disable_animations), ("Open error log folder", lambda: self.open_folder(DATA_DIR))]:
            self.btn(p, name, fn).pack(side="left", padx=4, pady=4)

    def settings_backup(self):
        self.collect(); self.save()
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path: shutil.copy2(CONFIG_FILE, path)

    def gallery(self):
        path = filedialog.askdirectory(title="Choose screenshot folder")
        if not path: return
        win = tk.Toplevel(self); win.title("Screenshot gallery")
        files = sorted(n for n in os.listdir(path) if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        listing = tk.Listbox(win, width=35); listing.pack(side="left", fill="y")
        preview = tk.Label(win); preview.pack(side="right", fill="both", expand=True)
        for n in files: listing.insert("end", n)
        def select(event):
            if not listing.curselection(): return
            with Image.open(os.path.join(path, files[listing.curselection()[0]])) as im:
                pic = im.convert("RGB"); pic.thumbnail((700, 500))
            preview.photo = ImageTk.PhotoImage(pic); preview.configure(image=preview.photo)
        listing.bind("<<ListboxSelect>>", select)

class PageSwitcher(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=TOPBAR)
        self.pages = []
        self.buttons = []
        self.selected = None

    def add(self, panel, text):
        panel.pack_forget()
        self.pages.append(panel)
        button = tk.Button(self, text=text, relief="flat", bg=PANEL2, fg=TXT,
                           activebackground=PANEL, activeforeground=TXT,
                           command=lambda p=panel: self.select(p))
        button.pack(side="left", padx=2, pady=3)
        self.buttons.append(button)

    def select(self, panel):
        for p in self.pages:
            p.pack_forget()
        panel.pack(in_=self.master, side="top", fill="both", expand=True, after=self)
        panel.lift()
        self.selected = panel
        for p, b in zip(self.pages, self.buttons):
            b.configure(relief="sunken" if p is panel else "flat")
        self.after_idle(self.winfo_toplevel()._resize_page)

class SkinPreview(Viewer):
    def draw(self, fast=False):
        if self.model is None or self.kind == "player":
            return super().draw(fast)
        self._show(self.model.render(self.W,self.H,0,0,ss=1.0,bg=(72,76,80),first_person=True))

class CompactLauncher(ExtendedLauncher):
    def tab_skin(self, f):
        super().tab_skin(f)
        panels = list(f.pack_slaves())
        left, center, right, save_panel, generator, workshop, projects = panels
        for panel in panels: panel.pack_forget()
        page = tk.Frame(f, bg=PANEL)
        save_panel.pack_forget()
        save_panel.grid(in_=f,row=1,column=2,sticky="nsew",padx=3,pady=3)
        left.grid(row=0,column=0,rowspan=2,sticky="nsew",padx=3,pady=3)
        center.grid(row=0,column=1,sticky="nsew",padx=3,pady=3)
        right.grid(row=0,column=2,columnspan=2,sticky="nsew",padx=3,pady=3)
        generator.grid(row=1,column=3,sticky="nsew",padx=3,pady=3)
        for col, weight in enumerate((0,2,1,1)): f.columnconfigure(col,weight=weight)
        f.rowconfigure(1,weight=1)
        advanced_bar=tk.Frame(f,bg=TOPBAR)
        advanced_bar.grid(row=1,column=1,sticky="new",padx=3,pady=3)
        advanced_host=tk.Frame(f,bg=PANEL,width=280,height=330)
        advanced_host.grid(row=1,column=1,sticky="nsew",padx=3,pady=(34,3))
        def switch(panel):
            for w in (workshop,projects,page): w.place_forget()
            panel.place(in_=advanced_host,relwidth=1,relheight=1)
            panel.lift()
        for name,panel in (("Workshop",workshop),("Projects",projects),("Filters",page)):
            tk.Button(advanced_bar,text=name,command=lambda p=panel:switch(p)).pack(side="left",expand=True,fill="x")
        f.rowconfigure(0,weight=1)
        self.sm_canvas.configure(width=280,height=280)
        self.sm_canvas.pack_configure(fill="both",expand=True)
        self.sm_view.pack_configure(fill="both",expand=True)
        self.sm_view.pack_propagate(False)
        self.sm_view.configure(width=320,height=270)
        self.sm_view.lbl.pack_configure(fill="both",expand=True)
        def resize_texture(event):
            if self.sm_img is None or event.width < 8 or event.height < 8: return
            self.sm_zoom=min(event.width/self.sm_img.width,event.height/self.sm_img.height)
            self.sm_redraw(); self.sm_draw_uv()
        self.sm_canvas.bind("<Configure>",resize_texture,add="+")
        def resize_preview(event):
            if event.width < 8 or event.height < 8: return
            view=self.sm_view
            if getattr(view,"_resize_job",None): view.after_cancel(view._resize_job)
            def redraw():
                view._resize_job=None
                view.W,view.H=view.lbl.winfo_width(),view.lbl.winfo_height()
                view.blank=ImageTk.PhotoImage(Image.new("RGB",(view.W,view.H),(27,32,38)))
                view.draw(False)
            view._resize_job=view.after(80,redraw)
        self.sm_view.lbl.bind("<Configure>",resize_preview,add="+")
        children=list(workshop.pack_slaves())
        for w in children: w.pack_forget()
        for i,w in enumerate(children):
            w.grid(row=i if i<2 else 2+(i-2)//2,column=0 if i<2 else (i-2)%2,columnspan=2 if i<2 else 1,sticky="ew",padx=1,pady=1)
            if isinstance(w,tk.Label): w.configure(font=("Arial",8),padx=3,pady=2)
        switch(workshop)
        from PIL import ImageFilter
        filters = [
            ("Blur", lambda im: im.filter(ImageFilter.BLUR)),
            ("Gaussian blur", lambda im: im.filter(ImageFilter.GaussianBlur(2))),
            ("Median", lambda im: im.filter(ImageFilter.MedianFilter(3))),
            ("Detail", lambda im: im.filter(ImageFilter.DETAIL)),
            ("Edge enhance", lambda im: im.filter(ImageFilter.EDGE_ENHANCE)),
            ("Contour", lambda im: im.filter(ImageFilter.CONTOUR)),
            ("Find edges", lambda im: im.filter(ImageFilter.FIND_EDGES)),
            ("Solarize", lambda im: ImageOps.solarize(im,128)),
            ("Sepia", lambda im: ImageOps.colorize(im.convert("L"), "#29180d", "#ffe2ac")),
            ("Rotate 180", lambda im: im.rotate(180)),
            ("Brighten", lambda im: ImageEnhance.Brightness(im).enhance(1.2)),
            ("Darken", lambda im: ImageEnhance.Brightness(im).enhance(.8)),
            ("Contrast +", lambda im: ImageEnhance.Contrast(im).enhance(1.3)),
            ("Contrast -", lambda im: ImageEnhance.Contrast(im).enhance(.7)),
            ("Saturate", lambda im: ImageEnhance.Color(im).enhance(1.5)),
            ("Desaturate", lambda im: ImageEnhance.Color(im).enhance(.5)),
            ("Pixelate", lambda im: im.resize((max(1,im.width//8),max(1,im.height//8)),Image.BOX).resize(im.size,Image.NEAREST)),
            ("Red channel", lambda im: im.getchannel("R")),
            ("Green channel", lambda im: im.getchannel("G")),
            ("Blue channel", lambda im: im.getchannel("B")),
            ("Duotone", lambda im: ImageOps.colorize(im.convert("L"),self.col1,self.col2)),
            ("Threshold", lambda im: im.convert("L").point(lambda x: 255 if x>=128 else 0)),
        ]
        for i,(name,fn) in enumerate(filters):
            self.btn(page,name,lambda fn=fn:self.transform_texture(fn),size=8,pad=(3,4)).grid(row=i//2,column=i%2,sticky="ew",padx=1,pady=1)
        self.btn(page,"Export UV map",self.export_uv).grid(row=11,column=0,sticky="ew")
        self.btn(page,"Copy palette",self.copy_palette).grid(row=11,column=1,sticky="ew")
        self.btn(page,"Random filter",lambda:self.transform_texture(filters[int(np.random.randint(len(filters)))][1])).grid(row=12,column=0,columnspan=2,sticky="ew")
        for i in range(3): page.columnconfigure(i,weight=1)

    def export_uv(self):
        if self.sm_img is None or self.sm_model is None: return
        path=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png")])
        if not path: return
        im=Image.new("RGB",self.sm_img.size,"black")
        d=ImageDraw.Draw(im)
        for edge in self.sm_model.uv_edges(self.sm_ti): d.line(edge,fill="white")
        im.save(path)

    def copy_palette(self):
        self.clipboard_clear(); self.clipboard_append(self.col1+" "+self.col2)

    def tab_appearance(self,f):
        super().tab_appearance(f)
        panels=list(f.pack_slaves())
        book=PageSwitcher(f)
        for i,panel in enumerate(panels):
            panel.pack_forget()
            book.add(panel,text=("Theme & wallpaper", "Workspace", "Maintenance", "Extras")[i] if i < 4 else str(i+1))
            # Wrap wide rows of utility buttons into a grid.
            children=list(panel.pack_slaves())
            if len(children)>3 and all(isinstance(w,tk.Label) for w in children):
                for w in children: w.pack_forget()
                for j,w in enumerate(children): w.grid(row=j//3,column=j%3,padx=3,pady=4,sticky="ew")
        book.pack(fill="x",side="top")
        book.select(book.pages[0])

class ThemedLauncher(CompactLauncher):
    def apply_appearance(self):
        super().apply_appearance()
        self.refresh_widget_theme()

    def refresh_widget_theme(self, root=None):
        if not hasattr(self, "_palette") or not self._palette: return
        p=self._palette
        bg, panel, field, top = (p.get(c,c) for c in (BG,PANEL,PANEL2,TOPBAR))
        fg, dim, accent = (p.get(c,c) for c in (TXT,DIM,ACCENT))
        style=ttk.Style(self)
        style.configure(".", background=panel, foreground=fg, bordercolor=panel,
                        lightcolor=panel, darkcolor=panel, troughcolor=field,
                        fieldbackground=field, arrowcolor=fg, focuscolor=panel)
        for name in ("TNotebook", "TNotebook.Tab", "TCombobox", "TButton", "TEntry", "TFrame", "TLabel", "TCheckbutton", "TRadiobutton", "Horizontal.TScale", "Vertical.TScale", "Horizontal.TScrollbar", "Vertical.TScrollbar", "Treeview", "Treeview.Heading"):
            style.configure(name, background=panel, foreground=fg, bordercolor=panel,
                            lightcolor=panel, darkcolor=panel, troughcolor=field,
                            fieldbackground=field, arrowcolor=fg, focuscolor=panel, borderwidth=0)
        for orient in ("Horizontal", "Vertical"):
            name=orient+".TScrollbar"
            style.layout(name, [(orient+".Scrollbar.trough", {"sticky":"nswe", "children":[(orient+".Scrollbar.thumb", {"expand":1,"sticky":"nswe"})]})])
            style.configure(name, background=panel, troughcolor=top, bordercolor=top, lightcolor=panel, darkcolor=panel, relief="flat", arrowsize=0, width=9)
            style.map(name, background=[("active",accent),("pressed",accent)])
        style.configure("TNotebook", tabmargins=0)
        style.configure("TNotebook.Tab", padding=(10,5), background=field)
        style.map("TNotebook.Tab", background=[("selected",panel),("active",top)], foreground=[("selected",fg),("active",accent)])
        style.map("TButton", background=[("pressed",top),("active",field)], foreground=[("disabled",dim),("active",fg)])
        style.map("TCombobox", fieldbackground=[("readonly",field),("disabled",field)], foreground=[("readonly",fg),("disabled",dim)], selectbackground=[("readonly",field)], selectforeground=[("readonly",fg)])
        def configure(w, **opts):
            available=w.keys()
            for k,v in opts.items():
                if k in available:
                    try: w.configure(**{k:v})
                    except tk.TclError: pass
        def visit(w):
            if isinstance(w,tk.Button):
                configure(w,bg=field,fg=fg,activebackground=panel,activeforeground=accent,disabledforeground=dim,relief="flat",overrelief="flat",borderwidth=0,highlightthickness=0)
            elif isinstance(w,(tk.Checkbutton,tk.Radiobutton)):
                configure(w,fg=fg,activeforeground=accent,activebackground=panel,selectcolor=field,highlightthickness=0,borderwidth=0)
            elif isinstance(w,tk.Scrollbar):
                configure(w,bg=panel,activebackground=field,troughcolor=top,highlightthickness=0,borderwidth=0,elementborderwidth=0,relief="flat")
            elif isinstance(w,tk.Scale):
                configure(w,fg=fg,activebackground=accent,troughcolor=field,highlightthickness=0,borderwidth=0,sliderrelief="flat")
            elif isinstance(w,(tk.Entry,tk.Spinbox,tk.Listbox,tk.Text)):
                configure(w,bg=field,fg=fg,insertbackground=fg,selectbackground=accent,selectforeground=top,highlightthickness=0,borderwidth=0,relief="flat")
            elif isinstance(w,(tk.Frame,tk.Canvas,tk.Label)):
                configure(w,highlightthickness=0,borderwidth=0)
                if isinstance(w,tk.Label):
                    old=w.cget("fg")
                    if old in (TXT,DIM,ACCENT): configure(w,fg=p.get(old,old))
            for child in w.winfo_children(): visit(child)
        visit(root or self)
        for opt,val in (("*Button.background",field),("*Button.foreground",fg),("*Button.activeBackground",panel),("*Button.activeForeground",accent),("*Button.relief","flat"),("*Button.borderWidth",0),("*Scrollbar.background",panel),("*Scrollbar.troughColor",top),("*Scrollbar.highlightThickness",0),("*Scrollbar.borderWidth",0)):
            self.option_add(opt,val)

    def show(self,name):
        super().show(name)
        if getattr(self,"_palette",None): self.refresh_widget_theme()

    def relayout(self):
        super().relayout()
        if getattr(self,"_palette",None): self.refresh_widget_theme()

class IntroLauncher(ThemedLauncher):
    def __init__(self):
        super().__init__()
        self.attributes('-fullscreen', True)
        self.chrome = tk.Frame(self, bd=0)
        self.chrome.pack(side='top', fill='x', before=self.pack_slaves()[0])
        self.chrome_title = tk.Label(self.chrome, text='  COUNTER-STRIKE  /  LAUNCHER 3.1', font=('Arial',10,'bold'))
        self.chrome_title.pack(side='left', pady=4)
        self.chrome_buttons = []
        for text, action in [('×', self.close), ('□', self.toggle_screen), ('—', self.minimize_window)]:
            b = tk.Button(self.chrome, text=text, command=action, bd=0, relief='flat', font=('Arial',13), width=4)
            b.pack(side='right'); self.chrome_buttons.append(b)
        self.chrome_line = tk.Frame(self.chrome, height=2)
        self.chrome_line.place(relx=0,rely=1,anchor='sw',relwidth=1)
        self.edge_frames=[]
        for side in ("left","right","bottom"):
            edge=tk.Frame(self,bd=0,highlightthickness=0)
            edge.pack(side=side,fill="x" if side=="bottom" else "y",before=self.pack_slaves()[-1])
            edge.configure(width=2,height=2); self.edge_frames.append(edge)
        self.chrome_title.bind("<ButtonPress-1>",self.chrome_drag_start)
        self.chrome_title.bind("<B1-Motion>",self.chrome_drag)
        self.bind('<F11>', lambda e: self.toggle_screen())
        self.bind('<Escape>', lambda e: self.windowed())
        self.paint_chrome()
        self.start_intro()

    def chrome_drag_start(self,e):
        self._drag_offset=(e.x_root-self.winfo_x(),e.y_root-self.winfo_y())

    def chrome_drag(self,e):
        if not self.attributes("-fullscreen") and hasattr(self,"_drag_offset"):
            x,y=self._drag_offset; self.geometry(f"+{e.x_root-x}+{e.y_root-y}")

    def windowed(self):
        self.attributes('-fullscreen', False)
        self.overrideredirect(True)
        self.geometry('%dx%d+40+40' % (max(320,self.winfo_screenwidth()-80),max(240,self.winfo_screenheight()-100)))

    def toggle_screen(self):
        if self.attributes('-fullscreen'): self.windowed()
        else:
            self.overrideredirect(False)
            self.attributes('-fullscreen', True)

    def minimize_window(self):
        self.attributes('-fullscreen', False)
        self.overrideredirect(False)
        self.iconify()
        self.bind('<Map>', self.restore_screen, add='+')

    def restore_screen(self, event):
        if event.widget is self:
            self.unbind('<Map>')
            self.after_idle(lambda: self.attributes('-fullscreen', True))

    def apply_appearance(self):
        super().apply_appearance()
        if hasattr(self,'chrome'): self.paint_chrome()

    def paint_chrome(self):
        p=self._palette; bg=p.get(TOPBAR,TOPBAR); fg=p.get(TXT,TXT); ac=p.get(ACCENT,ACCENT)
        self.chrome.configure(bg=bg)
        self.chrome_title.configure(bg=bg,fg=ac)
        self.chrome_line.configure(bg=ac)
        for edge in self.edge_frames: edge.configure(bg=ac)
        for b in self.chrome_buttons: b.configure(bg=bg,fg=fg,activebackground=p.get(PANEL,PANEL),activeforeground=ac,highlightthickness=0)

    def start_intro(self):
        import random
        p=self._palette; bg=p.get(TOPBAR,TOPBAR); accent=p.get(ACCENT,ACCENT); fg=p.get(TXT,TXT)
        self.update_idletasks()
        overlay=tk.Toplevel(self)
        overlay.overrideredirect(True)
        overlay.geometry(f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0")
        overlay.attributes("-topmost",True)
        canvas=tk.Canvas(overlay,bg=bg,highlightthickness=0,bd=0)
        canvas.pack(fill="both",expand=True)
        rng=random.Random(30)
        particles=[(rng.random(),rng.random(),rng.uniform(.025,.12),rng.uniform(1.5,4),rng.random()) for _ in range(110)]
        started=time.perf_counter(); job=None; ready=False; leaving=None
        animate=self.ap.get('animations',True)
        def blend(a,b,f):
            f=max(0,min(1,f)); return '#%02x%02x%02x'%tuple(round(int(a[i:i+2],16)*(1-f)+int(b[i:i+2],16)*f) for i in (1,3,5))
        def enter(event=None):
            nonlocal leaving
            if ready and leaving is None: leaving=time.perf_counter()
            return 'break'
        def frame():
            nonlocal job,ready
            if not canvas.winfo_exists(): return
            t=time.perf_counter()-started; ready=t>=2.4 or not animate
            fade=1 if leaving is None else max(0,1-(time.perf_counter()-leaving)/.55)
            if fade<=0:
                overlay.destroy(); self.focus_force(); return
            w,h=canvas.winfo_width(),canvas.winfo_height(); cx,cy=w/2,h/2
            canvas.delete('all')
            if leaving is not None:
                try: overlay.attributes("-alpha",fade)
                except tk.TclError: pass
            def color(c,f=1): return blend(bg,c,f)
            if animate:
                for x,y,speed,period,phase in particles:
                    life=(t/period+phase)%1; glow=math.sin(math.pi*life)**2
                    px=x*w; py=((y+t*speed)%1)*h
                    for j in range(6):
                        canvas.create_line(px,py-j*5,px,py-(j+1)*5,fill=color(accent,glow*(1-j/6)*.65),width=2)
            canvas.create_rectangle(12,12,w-12,h-12,outline=color(accent,.45),width=2)
            reveal=min(1,t/1.1) if animate else 1
            canvas.create_text(cx,cy-65,text='COUNTER-STRIKE',font=('Arial',max(20,min(64,int(w/20))),'bold'),fill=color(accent,reveal))
            canvas.create_text(cx,cy,text='1.6   /   LAUNCHER 3.1',font=('Arial',15,'bold'),fill=color(fg,reveal))
            half=min(w*.34,320); progress=1 if ready else t/2.4
            canvas.create_rectangle(cx-half,cy+48,cx+half,cy+52,fill=color(fg,.18),outline='')
            canvas.create_rectangle(cx-half,cy+48,cx-half+2*half*progress,cy+52,fill=color(accent),outline='')
            if ready:
                pulse=(.12+.88*(.5+.5*math.sin(t*2.7)))*min(1,max(0,t-2.4)/.6) if animate else 1
                canvas.create_text(cx,cy+100,text='PRESS ENTER TO START',font=('Arial',18,'bold'),fill=color(fg,pulse))
            else: canvas.create_text(cx,cy+100,text='INITIALIZING  %d%%'%int(progress*100),font=('Arial',12),fill=color(fg))
            canvas.create_text(cx,h-38,text='COUNTER-STRIKE  •  CUSTOM LAUNCHER',font=('Arial',10),fill=color(accent,.65))
            job=self.after(33,frame)
        canvas.bind('<Return>',enter); canvas.bind('<KP_Enter>',enter)
        canvas.bind('<Escape>',lambda e:'break'); canvas.bind('<F11>',lambda e:'break')
        canvas.focus_set(); self.after_idle(canvas.focus_force); frame()

if __name__ == '__main__':
    IntroLauncher().mainloop()
