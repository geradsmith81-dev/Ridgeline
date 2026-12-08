# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""
Ridgeline - reading the skyline (sky / land boundary) from a colour or black-and-white photograph.

Method
------
1. The photo is turned upright (EXIF orientation) and scaled to a working width of about 900 px.
2. Each pixel gets a "looks like sky" probability from a small two-class Gaussian classifier.  It is
   first trained on the top rows (assumed sky) and the bottom rows (assumed land), then retrained on
   the two sides of the first skyline found, so it adapts to each picture: blue or grey sky, snow,
   sunset glow, or a black-and-white print (brightness and texture only).
3. For every column the cost of putting the boundary at row y is
       (land-looking pixels above y) + (sky-looking pixels below y) - w * (edge strength at y),
   and one connected line across the picture is found by dynamic programming with a penalty
   proportional to each vertical step (an exact L1 distance transform, so cliffs are allowed).
4. Columns where the line touches the top or bottom of the frame, or where the boundary is weak,
   are flagged as uncertain; the user can redraw or switch off columns in the app.

Angles
------
With the horizontal field of view F, the focal length in pixels is f = (W/2) / tan(F/2).  A skyline
pixel (x, y) is at horizontal angle  atan((x - cx) / f)  from the image centre and at elevation
atan((cy - y) / sqrt(f^2 + (x - cx)^2))  above the camera's optical-axis level.  The unknown camera
tilt (pitch) and a small roll are solved for during matching.
"""
import io
import re
import math

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

try:                                   # iPhone HEIC/HEIF pictures
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

WORK_WIDTH = 900
PANO_WORK_WIDTH = 2400
# Size limits. Pictures above MAX_PIXELS are refused (a 200-megapixel picture needs about 600 MB just
# to hold in memory). Larger accepted pictures are reduced to MAX_SIDE pixels on the long side as they
# are read: the skyline finder works at 900-2400 px, stitched panoramas are often 60-100 megapixels,
# and 6000 px keeps the 3000 px width that marks a 360-degree photo.
MAX_PIXELS = 200_000_000
MAX_SIDE = 6000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
DIAG_35MM = math.hypot(36.0, 24.0)       # 43.27 mm


# ------------------------------------------------------------------------------------------
# loading and EXIF
# ------------------------------------------------------------------------------------------
def _ratio(v):
    try:
        return float(v)
    except Exception:
        try:
            return float(v[0]) / float(v[1])
        except Exception:
            return None


def _dms(v, ref):
    try:
        d, m, s = (_ratio(x) for x in v)
        out = d + m / 60.0 + s / 3600.0
        if str(ref).upper().startswith(('S', 'W')):
            out = -out
        return out
    except Exception:
        return None


_GP_FIELDS = ('ProjectionType', 'FullPanoWidthPixels', 'FullPanoHeightPixels', 'CroppedAreaImageWidthPixels',
              'CroppedAreaImageHeightPixels', 'CroppedAreaLeftPixels', 'CroppedAreaTopPixels', 'PoseHeadingDegrees',
              'UsePanoramaViewer')


def read_gpano(raw):
    """Google Photo Sphere (GPano) XMP fields from the file bytes, or {}.  Written by Google Camera,
    360-degree cameras (Ricoh Theta, Insta360 ...) and many stitching programs."""
    if not raw:
        return {}
    head = bytes(raw[:2_000_000])
    if b'GPano' not in head:
        return {}
    txt = head.decode('latin-1', 'ignore')
    out = {}
    for f in _GP_FIELDS:
        m = re.search(r'GPano:%s\s*=\s*"([^"]*)"' % f, txt) or re.search(r'<GPano:%s>([^<]*)</GPano:%s>' % (f, f), txt)
        if m:
            v = m.group(1).strip()
            try:
                out[f] = float(v) if f not in ('ProjectionType', 'UsePanoramaViewer') else v
            except ValueError:
                pass
    return out


def read_drone(raw):
    """Camera pose a drone wrote into the file (DJI XMP): heading, tilt, roll, height above take-off.

    DJI stores the gimbal angles the camera was actually held at, so the search does not have to
    find the heading from scratch.  Returns None when the tags are absent (most cameras, and copies
    that have been re-saved by photo software)."""
    if not raw:
        return None
    i = raw.find(b'drone-dji')
    if i < 0:
        return None
    try:
        blob = raw[max(0, i - 200):i + 3000].decode('utf-8', 'replace')
    except Exception:
        return None
    d = dict(re.findall(r'drone-dji:([A-Za-z]+)\s*=\s*["\']?([^"\'<\s]+)', blob))
    if not d:
        return None

    def num(k):
        try:
            return float(d[k])
        except (KeyError, TypeError, ValueError):
            return None

    yaw = num('GimbalYawDegree')
    out = dict(heading=None if yaw is None else yaw % 360.0,
               pitch=num('GimbalPitchDegree'),              # negative = looking down
               roll=num('GimbalRollDegree'),
               rel_alt=num('RelativeAltitude'),             # metres above the take-off point
               abs_alt=num('AbsoluteAltitude'),
               flight_yaw=num('FlightYawDegree'),
               maker=(d.get('CameraSerialNumber') and 'DJI') or 'DJI')
    return out if any(out[k] is not None for k in ('heading', 'pitch', 'rel_alt')) else None


def pano_from_gpano(gp, w, h):
    """Angle of view (deg), projection and horizon row (in this image's pixels) from GPano, or None."""
    try:
        fw, cw = gp['FullPanoWidthPixels'], gp['CroppedAreaImageWidthPixels']
    except KeyError:
        return None
    if fw <= 0 or cw <= 0:
        return None
    hfov = 360.0 * cw / fw
    proj = 'equi' if str(gp.get('ProjectionType', 'equirectangular')).lower().startswith('equi') else 'cyl'
    y0 = None
    if 'FullPanoHeightPixels' in gp and 'CroppedAreaTopPixels' in gp:
        ch = gp.get('CroppedAreaImageHeightPixels') or h
        y0 = (gp['FullPanoHeightPixels'] / 2.0 - gp['CroppedAreaTopPixels']) * (h / ch)
    return dict(hfov=hfov, proj=proj, y0=y0, heading=gp.get('PoseHeadingDegrees'))


def guess_kind(info):
    """'360', 'pano' or 'photo' from GPano data and the picture's shape."""
    gp = info.get('pano')
    w, h = info['width'], info['height']
    if gp and gp['hfov'] >= 359.0:
        return '360'
    if gp and gp['hfov'] > 100.0:
        return 'pano'
    if abs(w / h - 2.0) < 0.02 and w >= 3000:
        return '360'
    if w / h >= 2.4:
        return 'pano'
    return 'photo'


def load_image(data):
    """bytes or file-like -> (upright RGB PIL image, info dict with EXIF facts)."""
    raw = bytes(data) if isinstance(data, (bytes, bytearray)) else None
    if raw is not None:
        data = io.BytesIO(raw)
    im = Image.open(data)
    w0, h0 = im.size
    if w0 * h0 > MAX_PIXELS:
        raise ValueError(f'the picture is {w0 * h0 / 1e6:,.0f} megapixels; Ridgeline accepts pictures of up to '
                         f'{MAX_PIXELS / 1e6:,.0f} megapixels')
    info = exif_info(im)
    info['gpano'] = read_gpano(raw)
    info['drone'] = read_drone(raw)
    info['orig_width'], info['orig_height'] = w0, h0
    if max(w0, h0) > MAX_SIDE:
        f = MAX_SIDE / float(max(w0, h0))
        try:
            im.draft('RGB', (int(w0 * f), int(h0 * f)))   # JPEG: decode straight at a reduced size
        except Exception:
            pass
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    info['is_color'] = is_color_image(im)
    im = im.convert('RGB')
    info['width'], info['height'] = im.size
    info['pano'] = pano_from_gpano(info['gpano'], *im.size) if info['gpano'] else None
    info['kind'] = guess_kind(info)
    return im, info


def exif_info(im):
    out = dict(focal_mm=None, focal35=None, make=None, model=None, lat=None, lon=None, alt=None,
               heading=None, heading_ref=None, taken=None)
    try:
        ex = im.getexif()
    except Exception:
        return out
    if not ex:
        return out
    out['make'] = (str(ex.get(0x010F) or '')).strip('\x00 ') or None
    out['model'] = (str(ex.get(0x0110) or '')).strip('\x00 ') or None
    try:
        sub = ex.get_ifd(0x8769)
    except Exception:
        sub = {}
    if sub.get(0x920A) is not None:
        out['focal_mm'] = _ratio(sub.get(0x920A))
    f35 = sub.get(0xA405)
    try:
        out['focal35'] = float(f35) if f35 not in (None, 0) else None
    except Exception:
        out['focal35'] = None
    out['taken'] = sub.get(0x9003) or ex.get(0x0132)
    try:
        g = ex.get_ifd(0x8825)
    except Exception:
        g = {}
    if g:
        if 2 in g and 4 in g:
            out['lat'] = _dms(g[2], g.get(1, 'N'))
            out['lon'] = _dms(g[4], g.get(3, 'E'))
        if 6 in g:
            a = _ratio(g[6])
            if a is not None:
                out['alt'] = -a if g.get(5) in (1, b'\x01') else a
        if 17 in g:
            out['heading'] = _ratio(g[17])
            out['heading_ref'] = str(g.get(16, 'T'))
    return out


def is_color_image(im):
    if im.mode in ('L', '1', 'LA', 'I', 'I;16', 'F'):
        return False
    a = np.asarray(im.convert('RGB').resize((96, 96)), dtype=np.float32)
    sat = a.max(axis=2) - a.min(axis=2)
    return bool(np.percentile(sat, 90) > 12.0)


def hfov_from_exif(info, w, h):
    """Horizontal field of view (deg) from the 35 mm-equivalent focal length (CIPA: by the diagonal)."""
    f35 = info.get('focal35')
    if not f35 or f35 <= 0:
        return None
    half_diag = math.atan(DIAG_35MM / 2.0 / f35)
    t = math.tan(half_diag) * w / math.hypot(w, h)
    return math.degrees(2.0 * math.atan(t))


def hfov_from_focal35(f35, w, h):
    return hfov_from_exif({'focal35': f35}, w, h)


# ------------------------------------------------------------------------------------------
# features and classifier
# ------------------------------------------------------------------------------------------
def _features(rgb, color):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    lum_s = ndi.gaussian_filter(lum, 1.0)
    gx = ndi.sobel(lum_s, axis=1)
    gy = ndi.sobel(lum_s, axis=0)
    gm = np.hypot(gx, gy)
    tex = ndi.gaussian_filter(gm, 3.0)
    feats = [lum_s, np.log1p(20 * tex)]
    if color:
        s = r + g + b + 1e-3
        feats += [ndi.gaussian_filter(b / s, 1.5), ndi.gaussian_filter((r - b) / s, 1.5),
                  ndi.gaussian_filter(rgb.max(2) - rgb.min(2), 1.5)]
    return np.stack(feats, axis=-1), gy, gm


class _Gauss2:
    """Two-class Gaussian (quadratic) classifier on a few features."""

    def fit(self, Xs, Xg):
        self.p = []
        for X in (Xs, Xg):
            mu = X.mean(0)
            C = np.cov(X.T) + np.eye(X.shape[1]) * 1e-3
            self.p.append((mu, np.linalg.inv(C), np.linalg.slogdet(C)[1]))
        return self

    def prob_sky(self, F):
        sh = F.shape[:-1]
        X = F.reshape(-1, F.shape[-1])
        ll = []
        for mu, Ci, ld in self.p:
            d = X - mu
            ll.append(-0.5 * (np.einsum('ij,jk,ik->i', d, Ci, d) + ld))
        z = np.clip(ll[0] - ll[1], -30, 30)
        return (1.0 / (1.0 + np.exp(-z))).reshape(sh)


# ------------------------------------------------------------------------------------------
# dynamic programming
# ------------------------------------------------------------------------------------------
def _l1_dt(prev, gamma):
    """out[y] = min_y' prev[y'] + gamma*|y - y'|, and the arg-min y'.  Exact, O(H)."""
    n = prev.size
    idx = np.arange(n)
    # from above (y' <= y)
    a = prev - gamma * idx
    am = np.minimum.accumulate(a)
    aa = np.maximum.accumulate(np.where(a <= am, idx, 0))
    f = am + gamma * idx
    # from below (y' >= y)
    c = (prev + gamma * idx)[::-1]
    cm = np.minimum.accumulate(c)
    ca = np.maximum.accumulate(np.where(c <= cm, idx, 0))
    b = cm[::-1] - gamma * idx
    barg = (n - 1 - ca)[::-1]
    use_f = f <= b
    return np.where(use_f, f, b), np.where(use_f, aa, barg)


def _dp(cost, gamma):
    H, W = cost.shape
    acc = cost[:, 0].copy()
    back = np.zeros((H, W), dtype=np.int32)
    for x in range(1, W):
        m, arg = _l1_dt(acc, gamma)
        back[:, x] = arg
        acc = m + cost[:, x]
    y = np.zeros(W, dtype=np.int32)
    y[-1] = int(np.argmin(acc))
    for x in range(W - 1, 0, -1):
        y[x - 1] = back[y[x], x]
    return y


def _boundary_cost(ps, edge, w_edge):
    H = ps.shape[0]
    land_above = np.vstack([np.zeros((1, ps.shape[1])), np.cumsum(1.0 - ps, axis=0)[:-1]])
    sky_below = np.cumsum(ps[::-1], axis=0)[::-1]
    return (land_above + sky_below) / H - w_edge * edge


# weight of the learned sky map (skymodel.py) in the final blend with the photo's own classifier
LEARN_MIX = 0.8
# share of the edge term taken from the learned map (where it drops from sky to land) instead of raw
# image contrast - raw contrast favours a crisp near ridge over a faint, hazy far one
LEARN_EDGE = 0.8
# smallest colour change (0-1 RGB distance) across a refined skyline column for it to be kept
MIN_STEP = 0.03
# ... but never more than this share of the photo's median colour change along the kept line
MIN_STEP_REL = 0.3


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _refine_edges(im, y, w, h):
    """Sub-pixel skyline position in ORIGINAL rows, near the working-resolution trace y.

    The working image is about 900 px wide, so on a 4000-6000 px photo one working row covers
    4-7 photo rows.  For each working column the photo is averaged across that column's width
    (keeping every photo row), the colours above and below the trace give the sky-to-land colour
    direction for that column (this follows hazy blue-on-blue edges, not only bright-on-dark
    ones), and the steepest drop along that direction within about two working rows is located
    to a fraction of a photo row by its centroid.

    Returns (edge, step): edge = row coordinate of the sky/land boundary (0 = top edge of the
    photo; the trace itself where no clear edge is found nearby), step = colour difference
    between just above and just below it."""
    W0, H0 = im.size
    sy = H0 / float(h)
    e0 = y.astype(np.float64) * sy                    # boundary = top edge of the first land row
    strip = np.asarray(im.convert('RGB').resize((w, H0), Image.BOX), dtype=np.float32) / 255.0
    search = int(math.ceil(2.0 * sy)) + 1             # how far the edge may move (photo rows)
    outer = search + int(math.ceil(3.0 * sy)) + 2     # extra rows for the above / below colours
    offs = np.arange(-outer, outer + 1)
    rows = np.clip(np.round(e0).astype(int)[:, None] + offs[None, :], 0, H0 - 1)
    cols = np.arange(w)[:, None]
    P = strip[rows, cols]                             # w x L x 3 profiles, top to bottom
    c0 = outer                                        # index of the row starting at the trace
    a = P[:, c0 - outer:c0 - search].mean(1)          # sky side colour
    b = P[:, c0 + search:c0 + outer].mean(1)          # land side colour
    dc = a - b
    step = np.sqrt((dc ** 2).sum(1))
    u = dc / (step[:, None] + 1e-6)
    q = (P * u[:, None, :]).sum(2)                    # high on the sky side
    q = ndi.gaussian_filter1d(q, 1.0, axis=1)
    d = q[:, :-1] - q[:, 1:]                          # drop between row j and row j+1 -> boundary j+1
    lo, hi = c0 - search - 1, c0 + search             # boundary indices allowed
    win = d[:, lo:hi]
    k = np.argmax(win, axis=1)
    peak = win[np.arange(w), k]
    # centroid of the drop around its peak (robust where a slope spreads the edge over rows)
    j = np.arange(win.shape[1])[None, :]
    near = np.abs(j - k[:, None]) <= max(2, int(round(0.75 * sy)))
    wt = np.where(near, np.clip(win - 0.4 * peak[:, None], 0, None), 0.0)
    cen = (wt * j).sum(1) / np.maximum(wt.sum(1), 1e-9)
    edge = rows[:, 0] + lo + cen + 1.0
    at_end = (k == 0) | (k == win.shape[1] - 1)       # strongest drop at the window's end: no edge here
    ok = (step > 0.015) & (peak > 0.25 * step / max(1.0, sy)) & ~at_end & (rows[:, 0] == np.round(e0) - outer)
    edge = np.where(ok, edge, e0)
    # one-column noise spikes in the correction (not in the skyline itself) are removed
    corr = ndi.median_filter(edge - e0, size=3, mode='nearest')
    return e0 + corr, step


def detect(im, color=None, smooth=1.0, edge_weight=1.0, iterations=3, work_width=WORK_WIDTH, learned=True,
           mix=None, ledge=None, refine=True, min_step=MIN_STEP):
    """Find the skyline.

    Returns dict with x, y in ORIGINAL image pixels (one value per working column), valid mask,
    conf (0-1), sky probability (working size), work_size and size."""
    W0, H0 = im.size
    scale = min(1.0, work_width / float(W0))
    w, h = max(32, int(round(W0 * scale))), max(32, int(round(H0 * scale)))
    rgb = np.asarray(im.convert('RGB').resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0
    if color is None:
        color = is_color_image(im)
    F, gy, gm = _features(rgb, color)
    nf = F.shape[-1]
    flat = F.reshape(-1, nf)
    F = (F - flat.mean(0)) / (flat.std(0) + 1e-6)
    # edge strength: favour "brighter above, darker below", but accept either sign
    up = np.clip(-gy, 0, None)              # sobel gy > 0 means brighter below
    edge = 0.7 * up + 0.3 * gm
    edge = np.clip(edge / (np.percentile(edge, 99.5) + 1e-6), 0, 1.5)

    # learned sky / land map (trained on synthetic hazy views) - optional
    pl = None
    net = None
    if learned:
        try:
            import skymodel
            net = skymodel.get_net()
        except Exception:
            net = None
    if net is not None:
        try:
            pl = ndi.gaussian_filter(net.prob(rgb), 1.0)
        except Exception:
            pl = None
        le = LEARN_EDGE if ledge is None else ledge
        if pl is not None and le > 0:
            k_ = 2
            drop = np.zeros_like(pl)
            drop[k_:-k_] = pl[:-2 * k_] - pl[2 * k_:]          # sky above, land below
            edge = (1 - le) * edge + le * 1.5 * np.clip(drop, 0, 1)
    a = LEARN_MIX if mix is None else mix

    top = max(2, int(0.08 * h))
    bot = max(2, int(0.12 * h))
    Xs = F[:top].reshape(-1, nf)
    Xg = F[-bot:].reshape(-1, nf)
    gamma = 0.004 * smooth
    rng = np.random.default_rng(0)
    rows = np.arange(h)[:, None]
    for it in range(max(1, iterations) + (1 if pl is not None else 0)):
        if pl is not None and it == 0:
            ps = pl                                   # first pass: learned map alone picks the seeds
        else:
            pa = ndi.gaussian_filter(_Gauss2().fit(Xs, Xg).prob_sky(F), 1.0)
            ps = pa if pl is None else 1.0 / (1.0 + np.exp(-(a * _logit(pl) + (1 - a) * _logit(pa))))
        y = _dp(_boundary_cost(ps, edge, 0.35 * edge_weight), gamma)
        m = max(3, int(0.03 * h))
        sky_m = rows < (y[None, :] - m)
        gnd_m = rows > (y[None, :] + m)
        if sky_m.sum() < 200 or gnd_m.sum() < 200:
            if pl is not None and it == 0:
                continue                              # fall back to top / bottom seeds
            break
        Xs, Xg = F[sky_m], F[gnd_m]
        if Xs.shape[0] > 60000:
            Xs = Xs[rng.choice(Xs.shape[0], 60000, replace=False)]
        if Xg.shape[0] > 60000:
            Xg = Xg[rng.choice(Xg.shape[0], 60000, replace=False)]

    cols = np.arange(w)
    e_at = edge[np.clip(y, 0, h - 1), cols]
    m = max(3, int(0.02 * h))
    cps = np.vstack([np.zeros((1, w)), np.cumsum(ps, axis=0)])        # column prefix sums

    def band(lo, hi):
        lo = np.clip(lo, 0, h); hi = np.clip(hi, 0, h)
        n = np.maximum(hi - lo, 1)
        return (cps[hi, cols] - cps[lo, cols]) / n, hi > lo

    above, ok_a = band(y - 3 * m, y - m)
    below, ok_b = band(y + m, y + 3 * m)
    above = np.where(ok_a, above, 0.0)
    below = np.where(ok_b, below, 1.0)
    contrast = np.clip(above - below, 0, 1)
    conf = np.clip(0.6 * contrast + 0.4 * np.clip(e_at, 0, 1), 0, 1)
    valid = (y > 2 * m + 1) & (y < h - 2) & (contrast > 0.15) & (conf > 0.3)
    sx = W0 / float(w)
    sy = H0 / float(h)
    if refine:
        try:
            y_out, step = _refine_edges(im, y, w, h)
        except Exception:
            y_out, step = y * sy, np.zeros(w)
    else:
        y_out, step = y * sy, np.zeros(w)
    if refine and min_step > 0 and valid.any():
        # Leave out columns with almost no colour change across the line (often a cloud base or the
        # wrong ridge).  The bar is relative to this photo's own typical change, so a uniformly
        # faint, hazy skyline is not thrown away wholesale.
        bar = min(min_step, MIN_STEP_REL * float(np.median(step[valid])))
        valid = valid & (step >= bar)
    # y is the sky/land boundary as a row coordinate of the photo (0 = top edge of the picture)
    return dict(x=(cols + 0.5) * sx, y=y_out, valid=valid, conf=conf, sky=ps, step=step, refined=bool(refine),
                work_size=(w, h), size=(W0, H0), color=bool(color), learned=pl is not None, contrast=contrast)


# ------------------------------------------------------------------------------------------
# angles
# ------------------------------------------------------------------------------------------
def to_angles(x, y, size, hfov_deg):
    """Pixel skyline -> (theta deg, right of centre positive; elev deg above optical-axis level)."""
    W, H = size
    f = (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    u = np.asarray(x, float) - W / 2.0
    v = H / 2.0 - np.asarray(y, float)
    th = np.degrees(np.arctan2(u, f))
    el = np.degrees(np.arctan2(v, np.hypot(f, u)))
    return th, el


def resample_profile(th, el, valid, step=0.1):
    """Even angular grid of the skyline; stretches of invalid columns stay NaN."""
    th = np.asarray(th, float)
    el = np.where(np.asarray(valid, bool), el, np.nan)
    g = np.arange(th.min(), th.max() + 1e-9, step)
    ok = np.isfinite(el)
    if ok.sum() < 2:
        return g, np.full(g.size, np.nan)
    out = np.interp(g, th[ok], el[ok])
    i1 = np.clip(np.searchsorted(th, g), 0, th.size - 1)
    i0 = np.clip(i1 - 1, 0, th.size - 1)
    out[(~ok[i1]) & (~ok[i0])] = np.nan
    return g, out


# ------------------------------------------------------------------------------------------
# scanned prints and negatives: the white (or black) border around the picture
# ------------------------------------------------------------------------------------------
def auto_frame(im, flat=28.0, top_max=0.04, side_max=0.2, bottom_max=0.25):
    """Margins (left, top, right, bottom, pixels) of an even border around a scanned print or
    negative: rows and columns that are all very bright (a white print border) or all very dark
    (a negative's rebate), with little variation. The top margin is capped at 4 % of the height,
    because a pale sky looks like a white border; every margin can be changed by the user.
    Returns (0, 0, 0, 0) when there is no border."""
    g = np.asarray(im.convert('L').reduce(2) if min(im.size) > 800 else im.convert('L'), dtype=np.float32)
    k = im.size[0] / g.shape[1]
    H, W = g.shape

    def run(lines, limit):
        n = 0
        for line in lines:
            m, s = float(line.mean()), float(line.std())
            if n >= limit or s >= flat or not (m > 190.0 or m < 40.0):
                break
            n += 1
        return n
    m = (run(g.T, int(W * side_max)), run(g, int(H * top_max)),
         run(g.T[::-1], int(W * side_max)), run(g[::-1], int(H * bottom_max)))
    if W - m[0] - m[2] < W * 0.5 or H - m[1] - m[3] < H * 0.5:
        return (0, 0, 0, 0)
    return tuple(int(round(v * k)) for v in m)


def crop_frame(im, frame):
    """The picture inside the given margins (left, top, right, bottom)."""
    if not frame or not any(frame):
        return im
    l, t, r, b = (int(v) for v in frame)
    W, H = im.size
    if W - l - r < 32 or H - t - b < 32:
        raise ValueError('The border margins leave too little of the picture.')
    return im.crop((l, t, W - r, H - b))
