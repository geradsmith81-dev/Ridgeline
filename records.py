# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""Ridgeline - results that outlast the session: decisions, collections, site sensitivity and
GIS-ready exports. Adapted from Batch Photo Geolocator.

* A decision records which place the person accepted (or that the photo is not placed), with a
  confidence level, a precision radius, the evidence used and a short reason.
* A collection keeps the search settings, verdict, best places and decision for each photo in
  %LOCALAPPDATA%\\Ridgeline\\collections\\<name>\\collection.json. Photos themselves are never
  written to disk; only their names and a fingerprint.
* Collections are RESTRICTED by default: their outputs can locate culturally sensitive places.
  Outputs are labelled; a public version removes locations or generalises them to grid cells
  and never carries GPS tags, view cones, ridges or reasons for restricted places.
* Exports: CSV (columns lon and lat), GeoPackage (camera places, view cones, skyline ridges),
  a geotagged JPEG copy of the photo (EXIF GPS, direction, precision, caption, notes), README.
"""
import datetime as dt
import io
import json
import math
import os
import re
import zipfile

import numpy as np
from PIL import Image

import desktop as dk
import gpkg
import search as se

CONFIDENCE = ['high', 'medium', 'low']
BASIS = ['skyline match', 'map or imagery comparison', 'caption or archive record', 'local knowledge',
         'GPS stored in the photo', 'other photos in the set']
VERDICT_LABEL = {'strong': 'Strong', 'likely': 'Possible', 'unsure': 'Unsure', 'none': 'None'}
RESTRICTED_NOTE = ('RESTRICTED: these results can locate culturally sensitive places. Share them only as '
                   'agreed with the communities and authorities concerned.')


def now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


# ------------------------------------------------------------------------------------------
# verdict (moved here from app.py so it can be tested)
# ------------------------------------------------------------------------------------------
def verdict(cands):
    """Strong / Likely / Unsure from how much better the best place fits than the best place more
    than 1 km away (thresholds from the synthetic and Yosemite tests, see the validation report)."""
    if not cands:
        return 'none', 'No place matched.', '#f5847c', None
    b = cands[0]
    others = [c for c in cands[1:] if se.haversine_km(b['lat'], b['lon'], c['lat'], c['lon']) > 1.0]
    ratio = (others[0]['score'] / b['score']) if others and b['score'] > 0 else float('inf')
    if ratio >= 1.5:
        return 'strong', (f'Strong match: the photo skyline fits place #1 to within {b["rms_deg"]:.2f}° and every place '
                          f'more than 1 km away fits at least {ratio:.1f} times worse.'), '#2fc46f', ratio
    if ratio >= 1.15:
        return 'likely', (f'Possible match: place #1 fits best (to within {b["rms_deg"]:.2f}°), but the next-best place more '
                          f'than 1 km away fits only {ratio:.2f} times worse. In tests about half of such results were '
                          'right: check that the blue model line follows the skyline on the photo below, and compare '
                          'the other numbered places.'), '#ffd25e', ratio
    return 'unsure', ('Not decided: several places fit about equally well (best vs next-best '
                      f'{ratio:.2f}). Clean up the skyline (mark trees and clouds as "Not skyline"), give the lens '
                      'angle if you know it, or, if you have a good idea of the area, search a smaller radius with '
                      'a finer grid (150-200 m).'), '#f0913a', ratio


def default_precision_m(region_km2, spacing_km):
    """Radius (m) of the area that fits almost as well, or half the grid spacing when that is larger."""
    base = spacing_km * 1000.0 / 2.0
    if region_km2:
        return round(max(base, math.sqrt(region_km2 / math.pi) * 1000.0), -1)
    return round(max(50.0, base * 2), -1)


# ------------------------------------------------------------------------------------------
# collections
# ------------------------------------------------------------------------------------------
def collections_dir():
    return os.path.join(dk.user_dir(), 'collections')


def slug(name):
    s = re.sub(r'[^A-Za-z0-9 _-]+', '', name).strip()
    return s or 'collection'


def list_collections():
    d = collections_dir()
    if not os.path.isdir(d):
        return []
    return sorted(n for n in os.listdir(d) if os.path.exists(os.path.join(d, n, 'collection.json')))


def new_collection(name, sensitivity='restricted'):
    c = dict(name=name.strip(), sensitivity=sensitivity, created=now(), items=[], schema=1)
    save_collection(c)
    return c


def collection_path(c):
    return os.path.join(collections_dir(), slug(c['name']), 'collection.json')


def load_collection(name):
    with open(os.path.join(collections_dir(), slug(name), 'collection.json'), encoding='utf-8') as f:
        c = json.load(f)
    c.setdefault('sensitivity', 'restricted')
    c.setdefault('items', [])
    return c


def save_collection(c):
    p = collection_path(c)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
    os.replace(tmp, p)


def make_item(photo_name, photo_hash, search, cands, verdict_, region_km2, view, decision):
    """search: dict(start, radius_km, spacing_km, hfov, cam_h, max_km, kind); cands: best places;
    verdict_: (label, text, ratio); view: dict(cone_km, ridge) of the accepted place; decision: see decide()."""
    keep = ('lat', 'lon', 'heading', 'fov', 'pitch', 'roll', 'rms_deg', 'score', 'ground')
    return dict(
        id=f'{photo_hash}-{dt.datetime.now():%Y%m%d%H%M%S}', photo_name=photo_name, photo_hash=photo_hash,
        saved_at=now(), search=search,
        verdict=dict(label=verdict_[0], text=verdict_[1],
                     ratio=None if verdict_[2] is None or not math.isfinite(verdict_[2]) else round(verdict_[2], 2)),
        region_km2=region_km2,
        candidates=[{k: (round(float(c[k]), 6) if k in c and c[k] is not None else None) for k in keep}
                    for c in cands[:5]],
        view=dict(cone_km=(view or {}).get('cone_km'), ridge=(view or {}).get('ridge') or []),
        decision=decision)


def decide(status, rank=None, cand=None, precision_m=None, confidence='', basis=(), reasoning='',
           sensitive=False, cam_h=1.7, who=''):
    """status: 'placed' or 'not placed'. A reason is always required."""
    if status not in ('placed', 'not placed'):
        raise ValueError('status must be "placed" or "not placed".')
    if not (reasoning or '').strip():
        raise ValueError('Give a short reason for the decision.')
    d = dict(status=status, reasoning=reasoning.strip(), sensitive=bool(sensitive), decided_by=who,
             decided_at=now(), basis=list(basis), confidence=confidence)
    if status == 'placed':
        if cand is None:
            raise ValueError('Choose the place to accept.')
        if confidence not in CONFIDENCE:
            raise ValueError('Choose a confidence level.')
        d.update(rank=int(rank), lat=float(cand['lat']), lon=float(cand['lon']),
                 heading=float(cand['heading']) % 360, fov=float(cand['fov']), pitch=float(cand.get('pitch', 0.0)),
                 roll=float(cand.get('roll', 0.0)), rms_deg=float(cand.get('rms_deg', 0.0)),
                 precision_m=float(precision_m or 0), cam_h=float(cam_h))
    return d


def add_item(c, item):
    """Adds or replaces (same photo fingerprint) an item."""
    c['items'] = [x for x in c['items'] if x['photo_hash'] != item['photo_hash']] + [item]
    save_collection(c)
    return c


def remove_item(c, item_id):
    c['items'] = [x for x in c['items'] if x['id'] != item_id]
    save_collection(c)
    return c


def is_restricted(c, item):
    return c.get('sensitivity', 'restricted') == 'restricted' or bool((item.get('decision') or {}).get('sensitive'))


# ------------------------------------------------------------------------------------------
# public version
# ------------------------------------------------------------------------------------------
def generalise(lat, lon, cell_km):
    """Centre of a grid cell about cell_km on a side."""
    dlat = cell_km / 111.32
    clat = (math.floor(lat / dlat) + 0.5) * dlat
    dlon = cell_km / (111.32 * max(0.05, math.cos(math.radians(clat))))
    return clat, (math.floor(lon / dlon) + 0.5) * dlon


def public_items(c, mode='generalise', cell_km=10.0):
    """Items for a public version: restricted places removed, or generalised with everything that
    could give the exact place back (direction, ridge, cone, reasons, start, candidates) cleared."""
    out = []
    for it in c['items']:
        it = json.loads(json.dumps(it))
        d = it.get('decision') or {}
        if is_restricted(c, it):
            if mode == 'remove':
                continue
            if d.get('status') == 'placed':
                d['lat'], d['lon'] = generalise(d['lat'], d['lon'], cell_km)
                d['precision_m'] = round(cell_km * 1000 / 2 * math.sqrt(2))
                for k in ('heading', 'fov', 'pitch', 'roll', 'rms_deg', 'rank', 'cam_h'):
                    d[k] = None
            d['reasoning'] = ''
            d['basis'] = [f'generalised to a {cell_km:g} km cell']
            it['decision'] = d
            it['view'] = dict(cone_km=None, ridge=[])
            it['candidates'] = []
            it['search'] = {k: v for k, v in (it.get('search') or {}).items() if k not in ('start',)}
            it['generalised'] = True
        out.append(it)
    return out


# ------------------------------------------------------------------------------------------
# exports
# ------------------------------------------------------------------------------------------
CSV_COLUMNS = ['photo_name', 'status', 'lon', 'lat', 'heading_deg', 'lens_deg', 'tilt_deg', 'roll_deg',
               'camera_height_m', 'precision_m', 'confidence', 'basis', 'reasoning', 'verdict', 'verdict_ratio',
               'skyline_fit_deg', 'region_km2', 'search_start_lat', 'search_start_lon', 'search_radius_km',
               'grid_spacing_m', 'sensitivity', 'decided_by', 'decided_at', 'photo_fingerprint']


def _row(c, it):
    d = it.get('decision') or {}
    s = it.get('search') or {}
    st = s.get('start') or {}
    v = it.get('verdict') or {}
    return dict(photo_name=it['photo_name'], status=d.get('status', ''), lon=d.get('lon'), lat=d.get('lat'),
                heading_deg=d.get('heading'), lens_deg=d.get('fov'), tilt_deg=d.get('pitch'), roll_deg=d.get('roll'),
                camera_height_m=d.get('cam_h'), precision_m=d.get('precision_m'), confidence=d.get('confidence', ''),
                basis='; '.join(d.get('basis') or []), reasoning=d.get('reasoning', ''),
                verdict=VERDICT_LABEL.get(v.get('label'), ''), verdict_ratio=v.get('ratio'),
                skyline_fit_deg=d.get('rms_deg'), region_km2=it.get('region_km2'),
                search_start_lat=st.get('lat'), search_start_lon=st.get('lon'),
                search_radius_km=s.get('radius_km'),
                grid_spacing_m=round(s['spacing_km'] * 1000) if s.get('spacing_km') else None,
                sensitivity=('generalised' if it.get('generalised') else
                             'restricted' if is_restricted(c, it) else 'public'),
                decided_by=d.get('decided_by', ''), decided_at=d.get('decided_at', ''),
                photo_fingerprint=it.get('photo_hash', ''))


def to_csv(c, items):
    import csv
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    w.writeheader()
    for it in items:
        w.writerow({k: ('' if v is None else v) for k, v in _row(c, it).items()})
    return buf.getvalue().encode('utf-8-sig')


def view_cone(lat, lon, heading, fov, dist_km, n=24):
    """Polygon (lon, lat) of the camera's view out to dist_km."""
    import terrain as tr
    half = min(179.0, fov / 2.0)
    az = np.linspace(heading - half, heading + half, n)
    la, lo = tr.destination(lat, lon, az, np.full(az.shape, dist_km * 1000.0))
    return [[(lon, lat)] + [(float(x), float(y)) for x, y in zip(lo, la)] + [(lon, lat)]]


def to_gpkg(c, items, path):
    pts, cones, ridges = [], [], []
    for it in items:
        d = it.get('decision') or {}
        if d.get('status') != 'placed' or d.get('lat') is None:
            continue
        row = {k: v for k, v in _row(c, it).items() if v is not None}
        pts.append(((d['lon'], d['lat']), row))
        if not it.get('generalised') and d.get('heading') is not None:
            cones.append((view_cone(d['lat'], d['lon'], d['heading'], d['fov'],
                                    float((it.get('view') or {}).get('cone_km') or 8.0)),
                          dict(photo_name=it['photo_name'], heading_deg=d['heading'], lens_deg=d['fov'])))
            ridge = (it.get('view') or {}).get('ridge') or []
            if len(ridge) >= 2:
                ridges.append(([(p[1], p[0]) for p in ridge], dict(photo_name=it['photo_name'])))
    gpkg.write(path, [
        dict(name='camera_places', kind='POINT', features=pts, description='Accepted camera positions'),
        dict(name='view_cones', kind='POLYGON', features=cones, description='Area each photo shows'),
        dict(name='skyline_ridges', kind='LINESTRING', features=ridges,
             description='Terrain that forms the skyline seen in each photo (elevation model)')])
    return path


def _rat(x, den=10000):
    from fractions import Fraction
    from PIL.TiffImagePlugin import IFDRational
    f = Fraction(float(x)).limit_denominator(den)
    return IFDRational(f.numerator, f.denominator)


def _dms(v):
    v = abs(float(v))
    d = int(v)
    m = int((v - d) * 60)
    s = (v - d - m / 60) * 3600
    return (_rat(d, 1), _rat(m, 1), _rat(s, 10000))


def geotagged_jpeg(im, decision, caption='', artist='', comment='', exif_in=None):
    """JPEG bytes of the (upright) picture with EXIF GPS position, direction (true north) and
    precision (GPSHPositioningError), plus ImageDescription, Artist and UserComment. Camera data
    from the original file is kept; any GPS it carried is replaced."""
    from PIL import ExifTags
    exif = Image.Exif()
    if exif_in:
        for k, v in exif_in.items():
            if k not in (0x8825, 0x0112):           # GPS IFD and orientation are written new
                exif[k] = v
    exif[0x0112] = 1                                  # the picture is already upright
    if caption:
        exif[0x010E] = caption
    if artist:
        exif[0x013B] = artist
    ex_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    if comment:
        ex_ifd[0x9286] = b'UNICODE\x00' + comment.encode('utf-16-be')
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    if decision and decision.get('lat') is not None:
        lat, lon = decision['lat'], decision['lon']
        gps[0] = b'\x02\x03\x00\x00'
        gps[1] = 'N' if lat >= 0 else 'S'
        gps[2] = _dms(lat)
        gps[3] = 'E' if lon >= 0 else 'W'
        gps[4] = _dms(lon)
        gps[18] = 'WGS-84'
        if decision.get('heading') is not None:
            gps[16] = 'T'
            gps[17] = _rat(decision['heading'] % 360, 100)
        if decision.get('precision_m'):
            gps[31] = _rat(decision['precision_m'], 100)
    buf = io.BytesIO()
    im.convert('RGB').save(buf, 'JPEG', quality=95, exif=exif.tobytes())
    return buf.getvalue()


def read_geotag(data):
    """For checking: the GPS position, direction, precision and texts written by geotagged_jpeg."""
    from PIL import ExifTags
    im = Image.open(io.BytesIO(data))
    ex = im.getexif()
    gps = ex.get_ifd(ExifTags.IFD.GPSInfo)
    out = dict(caption=ex.get(0x010E, ''), artist=ex.get(0x013B, ''))
    uc = ex.get_ifd(ExifTags.IFD.Exif).get(0x9286, b'')
    if isinstance(uc, bytes) and uc.startswith(b'UNICODE'):
        out['comment'] = uc[8:].decode('utf-16-be')
    if 2 in gps:
        f = lambda t: float(t[0]) + float(t[1]) / 60 + float(t[2]) / 3600
        out['lat'] = f(gps[2]) * (-1 if gps.get(1) == 'S' else 1)
        out['lon'] = f(gps[4]) * (-1 if gps.get(3) == 'W' else 1)
    if 17 in gps:
        out['heading'] = float(gps[17])
        out['heading_ref'] = gps.get(16)
    if 31 in gps:
        out['precision_m'] = float(gps[31])
    return out


def readme(c, items, public=False, mode='', cell_km=None):
    n_pl = sum(1 for it in items if (it.get('decision') or {}).get('status') == 'placed')
    lines = [f'{c["name"]} - Ridgeline results', '=' * 60, '',
             f'Exported {dt.date.today().isoformat()}. {len(items)} photographs, {n_pl} placed.', '']
    if public:
        lines += ['PUBLIC VERSION. Restricted places were '
                  + ('removed.' if mode == 'remove' else
                     f'generalised to {cell_km:g} km grid cells; their direction, view cone, skyline '
                     'ridge, search start and reasons were removed, and photo copies carry no GPS.'), '']
    elif c.get('sensitivity', 'restricted') == 'restricted' or any(is_restricted(c, it) for it in items):
        lines += [RESTRICTED_NOTE, 'Decide with the communities concerned what may be made public '
                  '(CARE principles: Authority to control).', '']
    lines += ['METHOD',
              'Ridgeline reads the skyline in each photo and compares it with skylines computed from open',
              'elevation data (AWS Terrain Tiles) around a starting place, allowing for the curvature of the Earth',
              'and the bending of light by the air. A person then accepted one place, or left the photo unplaced,',
              'and recorded a confidence level, a precision radius, the evidence used and a reason.',
              '"Strong" means the best place fits at least 1.5 times better than any place more than 1 km away.',
              '',
              'FILES',
              '  places.csv       one row per photo (columns lon and lat, WGS84)',
              '  places.gpkg      camera_places, view_cones and skyline_ridges layers (WGS84)', '']
    return '\n'.join(lines).encode('utf-8')


def export_zip(c, public=False, mode='generalise', cell_km=10.0):
    """A zip of CSV, GeoPackage and README for the whole collection (or its public version)."""
    import tempfile
    items = public_items(c, mode, cell_km) if public else c['items']
    stem = slug(c['name']).replace(' ', '_')
    tag = 'public' if public else ('RESTRICTED' if c.get('sensitivity', 'restricted') == 'restricted' else 'full')
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as td:
        gp = os.path.join(td, 'places.gpkg')
        to_gpkg(c, items, gp)
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr(f'{stem}_{tag}/places.csv', to_csv(c, items))
            z.write(gp, f'{stem}_{tag}/places.gpkg')
            z.writestr(f'{stem}_{tag}/README.txt', readme(c, items, public, mode, cell_km))
    return buf.getvalue(), f'ridgeline_{stem}_{tag}.zip'
