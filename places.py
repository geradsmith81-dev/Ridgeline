# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""Ridgeline (from Afterglow) - place search (Open-Meteo geocoding), coordinates, offline gazetteer."""
import re
import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _tf():  # timezonefinder >= 8 (older releases break with h3 v4)
    try:
        from timezonefinder import TimezoneFinder
        return TimezoneFinder()
    except Exception:
        return None


@lru_cache(maxsize=256)
def tz_at(lat, lon):
    tf = _tf()
    if tf is not None:
        try:
            z = tf.timezone_at(lat=lat, lng=lon) or tf.certain_timezone_at(lat=lat, lng=lon)
            if z:
                return z
        except Exception:
            pass
    # second source: Open-Meteo answers with the IANA time zone of any coordinate
    try:
        import network as net
        if net.offline():
            raise net.OfflineError('offline')
        r = net.session().get('https://api.open-meteo.com/v1/forecast',
                         params=dict(latitude=f'{lat:.4f}', longitude=f'{lon:.4f}', timezone='auto',
                                     current='temperature_2m'), timeout=15)
        z = r.json().get('timezone') if r.status_code == 200 else None
        if z and z not in ('GMT', 'UTC'):
            return z
    except Exception:
        pass
    # last resort: nautical time zone
    off = int(round(lon / 15.0))
    return 'UTC' if off == 0 else f'Etc/GMT{-off:+d}'


@lru_cache(maxsize=1)
def _cities():
    import geonamescache
    gc = geonamescache.GeonamesCache()
    rows = []
    for c in gc.get_cities().values():
        rows.append((c['name'], c.get('countrycode', ''), float(c['latitude']), float(c['longitude']),
                     int(c.get('population') or 0), c.get('timezone', '')))
    names = [r[0] for r in rows]
    cc = [r[1] for r in rows]
    lat = np.array([r[2] for r in rows])
    lon = np.array([r[3] for r in rows])
    pop = np.array([r[4] for r in rows])
    tzs = [r[5] for r in rows]
    return names, cc, lat, lon, pop, tzs


def nearest_town(lat, lon, max_km=60.0):
    try:
        names, cc, la, lo, pop, _ = _cities()
    except Exception:
        return None
    p1, p2 = np.radians(lat), np.radians(la)
    dl = np.radians(lo - lon)
    d = 6371.0 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))
    i = int(np.argmin(d))
    if d[i] > max_km:
        return None
    return dict(name=names[i], country=cc[i], km=float(d[i]))


def largest_in_tz(tz):
    """Most populous gazetteer city in a time zone, as a starting place."""
    if not tz:
        return None
    try:
        names, cc, la, lo, pop, tzs = _cities()
    except Exception:
        return None
    best = None
    for i, z in enumerate(tzs):
        if z == tz and (best is None or pop[i] > pop[best]):
            best = i
    if best is None:
        return None
    return dict(name=f'{names[best]}, {cc[best]}', lat=float(la[best]), lon=float(lo[best]))


def describe(lat, lon):
    t = nearest_town(lat, lon)
    if t is None:
        return f'{lat:.4f}, {lon:.4f}'
    if t['km'] < 2:
        return f"{t['name']}, {t['country']}"
    return f"{t['km']:.0f} km from {t['name']}, {t['country']}"


GEOCODE = 'https://geocoding-api.open-meteo.com/v1/search'


class PlaceError(RuntimeError):
    pass


def parse_coords(text):
    """'40.37, -105.52' / '40.37 N 105.52 W' / '40°22'38"N 105°31'18"W' -> (lat, lon) or None."""
    s = (text or '').strip()
    if not s:
        return None
    m = re.fullmatch(r'\s*([-+]?\d+(?:\.\d+)?)\s*[,;\s]\s*([-+]?\d+(?:\.\d+)?)\s*', s)
    if m:
        la, lo = float(m.group(1)), float(m.group(2))
        if -90 <= la <= 90 and -180 <= lo <= 360:
            return la, ((lo + 180) % 360) - 180
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*°?\s*(?:(\d+(?:\.\d+)?)\s*['′]\s*)?(?:(\d+(?:\.\d+)?)\s*[\"″]\s*)?\s*([NSEWnsew])", s)
    if len(parts) == 2:
        vals = []
        for d, mi, se, h in parts:
            v = float(d) + float(mi or 0) / 60 + float(se or 0) / 3600
            vals.append((-v if h.upper() in 'SW' else v, h.upper()))
        lat = [v for v, h in vals if h in 'NS']
        lon = [v for v, h in vals if h in 'EW']
        if len(lat) == 1 and len(lon) == 1 and abs(lat[0]) <= 90 and abs(lon[0]) <= 180:
            return lat[0], lon[0]
    return None


def search_places(name, count=8):
    import requests
    import network as net
    if not name or len(name.strip()) < 2:
        return []
    if net.offline():
        raise PlaceError('Offline: the online place search was not used. Type coordinates, or add a local '
                         'gazetteer under "Collection, privacy and place names".')
    try:
        r = net.session().get(GEOCODE, params=dict(name=name.strip(), count=count, language='en', format='json'),
                              timeout=20)
    except requests.RequestException as e:
        raise PlaceError(f'The place search could not be reached ({type(e).__name__}).')
    if r.status_code in net.REFUSAL_CODES:
        raise PlaceError(net.refusal_text('The place search (Open-Meteo)', r.status_code))
    if r.status_code != 200:
        raise PlaceError(f'The place search answered {r.status_code}.')
    out = []
    for x in r.json().get('results', []) or []:
        parts = [x.get('name'), x.get('admin1'), x.get('country')]
        out.append(dict(label=', '.join(q for q in parts if q), lat=x['latitude'], lon=x['longitude']))
    return out
