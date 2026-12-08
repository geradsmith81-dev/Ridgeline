# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""Ridgeline - a gazetteer kept on this computer, with alternative names.

Starting places can be found here first, without sending the typed name to an online service.
Import a list of named places (CSV or text: USGS GNIS DomesticNames, GeoNames, or your own),
and record other names for a place (a historical or local name, or a name in an Indigenous
language used with permission), each with its evidence. Adapted from Batch Photo Geolocator.

Kept in %LOCALAPPDATA%\\Ridgeline\\gazetteer.csv. Columns: gid, name, kind, lat, lon, source,
note, alt_names (JSON list of {name, source}), permission.
"""
import csv
import difflib
import io
import json
import os
import re

import pandas as pd

import desktop as dk

COLUMNS = ['gid', 'name', 'kind', 'lat', 'lon', 'source', 'note', 'alt_names', 'permission']
LAT_NAMES = ['lat', 'latitude', 'prim_lat_dec', 'y', 'lat_dd', 'lat_dec']
LON_NAMES = ['lon', 'long', 'longitude', 'lng', 'prim_long_dec', 'x', 'lon_dd', 'long_dec']
NAME_NAMES = ['name', 'feature_name', 'placename', 'place_name', 'toponym', 'label']
ID_NAMES = ['gid', 'id', 'feature_id', 'geonameid', 'fid', 'objectid']
KIND_NAMES = ['kind', 'feature_class', 'class', 'type', 'feature_code']
ALT_NAMES = ['alternatenames', 'alt_names', 'alternate_names', 'other_names', 'variant_names', 'variants']
GEONAMES_COLS = ['geonameid', 'name', 'asciiname', 'alternatenames', 'latitude', 'longitude', 'feature_class',
                 'feature_code', 'country_code', 'cc2', 'admin1', 'admin2', 'admin3', 'admin4', 'population',
                 'elevation', 'dem', 'timezone', 'modified']


def path() -> str:
    return os.path.join(dk.user_dir(), 'gazetteer.csv')


def load() -> pd.DataFrame:
    p = path()
    if not os.path.exists(p):
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = '[]' if c == 'alt_names' else ''
    df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    df['lon'] = pd.to_numeric(df['lon'], errors='coerce')
    return df[COLUMNS]


def save(df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(path()), exist_ok=True)
    tmp = path() + '.tmp'
    df[COLUMNS].to_csv(tmp, index=False)
    os.replace(tmp, path())


def _find(cols, names):
    low = {str(c).lower().strip(): c for c in cols}
    return next((low[n] for n in names if n in low), None)


def read_table(data: bytes, filename: str = '') -> tuple:
    """(DataFrame of strings, detected columns). Comma, tab, pipe or semicolon; GeoNames dumps
    (no header) are recognised."""
    text = data.decode('utf-8-sig', errors='replace')
    first = text.splitlines()[0] if text.strip() else ''
    try:
        delim = csv.Sniffer().sniff(first, delimiters=',|\t;').delimiter
    except csv.Error:
        delim = ','
    df = pd.read_csv(io.StringIO(text), sep=delim, dtype=str, keep_default_na=False, quoting=csv.QUOTE_MINIMAL)
    if delim == '\t' and len(df.columns) == 19 and re.fullmatch(r'\d+', str(df.columns[0]) or ''):
        df = pd.read_csv(io.StringIO(text), sep='\t', dtype=str, keep_default_na=False, header=None,
                         names=GEONAMES_COLS, quoting=csv.QUOTE_NONE)
    cols = dict(name=_find(df.columns, NAME_NAMES), lat=_find(df.columns, LAT_NAMES),
                lon=_find(df.columns, LON_NAMES), id=_find(df.columns, ID_NAMES),
                kind=_find(df.columns, KIND_NAMES), alt=_find(df.columns, ALT_NAMES))
    return df, cols


def normalise(df: pd.DataFrame, cols: dict, source: str, prefix: str, permission: str = '',
              bbox=None) -> tuple:
    """Rows in the local gazetteer's form, and warnings. bbox = (west, south, east, north) keeps
    only places inside it (useful for a large national file)."""
    if not cols.get('name') or not cols.get('lat') or not cols.get('lon'):
        raise ValueError('Name, latitude and longitude columns are needed.')
    lat = pd.to_numeric(df[cols['lat']], errors='coerce')
    lon = pd.to_numeric(df[cols['lon']], errors='coerce')
    ok = lat.notna() & lon.notna() & ~((lat == 0) & (lon == 0)) & lat.between(-90, 90) & lon.between(-180, 180)
    warns = []
    if (~ok).sum():
        warns.append(f'{int((~ok).sum())} rows had no usable coordinates and were left out.')
    if bbox:
        w, s, e, n = bbox
        ok &= lat.between(s, n) & lon.between(w, e)
    rows = []
    for i in df.index[ok]:
        r = df.loc[i]
        name = str(r[cols['name']]).strip()
        rid = str(r[cols['id']]).strip() if cols.get('id') and str(r[cols['id']]).strip() else str(i + 1)
        kind = str(r[cols['kind']]).strip() if cols.get('kind') else ''
        alts, seen = [], {name.lower()}
        if cols.get('alt') and str(r[cols['alt']]).strip():
            for a in re.split(r'[,;|]', str(r[cols['alt']])):
                a = a.strip()
                if a and a.lower() not in seen:
                    seen.add(a.lower())
                    alts.append({'name': a, 'source': f'{source} ({cols["alt"]})'})
        note = ('Stream points in GNIS are the mouth, not the whole stream.'
                if prefix == 'GNIS' and kind.lower() == 'stream' else '')
        rows.append({'gid': f'{prefix}-{rid}', 'name': name, 'kind': kind, 'lat': float(lat[i]),
                     'lon': float(lon[i]), 'source': source, 'note': note,
                     'alt_names': json.dumps(alts, ensure_ascii=False), 'permission': permission})
    out = pd.DataFrame(rows, columns=COLUMNS)
    if bbox is None and len(out) > 200000:
        warns.append(f'{len(out):,} places: consider limiting the import to an area.')
    return out, warns


def merge(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """New rows replace rows with the same gid; alternative names already recorded are kept."""
    if existing is None or not len(existing):
        return new.reset_index(drop=True)
    old_alts = dict(zip(existing['gid'], existing['alt_names']))
    new = new.copy()
    merged = []
    for g, a in zip(new['gid'], new['alt_names']):
        seen, out = set(), []
        for x in alt_names_of(old_alts.get(g, '[]')) + alt_names_of(a):
            k = x.get('name', '').lower()
            if k and k not in seen:
                seen.add(k)
                out.append(x)
        merged.append(json.dumps(out, ensure_ascii=False))
    new['alt_names'] = merged
    keep = existing[~existing['gid'].isin(new['gid'])]
    return pd.concat([keep, new], ignore_index=True)


def alt_names_of(value) -> list:
    if isinstance(value, list):
        return value
    try:
        v = json.loads(value) if value else []
        return v if isinstance(v, list) else []
    except (TypeError, ValueError):
        return []


def add_alt_name(df: pd.DataFrame, gid: str, name: str, source: str) -> tuple:
    """(new table, warning). The evidence (source) is required."""
    name, source = (name or '').strip(), (source or '').strip()
    if not name:
        raise ValueError('Give the other name.')
    if not source:
        raise ValueError('Say where this name comes from.')
    idx = df.index[df['gid'] == gid]
    if not len(idx):
        raise KeyError(f'{gid} is not in the local gazetteer.')
    i = idx[0]
    if name.lower() == str(df.at[i, 'name']).lower():
        raise ValueError(f'"{name}" is already the main name of {gid}.')
    alts = alt_names_of(df.at[i, 'alt_names'])
    if any(a['name'].lower() == name.lower() for a in alts):
        raise ValueError(f'"{name}" is already recorded for {gid}.')
    others = [g for g, n, a in zip(df['gid'], df['name'], df['alt_names']) if g != gid and
              (str(n).lower() == name.lower() or any(x['name'].lower() == name.lower() for x in alt_names_of(a)))]
    df = df.copy()
    df.at[i, 'alt_names'] = json.dumps(alts + [{'name': name, 'source': source}], ensure_ascii=False)
    warn = f'"{name}" is also a name of {", ".join(others)}.' if others else ''
    return df, warn


def remove_alt_name(df: pd.DataFrame, gid: str, name: str) -> pd.DataFrame:
    df = df.copy()
    i = df.index[df['gid'] == gid][0]
    df.at[i, 'alt_names'] = json.dumps([a for a in alt_names_of(df.at[i, 'alt_names'])
                                        if a['name'].lower() != name.strip().lower()], ensure_ascii=False)
    return df


def _score(q: str, name: str) -> float:
    q, n = q.lower().strip(), name.lower().strip()
    if q == n:
        return 100.0
    s = difflib.SequenceMatcher(None, q, n).ratio() * 100
    if n.startswith(q) or q in n.split():
        s = max(s, 90.0 - min(20.0, 2.0 * abs(len(n) - len(q))))
    elif q in n:
        s = max(s, 80.0)
    return s


def search(df: pd.DataFrame, q: str, limit: int = 8, cutoff: float = 72.0) -> list:
    """Places whose name or other name matches; each hit once, best first. Labels say which
    other name matched and its evidence."""
    if df is None or not len(df) or not (q or '').strip():
        return []
    best = {}
    for r in df.itertuples(index=False):
        cands = [(str(r.name), None)] + [(a['name'], a.get('source', '')) for a in alt_names_of(r.alt_names)]
        for nm, src in cands:
            s = _score(q, nm)
            if s >= cutoff and s > best.get(r.gid, (0,))[0]:
                label = f'{r.name}' + (f' ({r.kind})' if r.kind else '')
                if src is not None:
                    label = f'{nm} = {label} [other name; evidence: {src}]'
                best[r.gid] = (s, dict(label=label + ' - local gazetteer', lat=float(r.lat), lon=float(r.lon),
                                       gid=r.gid, score=round(s, 1), local=True))
    return [h for _, h in sorted(best.values(), key=lambda t: -t[0])][:limit]
