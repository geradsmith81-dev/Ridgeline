# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""Ridgeline - a small GeoPackage writer (OGC GeoPackage 1.3) using only the Python standard
library, so no GIS packages need to be installed. WGS84 (EPSG:4326) points, line strings and
polygons with text, integer and real attributes. The files open in ArcGIS Pro and QGIS.
"""
import os
import sqlite3
import struct

WGS84_WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
             'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
             'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
             'AUTHORITY["EPSG","4326"]]')
_GEOM_TYPE = {'POINT': 1, 'LINESTRING': 2, 'POLYGON': 3}


def _wkb(kind, coords):
    """coords: (x, y) for POINT; [(x, y), ...] for LINESTRING; [[(x, y), ...], ...] rings for POLYGON."""
    out = struct.pack('<BI', 1, _GEOM_TYPE[kind])
    if kind == 'POINT':
        return out + struct.pack('<dd', *coords)
    if kind == 'LINESTRING':
        return out + struct.pack('<I', len(coords)) + b''.join(struct.pack('<dd', *c) for c in coords)
    body = struct.pack('<I', len(coords))
    for ring in coords:
        ring = list(ring)
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        body += struct.pack('<I', len(ring)) + b''.join(struct.pack('<dd', *c) for c in ring)
    return out + body


def _points(kind, coords):
    if kind == 'POINT':
        return [coords]
    if kind == 'LINESTRING':
        return list(coords)
    return [c for ring in coords for c in ring]


def geometry_blob(kind, coords, srs_id=4326):
    """GeoPackage binary: header with an xy envelope, then little-endian WKB."""
    pts = _points(kind, coords)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    flags = 0b00000011   # envelope type 1 (minx, maxx, miny, maxy), little-endian
    head = b'GP' + struct.pack('<BBi', 0, flags, srs_id) + struct.pack('<dddd', min(xs), max(xs), min(ys), max(ys))
    return head + _wkb(kind, coords)


def _sqltype(v):
    if isinstance(v, bool):
        return 'INTEGER'
    if isinstance(v, int):
        return 'INTEGER'
    if isinstance(v, float):
        return 'REAL'
    return 'TEXT'


def write(path, layers):
    """layers: list of dict(name, kind ('POINT'|'LINESTRING'|'POLYGON'), features=[(coords, {attrs})],
    description). Overwrites the file. Layers without features are left out."""
    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    try:
        c = con.cursor()
        c.execute('PRAGMA application_id = 1196444487')     # 'GPKG'
        c.execute('PRAGMA user_version = 10300')
        c.execute('CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY, '
                  'organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, '
                  'definition TEXT NOT NULL, description TEXT)')
        c.executemany('INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)', [
            ('Undefined cartesian SRS', -1, 'NONE', -1, 'undefined', 'undefined cartesian coordinate reference system'),
            ('Undefined geographic SRS', 0, 'NONE', 0, 'undefined', 'undefined geographic coordinate reference system'),
            ('WGS 84 geodetic', 4326, 'EPSG', 4326, WGS84_WKT, 'longitude/latitude coordinates in decimal degrees')])
        c.execute('CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, '
                  'identifier TEXT UNIQUE, description TEXT DEFAULT \'\', '
                  "last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
                  'min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER, '
                  'CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id))')
        c.execute('CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, '
                  'geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, '
                  'm TINYINT NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name), '
                  'CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name), '
                  'CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id))')
        for layer in layers:
            feats = layer['features']
            if not feats:
                continue
            name, kind = layer['name'], layer['kind']
            fields = []
            for _, attrs in feats:
                for k, v in attrs.items():
                    if k not in [f[0] for f in fields]:
                        fields.append((k, _sqltype(v)))
            cols = ', '.join(f'"{k}" {t}' for k, t in fields)
            c.execute(f'CREATE TABLE "{name}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom {kind}'
                      + (f', {cols}' if cols else '') + ')')
            allpts = []
            for coords, attrs in feats:
                allpts += _points(kind, coords)
                names = ['geom'] + [k for k, _ in fields]
                vals = [geometry_blob(kind, coords)] + [attrs.get(k) for k, _ in fields]
                c.execute(f'INSERT INTO "{name}" ({", ".join(chr(34) + n + chr(34) for n in names)}) '
                          f'VALUES ({", ".join("?" * len(names))})', vals)
            xs, ys = [p[0] for p in allpts], [p[1] for p in allpts]
            c.execute('INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, min_y, '
                      'max_x, max_y, srs_id) VALUES (?,?,?,?,?,?,?,?,?)',
                      (name, 'features', name, layer.get('description', ''), min(xs), min(ys), max(xs), max(ys),
                       4326))
            c.execute('INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,?,?)', (name, 'geom', kind, 4326, 0, 0))
        con.commit()
    finally:
        con.close()
    return path
