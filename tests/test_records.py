"""Collections, decisions, the public version, GeoPackage and geotagged JPEG exports, the local
gazetteer, and scanned-print borders."""
import io
import json
import sqlite3
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import localnames as ln
import records as rc
import skyline as sk

CAND = dict(lat=64.7271, lon=-147.2163, heading=185.0, fov=48.0, pitch=-2.0, roll=0.5, rms_deg=0.21, score=0.2)


def _item(sensitive=False, name='p1.jpg', h='abc'):
    d = rc.decide('placed', 0, CAND, 400, 'medium', ['skyline match', 'caption or archive record'], 'Caption names the butte.',
                  sensitive, 1.7, 'tester')
    return rc.make_item(name, h, dict(start=dict(lat=64.72, lon=-147.17), radius_km=5, spacing_km=0.3, hfov=None,
                                      cam_h=1.7, max_km=60, kind='photo'),
                        [CAND], ('likely', 'Possible match', 1.2), 0.5,
                        dict(cone_km=12.0, ridge=[[64.62, -147.25], [64.61, -147.20]]), d)


def test_decision_needs_reason_and_confidence():
    with pytest.raises(ValueError):
        rc.decide('placed', 0, CAND, 100, 'medium', [], '')
    with pytest.raises(ValueError):
        rc.decide('placed', 0, CAND, 100, '', [], 'because')
    d = rc.decide('not placed', reasoning='Skyline hidden by trees.')
    assert d['status'] == 'not placed' and 'lat' not in d


def test_collection_round_trip_and_replace():
    c = rc.new_collection('USEO trial')
    assert c['sensitivity'] == 'restricted'
    rc.add_item(c, _item())
    rc.add_item(c, _item())                 # same photo again replaces the first
    c2 = rc.load_collection('USEO trial')
    assert len(c2['items']) == 1 and rc.list_collections() == ['USEO trial']
    rc.remove_item(c2, c2['items'][0]['id'])
    assert rc.load_collection('USEO trial')['items'] == []


def test_public_version_generalises_and_clears():
    c = rc.new_collection('t')
    rc.add_item(c, _item())
    pub = rc.public_items(c, 'generalise', 10.0)[0]
    d = pub['decision']
    assert abs(d['lat'] - CAND['lat']) < 0.1 and (d['lat'], d['lon']) != (CAND['lat'], CAND['lon'])
    assert d['heading'] is None and d['reasoning'] == '' and pub['view']['ridge'] == []
    assert pub['candidates'] == [] and 'start' not in pub['search']
    assert rc.public_items(c, 'remove') == []
    # a public collection keeps its places, except those marked sensitive
    c['sensitivity'] = 'public'
    rc.add_item(c, _item(True, 'p2.jpg', 'def'))
    out = rc.public_items(c, 'remove')
    assert [i['photo_name'] for i in out] == ['p1.jpg']
    assert out[0]['decision']['lat'] == CAND['lat']


def test_export_zip_contents_and_labels(tmp_path):
    c = rc.new_collection('Set 3')
    rc.add_item(c, _item())
    data, name = rc.export_zip(c)
    assert 'RESTRICTED' in name
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    assert any(n.endswith('places.csv') for n in names) and any(n.endswith('places.gpkg') for n in names)
    readme = z.read([n for n in names if n.endswith('README.txt')][0]).decode()
    assert 'RESTRICTED' in readme
    csv = pd.read_csv(io.BytesIO(z.read([n for n in names if n.endswith('.csv')][0])), encoding='utf-8-sig')
    assert list(csv.columns[:4]) == ['photo_name', 'status', 'lon', 'lat']
    assert csv['sensitivity'][0] == 'restricted'
    p = tmp_path / 'x.gpkg'
    p.write_bytes(z.read([n for n in names if n.endswith('.gpkg')][0]))
    con = sqlite3.connect(p)
    layers = {r[0] for r in con.execute("select table_name from gpkg_contents")}
    assert {'camera_places', 'view_cones', 'skyline_ridges'} <= layers
    assert con.execute('select srs_id from gpkg_geometry_columns limit 1').fetchone()[0] == 4326
    pub, pname = rc.export_zip(c, public=True)
    assert 'public' in pname


def test_gpkg_readable_by_gdal(tmp_path):
    pyogrio = pytest.importorskip('pyogrio')
    import pyogrio.raw  # noqa: F401
    c = rc.new_collection('g')
    rc.add_item(c, _item())
    p = tmp_path / 'a.gpkg'
    rc.to_gpkg(c, c['items'], str(p))
    shapely = pytest.importorskip('shapely')
    meta, _, geom, _ = pyogrio.raw.read(p, layer='camera_places')
    assert meta['crs'] == 'EPSG:4326'
    assert abs(shapely.from_wkb(geom[0]).y - CAND['lat']) < 1e-6
    _, _, geom, _ = pyogrio.raw.read(p, layer='view_cones')
    assert shapely.from_wkb(geom[0]).geom_type == 'Polygon'


def test_geotagged_jpeg_round_trip():
    im = Image.new('RGB', (64, 48), (90, 120, 160))
    d = _item()['decision']
    data = rc.geotagged_jpeg(im, d, caption='p1.jpg', artist='tester', comment='Ridgeline: Possible match')
    g = rc.read_geotag(data)
    assert abs(g['lat'] - CAND['lat']) < 1e-5 and abs(g['lon'] - CAND['lon']) < 1e-5
    assert abs(g['heading'] - 185.0) < 0.01 and g['heading_ref'] == 'T'
    assert abs(g['precision_m'] - 400) < 0.01
    assert g['comment'].startswith('Ridgeline') and g['artist'] == 'tester'


def test_local_gazetteer_import_alt_names_and_search():
    raw = ('feature_id|feature_name|feature_class|prim_lat_dec|prim_long_dec\n'
           '1406585|Moose Creek Bluff|Cliff|64.7189|-147.1736\n'
           '1|Fairbanks|Populated Place|64.8378|-147.7164\n'
           '2|Nowhere|Summit|0|0\n').encode()
    df, cols = ln.read_table(raw, 'AK_DomesticNames.txt')
    assert cols['name'] == 'feature_name' and cols['lat'] == 'prim_lat_dec'
    cols['id'], cols['kind'] = 'feature_id', 'feature_class'
    g, warns = ln.normalise(df, cols, 'GNIS', 'GNIS')
    assert len(g) == 2 and warns              # the 0,0 row is left out with a warning
    g = ln.merge(ln.load(), g)
    with pytest.raises(ValueError):
        ln.add_alt_name(g, 'GNIS-1406585', 'Moose Creek Butte', '')      # evidence required
    g, warn = ln.add_alt_name(g, 'GNIS-1406585', 'Moose Creek Butte', 'USEO 1945 album captions')
    ln.save(g)
    hit = ln.search(ln.load(), 'Moose Creek Butte')[0]
    assert hit['gid'] == 'GNIS-1406585' and hit['score'] >= 99 and hit['local']
    # re-importing the file keeps the recorded other name
    g2, _ = ln.normalise(df, cols, 'GNIS', 'GNIS')
    merged = ln.merge(ln.load(), g2)
    assert ln.search(merged, 'Moose Creek Butte')[0]['gid'] == 'GNIS-1406585'
    g3 = ln.remove_alt_name(merged, 'GNIS-1406585', 'Moose Creek Butte')
    assert not any(h['gid'] == 'GNIS-1406585' and h['score'] >= 99 for h in ln.search(g3, 'Moose Creek Butte'))


def test_print_border_is_found_and_cropped():
    im = Image.new('RGB', (400, 300), (240, 240, 238))
    photo = Image.fromarray((np.random.default_rng(1).random((240, 340, 3)) * 160).astype('uint8'))
    im.paste(photo, (30, 25))
    l, t, r, b = sk.auto_frame(im)
    assert l == 30 and r == 30 and b == 35
    assert t <= 12            # the top margin is capped: a pale sky looks like the border
    assert sk.crop_frame(im, (l, t, r, b)).size == (340, 300 - t - b)
    assert sk.auto_frame(photo) == (0, 0, 0, 0)
