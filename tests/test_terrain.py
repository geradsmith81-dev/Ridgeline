"""Terrain, skyline geometry and the verdict, with an analytic landscape instead of downloaded
elevation tiles: flat ground at 100 m with a cone 1,000 m high whose summit lies 10 km north
of the camera."""
import math

import numpy as np
import pytest

import terrain as tr
import records as rc

CAM = (64.70, -147.20)
PEAK = tuple(float(v) for v in tr.destination(CAM[0], CAM[1], 0.0, 10000.0))


def _landscape(lat, lon):
    dy = (lat - PEAK[0]) * 111320.0
    dx = (lon - PEAK[1]) * 111320.0 * math.cos(math.radians(PEAK[0]))
    return 100.0 + np.clip(1000.0 * (1 - np.hypot(dx, dy) / 3000.0), 0, None)


def _fake_tile(z, x, y):
    n = 2 ** z
    px = (np.arange(256) + 0.5)[None, :] + x * 256
    py = (np.arange(256) + 0.5)[:, None] + y * 256
    lon = px / (256 * n) * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * py / (256 * n)))))
    return _landscape(lat, lon).astype(np.float32)


@pytest.fixture
def fake_terrain(monkeypatch):
    monkeypatch.setattr(tr, 'fetch_tile', _fake_tile)
    return tr


def test_horizon_towards_the_peak(fake_terrain):
    h = tr.horizon(*CAM, max_km=30.0, az_step=1.0)
    assert abs(h['ground_dem'] - 100.0) < 1
    north = h['angle'][0]
    drop = 10000.0 ** 2 * (1 - tr.K_REFRACTION) / (2 * tr.R_EARTH)
    expect = math.degrees(math.atan((1100.0 - 101.7 - drop) / 10000.0))
    assert abs(north - expect) < 0.15, (north, expect)
    assert 9.5 < h['dist_km'][0] < 10.5
    assert h['angle'][180] < 0          # flat ground to the south lies below eye level


def test_sea_horizon_dip():
    assert abs(tr.sea_horizon_dip_deg(100.0) - 0.30) < 0.01


def test_verdict_labels():
    c = lambda la, s: {'lat': la, 'lon': -147.0, 'score': s, 'rms_deg': s}
    assert rc.verdict([c(64.70, 0.1), c(64.75, 0.2)])[0] == 'strong'
    assert rc.verdict([c(64.70, 0.1), c(64.75, 0.12)])[0] == 'likely'
    assert rc.verdict([c(64.70, 0.1), c(64.75, 0.105)])[0] == 'unsure'
    # a second place closer than 1 km does not count as a rival
    assert rc.verdict([c(64.700, 0.1), c(64.705, 0.101)])[0] == 'strong'
    assert rc.verdict([])[0] == 'none'


def test_default_precision():
    assert rc.default_precision_m(None, 0.3) == 300
    assert rc.default_precision_m(3.14159, 0.3) == 1000
