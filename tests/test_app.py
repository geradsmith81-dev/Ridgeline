"""The app starts, offline, and shows the collection and privacy controls."""
import pytest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_app_starts_offline(monkeypatch):
    AppTest = pytest.importorskip('streamlit.testing.v1').AppTest
    monkeypatch.setenv('RIDGELINE_OFFLINE', '1')
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [e.label for e in at.expander]
    assert any('Collection, privacy' in l for l in labels)
    assert any('RESTRICTED' in m.value for m in at.markdown)
    assert any('<b>offline</b>' in m.value for m in at.markdown)     # started offline by the variable
    assert at.session_state['offline'] is True


def test_restricted_banner_on_map():
    import mapimage
    from PIL import Image
    page = Image.new('RGB', (800, 600), 'white')
    mapimage.restricted_banner(page, 800, mapimage._font)
    px = page.getpixel((770, 30))
    assert px[0] > 150 and px[1] < 100          # red band at the top right
