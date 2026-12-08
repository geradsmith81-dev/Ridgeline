"""Network etiquette: honest User-Agent, plain refusals, and the Offline switch."""
import pytest

import network as net


def test_user_agent_names_the_app():
    s = net.session()
    assert s.headers['User-Agent'].startswith('Ridgeline/')
    assert 'Mozilla' not in s.headers['User-Agent']


@pytest.mark.parametrize('mod', ['terrain', 'mapimage', 'places'])
def test_every_module_uses_the_honest_session(mod):
    m = __import__(mod)
    src = open(m.__file__, encoding='utf-8').read()
    assert 'Mozilla' not in src and 'Chrome/' not in src


def test_refusal_text_is_plain():
    t = net.refusal_text('OpenStreetMap', 429)
    assert 'HTTP 429' in t and 'disguised' in t


def test_offline_blocks_terrain_and_maps(tmp_path):
    import terrain, mapimage
    net.set_offline(True)
    assert terrain.fetch_tile(13, 1000, 2000) is None
    assert mapimage._tile('Topographic', 10, 100, 200) is None
    with pytest.raises(net.OfflineError):
        net.get(net.session(), 'https://example.org', 'Example')


def test_offline_place_search_points_to_local_gazetteer():
    import places
    net.set_offline(True)
    with pytest.raises(places.PlaceError) as e:
        places.search_places('Moose Creek')
    assert 'local' in str(e.value).lower()


@pytest.mark.parametrize('text,expect', [
    ('64.727, -147.216', (64.727, -147.216)),
    ('64.727 N 147.216 W', (64.727, -147.216)),
    ("64°43'37.2\"N 147°12'57.6\"W", (64.727, -147.216)),
    ('64.727 212.784', (64.727, -147.216)),
])
def test_parse_coords(text, expect):
    import places
    la, lo = places.parse_coords(text)
    assert abs(la - expect[0]) < 1e-4 and abs(lo - expect[1]) < 1e-4


@pytest.mark.parametrize('text', ['', 'Fairbanks', '95, 10'])
def test_parse_coords_rejects(text):
    import places
    assert places.parse_coords(text) is None


def test_sharing_password_and_local_client(monkeypatch):
    import desktop

    class Ctx:
        ip_address = '192.168.1.20'

    class St:
        context = Ctx()

    assert desktop.client_is_local(St)            # not shared: only this computer can connect
    monkeypatch.setenv('RIDGELINE_SHARE_PASSWORD', 'secret')
    assert not desktop.client_is_local(St)        # shared: a network address must give the password
    Ctx.ip_address = '127.0.0.1'
    assert desktop.client_is_local(St)
