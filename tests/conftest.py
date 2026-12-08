"""Test setup: the suite runs fully offline and never touches the real data folder.

Proxy variables are cleared and any socket connection to a non-loopback address raises, so no
test can reach the internet by accident. %LOCALAPPDATA% and the tile cache point at a
temporary folder for every test.
"""
import ipaddress
import os
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for var in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy',
            'NO_PROXY', 'no_proxy', 'RIDGELINE_SHARE_PASSWORD', 'RIDGELINE_OFFLINE'):
    os.environ.pop(var, None)

_real_connect = socket.socket.connect


class NetworkBlocked(RuntimeError):
    pass


def _is_loopback(addr):
    host = addr[0] if isinstance(addr, tuple) else addr
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _guarded_connect(self, addr):
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(addr):
        raise NetworkBlocked(f'Tests may not open network connections (tried {addr}).')
    return _real_connect(self, addr)


socket.socket.connect = _guarded_connect


@pytest.fixture(autouse=True)
def private_folders(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'appdata'))
    import terrain
    import mapimage
    monkeypatch.setattr(terrain, 'CACHE_DIR', str(tmp_path / 'tiles'))
    monkeypatch.setattr(mapimage, 'CACHE', str(tmp_path / 'maptiles'))
    import network
    network.set_offline(False)
    yield tmp_path
    network.set_offline(False)
