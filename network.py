# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""Ridgeline - how the app uses the internet.

* Every request names the app honestly in its User-Agent.
* A refusal (401, 403, 406, 429, 451) is reported plainly, and never retried with a different
  or disguised client.
* "Offline" stops all fetching: only elevation and map tiles already stored on this computer are
  used, and place search uses the local gazetteer only.
"""
import os

import requests

USER_AGENT = ('Ridgeline/2026.12 (desktop photo locator)' if os.environ.get('RIDGELINE_DESKTOP') == '1'
              else 'Ridgeline/2026.12 (online photo locator)')
REFUSAL_CODES = {401, 403, 406, 429, 451}
_OFFLINE = os.environ.get('RIDGELINE_OFFLINE') == '1'


class OfflineError(RuntimeError):
    pass


def offline() -> bool:
    return _OFFLINE


def set_offline(flag: bool) -> None:
    global _OFFLINE
    _OFFLINE = bool(flag)


def session() -> requests.Session:
    s = requests.Session()
    s.headers['User-Agent'] = USER_AGENT
    return s


def refusal_text(service: str, status: int) -> str:
    return (f'{service} refused this request (HTTP {status}). Ridgeline does not retry with a disguised '
            'client. Try again later, or use the data that is already stored on this computer.')


def get(sess: requests.Session, url: str, service: str, **kw) -> requests.Response:
    """GET with the offline switch and plain refusal messages. Raises OfflineError when offline."""
    if _OFFLINE:
        raise OfflineError(f'Offline: {service} was not contacted.')
    return sess.get(url, **kw)
