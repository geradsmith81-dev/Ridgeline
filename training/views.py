# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""
Eye-level training and held-out views (the first stage of the training data).

The 32 training areas and 4 held-out areas, the seed and the view rules are the ones used for
skynet-4 (recorded in the project's "How this was made" record), so a retrained model can be
compared like for like.  Only the ground imagery differs: views are now draped with open imagery
(see openimagery.py).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth                    # noqa: E402

TRAIN = {'grindelwald': (46.624, 8.042), 'chamonix': (45.92, 6.87), 'cortina': (46.54, 12.14),
         'innsbruck': (47.26, 11.39), 'engadin': (46.50, 9.84), 'pyrenees': (42.70, 0.10),
         'geiranger': (62.10, 7.20), 'lofoten': (68.15, 13.60), 'glencoe': (56.67, -5.00),
         'skye': (57.23, -6.20), 'banff': (51.18, -115.57), 'tetons': (43.75, -110.80),
         'glacier': (48.70, -113.70), 'silverton': (37.81, -107.66), 'lonepine': (36.60, -118.10),
         'tahoe': (39.00, -120.05), 'rainier': (46.78, -121.75), 'denali': (63.73, -148.90),
         'chugach': (61.20, -149.30), 'fairbanks': (64.85, -147.70), 'shenandoah': (38.55, -78.40),
         'whitemtns': (44.27, -71.30), 'paine': (-50.95, -73.00), 'cusco': (-13.40, -72.00),
         'mtcook': (-43.73, 170.10), 'queenstown': (-45.03, 168.66), 'pokhara': (28.21, 83.98),
         'japanalps': (36.27, 137.65), 'iceland': (64.00, -19.00), 'cappadocia': (38.64, 34.83),
         'atlas': (31.06, -7.92), 'unalaska': (53.87, -166.54)}
VAL = {'smokies': (35.61, -83.42), 'tatra': (49.18, 20.08), 'caucasus': (43.30, 42.50), 'taiwan': (23.47, 120.95)}


def make(out='training/data', seed=7, per_area=3, max_tries=6):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    log, errors = [], []
    for split, sites in (('val', VAL), ('train', TRAIN)):
        for name, (la0, lo0) in sites.items():
            got = tries = 0
            while got < per_area and tries < max_tries:
                tries += 1
                la = la0 + rng.uniform(-0.03, 0.03)
                lo = lo0 + rng.uniform(-0.03, 0.03)
                hd = rng.uniform(0, 360)
                fov = float(np.exp(rng.uniform(np.log(28), np.log(80))))
                pit = rng.uniform(-2, 8)
                try:
                    v = synth.render_view(la, lo, hd, fov, pit)
                except Exception as e:
                    errors.append([name, repr(e)])
                    continue
                sk = v['skyline']
                skyfrac = (~v['ground']).mean()
                blocked = (sk <= 1).mean()
                if skyfrac < 0.06 or skyfrac > 0.85 or blocked > 0.6:
                    continue
                tag = f'{split}_{name}_{got}'
                np.savez_compressed(os.path.join(out, f'{tag}.npz'), ground=v['ground'],
                                    dist=np.minimum(v['dist'], 1e9).astype(np.float32) / 1000.0, skyline=sk,
                                    meta=json.dumps(dict(lat=la, lon=lo, heading=hd, fov=fov, pitch=pit)))
                for w in range(4):
                    im, meta = synth.weather(v, rng)
                    im.save(os.path.join(out, f'{tag}_w{w}.jpg'), quality=95)
                    log.append((tag, w, meta))
                got += 1
            print(split, name, 'views', got, 'tries', tries, flush=True)
    json.dump(log, open(os.path.join(out, 'log.json'), 'w'), default=str)
    if errors:
        json.dump(errors, open(os.path.join(out, 'errors_views.json'), 'w'))
    return len(log), errors
