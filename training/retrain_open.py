# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""
Retrain Ridgeline's sky / land model on open imagery only.

Run from anywhere, with the app's Python (the one in Ridgeline's own environment):

    python retrain_open.py --fresh

What it does
  1. Empties training/data (any old views there were draped with Esri imagery and must not be reused).
  2. Renders the 36 eye-level areas (views.py), then shaded clouds (clouds.py), valley haze
     (valleyhaze.py) and the 14 summit areas (summits.py) - same areas, seeds and rules as
     skynet-4, but the ground is Sentinel-2 cloudless 2016 by EOX (CC BY 4.0).
  3. Trains the 27-48-24-1 network (train.py) and writes training/sky_model_open.npz.
  4. Scores skyline tracing on the 4 held-out areas, old model vs new (evalsky.py), and writes
     training/open_retrain_scores.csv and training/open_retrain_summary.json.
  5. Copies the new model over assets/sky_model.npz only if --install is given.

Needs internet access to s3.amazonaws.com (AWS Terrain Tiles) and tiles.maps.eox.at (imagery),
plus scikit-learn (training only; the app itself does not need it).  Takes roughly 1-3 hours.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

TRAINING = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(TRAINING)
os.chdir(APP)                                    # scripts use paths like 'training/data'
sys.path[:0] = [TRAINING, APP]

import openimagery as oi                         # noqa: E402

DATA = 'training/data'
OUT_MODEL = 'training/sky_model_open.npz'


def clear_data(fresh):
    files = glob.glob(os.path.join(DATA, '*'))
    if files and not fresh:
        sys.exit(f'{DATA} already holds {len(files)} files. Old views may contain Esri imagery; '
                 're-run with --fresh to delete them first.')
    for f in files:
        if os.path.isdir(f):
            shutil.rmtree(f)
        else:
            os.remove(f)
    os.makedirs(DATA, exist_ok=True)


def preflight():
    """One elevation tile and one imagery tile, so a blocked network fails in seconds, not hours."""
    import mapimage as mi
    import numpy as np
    import oblique as ob
    import search as se
    A = se.AreaTerrain(46.62, 8.04, 0.1, 2.0, se.BANDS_FINE)
    h = float(A.ground(np.array([46.62]), np.array([8.04]))[0])
    if not (500 < h < 5000):
        sys.exit(f'Elevation tiles did not load (height {h:.0f} m at Grindelwald). Check access to s3.amazonaws.com.')
    im = ob.Imagery(oi.OPEN_BASE, 12, 46.60, 46.64, 8.00, 8.08, max_tiles=4)
    if im.missing:
        sys.exit(f'Open imagery did not load ({im.missing} of {im.n} tiles). Check access to '
                 f'{mi.TILES[oi.OPEN_BASE].split("/")[2]}.')
    print(f'preflight ok: ground {h:.0f} m, {im.n} imagery tiles', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fresh', action='store_true', help='delete existing training/data first')
    ap.add_argument('--install', action='store_true', help='copy the new model over assets/sky_model.npz')
    ap.add_argument('--skip-eval', action='store_true')
    a = ap.parse_args()

    t0 = time.time()
    preflight()
    clear_data(a.fresh)
    import views
    import clouds
    import valleyhaze
    import summits
    n, errs = views.make(DATA)
    print('eye-level images', n, 'render errors', len(errs), flush=True)
    print('cloud images', clouds.augment_all(), flush=True)
    print('valley-haze images', valleyhaze.augment_all(), flush=True)
    print('summit images', summits.make(out=DATA), flush=True)

    import train
    info = train.train(out_path=OUT_MODEL, version='skynet-5-open', imagery=oi.ATTRIBUTION,
                       info_path='training/train_info_open.json')
    print('trained', info, flush=True)

    summary = dict(model=OUT_MODEL, train=info, imagery=oi.ATTRIBUTION, imagery_url=oi.URL,
                   elevation='AWS Terrain Tiles (Mapzen terrarium)', minutes=round((time.time() - t0) / 60, 1))
    if not a.skip_eval:
        import pandas as pd
        import evalsky
        rows = evalsky.evaluate('val', {'skynet-4 (Esri)': dict(learned=True, model='assets/sky_model.npz'),
                                        'skynet-5 (open)': dict(learned=True, model=OUT_MODEL),
                                        'classic only': dict(learned=False)})
        df = pd.DataFrame(rows)
        df.to_csv('training/open_retrain_scores.csv', index=False)
        num = [c for c in df.select_dtypes('number').columns if c != 'vis']
        summary['held_out_mean_by_model'] = json.loads(df.groupby('variant')[list(num)].mean().round(4).to_json(orient='index'))
        summary['held_out_images'] = int(df['view'].astype(str).str.cat(df['w'].astype(str)).nunique())
    json.dump(summary, open('training/open_retrain_summary.json', 'w'), indent=1)

    if a.install:
        shutil.copyfile(OUT_MODEL, 'assets/sky_model.npz')
        print('installed as assets/sky_model.npz - rebuild MANIFEST.sha256 before releasing', flush=True)
    print(f'done in {summary["minutes"]} min', flush=True)


if __name__ == '__main__':
    main()
