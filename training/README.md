# Training the hazy-skyline model

**Imagery licence.** The first model, skynet-4, was trained on views draped with Esri World Imagery.
Esri's terms forbid using its services to train AI tools, so training now uses only Sentinel-2
cloudless **2016** by EOX (CC BY 4.0). Do not switch to a later EOX year (2018-2025 are
CC BY-NC-SA) or to any Esri layer; `openimagery.check_allowed` refuses Esri sources.
Required attribution for a model trained this way: "Sentinel-2 cloudless - https://s2maps.eu by
EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016 & 2017), CC BY 4.0".

**To retrain:** double-click `Retrain sky model (open imagery).bat` (Windows) or run
`python retrain_open.py --fresh`. It empties `training/data`, rebuilds every view, trains, and
scores old vs new on the held-out areas. Add `--install` to copy the result over
`assets/sky_model.npz` (then rebuild `MANIFEST.sha256` before releasing).

These scripts made `assets/sky_model.npz`. They are not needed to run the app.

1. `views.py` / `synth.py` render eye-level views from AWS Terrain Tiles and open satellite imagery
   (Sentinel-2 cloudless 2016 by EOX, CC BY 4.0; `openimagery.py`) (true skyline, distance per pixel) and dresses them in weather: haze `I = J t + A (1 - t)`, overcast, white
   sky, sunset, dusk, clouds, sun glow, black-and-white, blur, noise, JPEG.
2. `clouds.py` adds shaded cumulus / stratus / storm cloud to the sky of existing views.
3. `valleyhaze.py` adds altitude-dependent haze (valleys hazier than ridge tops), integrated along
   each line of sight with Earth curvature.
4. `summits.py` adds views from summits and overlooks over layered lower ridges.
5. `train.py` samples pixels (half within 30 px of the visible skyline, half at random, smeared
   ground within 150 m and land hidden by haze left out), computes the 27 measures of
   `skymodel.pixel_features`, trains a 27-48-24-1 network (scikit-learn) and saves the weights.
6. `evalsky.py` scores skyline tracing on held-out areas; `realtest.py` checks real photos with GPS.

Held-out areas (never trained on): Great Smoky Mountains, Tatra, Caucasus, central Taiwan.
Generated images are not included (about 1,300 images); re-run the scripts to rebuild them.
