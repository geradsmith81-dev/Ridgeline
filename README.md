# Ridgeline

Find where a landscape photo was taken: Ridgeline reads the skyline in a colour or black-and-white
photo and compares it with the skylines computed from open elevation data around a place you
suggest. It shows the best-fitting places on a map with the camera direction, tilt and lens angle,
and draws the model skyline over your photo. Normal photos, stitched panoramas (cylindrical or
equirectangular, with Google GPano data read automatically) and 360° photos are supported. Results can be saved as a CSV list and as a map picture (PNG), and each best place can be shown as a downloadable 3-D oblique view
with the photo's view cone and the predicted skyline ridge.

Made in the style of [Afterglow](https://github.com/geradsmith81-dev/afterglow-planner).

## Run on your computer
    pip install --require-hashes --only-binary :all: -r requirements.txt
    streamlit run app.py --server.address 127.0.0.1

`requirements.txt` pins every component, including indirect ones, to an exact tested version
with its published SHA-256 checksums, so pip refuses anything that differs. The readable list of
direct requirements is `requirements.in`. To update, edit `requirements.in` and regenerate:

    uv pip compile requirements.in --universal --python-version 3.12 --generate-hashes --only-binary :all: -o requirements.txt

Tested with Python 3.15.2 on Windows. The Windows desktop package (a separate zip) adds a
windowless launcher, a Quit button, automatic shutdown when the window closes, a check of the
program files at every start, an optional password-protected "share on this network" mode, and a
"Clear stored map data" button. `desktop.py` holds that behaviour; it is inert here because only
the desktop launcher sets `RIDGELINE_DESKTOP=1`.

## Deploy on Streamlit Community Cloud
1. Upload all files to a new GitHub repository (e.g. `ridgeline`).
2. On github.com choose *Add file > Create new file*, type `.streamlit/config.toml` as the name and
   paste the **contents** of `config.toml for GitHub (paste).txt`.
3. On share.streamlit.io choose *Create app*, pick the repository, branch `main`, file `app.py`.

The online version is slower than a PC (Community Cloud gives one shared CPU), so use a smaller
search radius there; the 30-60 km searches the desktop app allows take several minutes even on a PC.

## Security and privacy notes
* Pictures over 200 megapixels are refused, and larger accepted pictures are reduced to 6,000
  pixels on the long side as they are read, so one very large upload cannot exhaust the server's
  memory.
* Text from users and from Google Drive is HTML-escaped wherever the page renders HTML. Google
  Drive links are reduced to a file ID and sent only to Google's own addresses; downloads are capped
  at 60 MB and uploads at 80 MB. Streamlit usage statistics are off.
* Elevation and map tile requests tell the tile servers which areas are being searched, and the
  server's tile cache records the same. On Community Cloud that cache lives on the app's server.

## Accuracy
In testing every "Strong" result lay within 0.33 km of the true camera position (7 of 8 within
15 m); a real iPhone photo from Yosemite's Tunnel View was located 46-49 m from its GPS position.
Photos whose skyline is close (valleys, gentle hills) are harder, and the app says "Unsure" when
several places fit about equally.


### Hazy and faint skylines (trained model)
The skyline finder includes a small neural network (`skymodel.py`, weights in
`assets/sky_model.npz`, plain numpy at run time) that tells sky from land pixel by pixel using
haze-tolerant measures (dark channel, contrast-normalised vertical edges at four scales, colour,
texture, and comparisons with the rest of each column). Its map is blended with the photo's own
sky/land classifier, and the line-finding step follows the place where the learned map drops
from sky to land rather than the strongest raw edge, so a faint far ridge is not passed over for
a crisp near one. Turn it off under "Skyline finder settings".

Training data were rendered from the same elevation tiles and openly licensed imagery only:
Sentinel-2 cloudless 2016 by EOX (s2maps.eu, CC BY 4.0, contains modified Copernicus Sentinel data
2016 & 2017). An earlier version of the model was trained on Esri World Imagery; it was retired and
retrained because Esri's terms forbid using its services to train AI tools. The views are eye-level
and summit views at 46 areas, each shown in clear air, haze (visibility 3-160 km), overcast, white
sky, sunset, dusk, black-and-white, shaded cumulus and stratus, and altitude-dependent valley haze
(1,232 images). On 96 images of 4 held-out areas (Great Smoky Mountains, Tatra, Caucasus, Taiwan)
71 % of skyline columns are traced within 3 px and kept (55 % without the model), the same as the
Esri-trained version. Scripts are in `training/`; `training/retrain_open.py` rebuilds everything.

### Sharper skyline line
The line is found on a copy of the photo about 900 px wide, so on a 4,000-6,000 px photo one
working row spans 4-7 photo rows. `skyline._refine_edges` then measures each column again on the
full-height photo: it takes the sky and land colours just above and below the line, follows the
change along that colour direction (so blue-on-blue hazy ridges count, not only bright-on-dark
edges) and places the boundary to a fraction of a photo row. Columns with almost no colour change
across the line are left out of the search (bar: 0.03, or 30 % of the photo's own median change if
that is lower, so a uniformly faint skyline is kept). On 54 full-size (3600 x 2400) test photos of
held-out areas the mean line error fell from 3.1 to 1.7 photo pixels (0.042 to 0.022 degrees),
the share within 2 pixels rose from 56 % to 87 %, and kept-but-wrong columns fell from 14 % to 12 %.


### Drone photographs
DJI originals carry the gimbal heading, the camera tilt and the height above take-off in XMP
(`skyline.read_drone`). The app shows them, fills in the camera height, and can hold the search
within 15 degrees of the recorded heading (`search.locate(heading_hint=..., heading_window=...)`).
Copies re-saved by photo software usually lose these tags.

### Forested skylines: a negative result
The matcher can add a uniform canopy height to the elevation model
(`search.locate(canopy_try=[0, 10, 20])`, off by default). Tested on 9 geotagged photographs from
Interior Alaska (the 13 pilot searches include duplicate copies of the same pictures) it made
matters worse: median error rose from 706 m to 2,130 m, 6 of the 9 got worse and 3 better, and
every search still graded "Unsure". The limitation in forest is not a constant offset — the skyline is formed by
nearby trees whose angular height depends on their distance, which a bare-earth model cannot
reproduce. The option is kept for experiment, not recommended.


### Reporting a region, and checking it
`search.good_region(coarse, tol)` returns the tested places whose score is within `tol` of the best,
merged into rectangles with their total area; the app draws them on the Leaflet map and in the
downloadable map image, and reports the area in square kilometres. `search.start_agreement(points)`
measures how far apart the best places from several starting points fall; the app can re-run the
search from two further starting points and warns when they disagree by more than a kilometre.
Together these answer a weakness found in testing: in gentle terrain a score ratio can look
respectable while the answer still moves kilometres with the starting point.

Elevation: AWS Terrain Tiles. Maps: OpenTopoMap, OpenStreetMap, Esri (display only). Sky-model training
imagery: Sentinel-2 cloudless 2016 by EOX, CC BY 4.0. Place search: Open-Meteo.
Leaflet (BSD-2) is bundled in `assets/`. Licence: MIT.
