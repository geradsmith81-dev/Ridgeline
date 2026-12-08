# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""Ridgeline - controls for collections, site sensitivity, offline use, the local gazetteer,
scanned-print borders and the decision about a result (adapted from Batch Photo Geolocator)."""
import html
import io
import os

import pandas as pd
import streamlit as st
from PIL import Image

import desktop as dk
import localnames as ln
import network as net
import records as rc
import skyline as sk

NO_COLLECTION = '(none: results are not kept)'


# ------------------------------------------------------------------------------------------
# state helpers
# ------------------------------------------------------------------------------------------
def current_collection(ss):
    name = ss.get('coll_name')
    if not name or name == NO_COLLECTION:
        return None
    try:
        return rc.load_collection(name)
    except (OSError, ValueError):
        return None


def restricted_now(ss):
    c = current_collection(ss)
    if c is not None:
        return c.get('sensitivity', 'restricted') == 'restricted'
    return ss.get('sensitivity', 'restricted') == 'restricted'


def file_tag(ss):
    return 'RESTRICTED_' if restricted_now(ss) else ''


# ------------------------------------------------------------------------------------------
# top panel
# ------------------------------------------------------------------------------------------
def top_panel(ss, local_gazetteer):
    if 'offline' not in ss:                       # RIDGELINE_OFFLINE=1 starts the app offline
        ss['offline'] = os.environ.get('RIDGELINE_OFFLINE') == '1'
    net.set_offline(bool(ss['offline']))
    c = current_collection(ss)
    sens = 'RESTRICTED' if restricted_now(ss) else 'public'
    state = (f"Collection: <b>{html.escape(c['name'])}</b> ({len(c['items'])} saved)" if c
             else 'No collection: results are not kept')
    st.markdown(f'<div class="ag-note">{state} · results are <b>{sens}</b> · '
                f"{'<b>offline</b> (nothing is downloaded)' if net.offline() else 'online'} · "
                f'local gazetteer: {len(local_gazetteer()):,} places</div>', unsafe_allow_html=True)
    if not dk.keeps_data():
        st.caption('On this online copy, collections and imported place names are kept for this browser session '
                   'only and are not visible to anyone else. Download an export before you close the page.')
    with st.expander('Collection, privacy and place names'):
        t1, t2, t3, t4 = st.tabs(['Collection', 'Privacy and offline', 'Local gazetteer', 'Saved photos and export'])
        with t1:
            _collection_tab(ss, c)
        with t2:
            _privacy_tab(ss, c)
        with t3:
            _gazetteer_tab(ss, local_gazetteer)
        with t4:
            _saved_tab(ss, c)


def _collection_tab(ss, c):
    st.caption('A collection keeps, for each photo, the search settings, the verdict, the best places and '
               'your decision, so work on a set of photos can continue another day. The photos themselves '
               'are never stored; only their names and a fingerprint.')
    names = [NO_COLLECTION] + rc.list_collections()
    cur = ss.get('coll_name') if ss.get('coll_name') in names else NO_COLLECTION
    ss['coll_name'] = st.selectbox('Work in collection', names, index=names.index(cur), key='coll_pick')
    n1, n2 = st.columns([3, 1], vertical_alignment='bottom')
    new = n1.text_input('New collection name', key='coll_new', placeholder='e.g. Ancestors in Photo Negative - set 3')
    if n2.button('Create', disabled=not new.strip(), width='stretch'):
        if rc.slug(new) in rc.list_collections():
            st.error('A collection with that name exists.')
        else:
            rc.new_collection(new, 'restricted')
            ss['coll_name'] = rc.slug(new)
            st.rerun()


def _privacy_tab(ss, c):
    st.markdown('**Site sensitivity.** Where a photo was taken can locate culturally sensitive places. '
                'Results are therefore treated as **restricted** unless you say otherwise: downloads are '
                'labelled RESTRICTED, and a public version can remove or blur the locations. Decide with '
                'the communities concerned what may be shared (CARE principles: Authority to control).')
    cur = (c or {}).get('sensitivity') or ss.get('sensitivity', 'restricted')
    val = st.radio('Results of this ' + ('collection' if c else 'session') + ' are',
                   ['restricted', 'public'], index=0 if cur == 'restricted' else 1, horizontal=True, key='sens_radio')
    if c and val != c.get('sensitivity'):
        c['sensitivity'] = val
        rc.save_collection(c)
    ss['sensitivity'] = val
    st.markdown('**Offline.** Nothing is downloaded: elevation and map tiles already stored on this computer '
                'are used, and place search uses the local gazetteer only.')
    st.toggle('Offline', key='offline')
    st.checkbox('Search the local gazetteer only (do not send place names to the online place search)',
                key='local_only')
    st.caption(f'Ridgeline names itself to every service it contacts ({net.USER_AGENT}). A service that '
               'refuses is reported plainly; Ridgeline never retries with a disguised client.')


def _gazetteer_tab(ss, local_gazetteer):
    g = local_gazetteer()
    st.caption('Places kept on this computer, searched before the online place search. Import a list of '
               'named places (CSV or text): for example the USGS GNIS DomesticNames file for a state, a '
               'GeoNames country file, or your own list. Local and Indigenous place names need the permission '
               'of their knowledge holders, which is recorded with them.')
    up = st.file_uploader('Place-name file (CSV, TXT, TSV)', type=['csv', 'txt', 'tsv'], key='gaz_up')
    if up is not None:
        try:
            df, cols = ln.read_table(up.getvalue(), up.name)
        except Exception as e:     # noqa: BLE001
            st.error(f'The file could not be read ({e}).')
            df = None
        if df is not None:
            opts = [None] + list(df.columns)
            c1, c2, c3 = st.columns(3)
            pick = {}
            for col, key, lab in ((c1, 'name', 'Name column'), (c2, 'lat', 'Latitude column'),
                                  (c3, 'lon', 'Longitude column')):
                pick[key] = col.selectbox(lab, opts, index=opts.index(cols[key]) if cols[key] in opts else 0,
                                          key=f'gz_{key}')
            c1, c2, c3 = st.columns(3)
            for col, key, lab in ((c1, 'id', 'Id column'), (c2, 'kind', 'Kind column'),
                                  (c3, 'alt', 'Other names column')):
                pick[key] = col.selectbox(lab, opts, index=opts.index(cols[key]) if cols[key] in opts else 0,
                                          key=f'gz_{key}')
            c1, c2 = st.columns(2)
            guess = 'GNIS' if 'prim_lat_dec' in df.columns else 'GN' if 'geonameid' in df.columns else 'LOC'
            prefix = c1.text_input('Id prefix', guess, key='gz_prefix')
            source = c2.text_input('Source', up.name, key='gz_source')
            indig = st.checkbox('These are local or Indigenous place names', key='gz_indig')
            perm = st.text_input('Permission and attribution (who agreed, and how they are to be credited)',
                                 key='gz_perm') if indig else ''
            area = st.checkbox('Keep only places within 2° of the current starting point', key='gz_area',
                               disabled=not ss.get('start'))
            if st.button('Import places', type='primary', disabled=not (pick['name'] and pick['lat'] and pick['lon'])):
                if indig and not perm.strip():
                    st.error('Record the permission and attribution first.')
                else:
                    bbox = None
                    if area and ss.get('start'):
                        s0 = ss['start']
                        bbox = (s0['lon'] - 2, s0['lat'] - 2, s0['lon'] + 2, s0['lat'] + 2)
                    new, warns = ln.normalise(df, pick, source, prefix.strip() or 'LOC', perm.strip(), bbox)
                    ss['gaz'] = ln.merge(g, new)
                    ln.save(ss['gaz'])
                    for w in warns:
                        st.warning(w)
                    st.success(f'{len(new):,} places imported.')
    st.markdown('**Other names for a place**')
    st.caption('Record a historical or local name, or the name used in a photo caption, for a place in the '
               'local gazetteer. Each name needs its evidence. Place search then finds the place by either name.')
    q = st.text_input('Find the place', key='alt_q')
    hits = ln.search(g, q, 10, 60) if q else []
    if q and not hits:
        st.caption('No match in the local gazetteer.')
    if hits:
        i = st.selectbox('Place', list(range(len(hits))), format_func=lambda k: hits[k]['label'], key='alt_pick')
        gid = hits[i]['gid']
        row = g[g['gid'] == gid].iloc[0]
        for a in ln.alt_names_of(row['alt_names']):
            a1, a2 = st.columns([5, 1])
            a1.write(f"**{a['name']}** (evidence: {a.get('source', '')})")
            if a2.button('Remove', key=f'rm_{gid}_{a["name"]}'):
                ss['gaz'] = ln.remove_alt_name(g, gid, a['name'])
                ln.save(ss['gaz'])
                st.rerun()
        a1, a2 = st.columns(2)
        nm = a1.text_input('Other name', key='alt_name')
        ev = a2.text_input('Evidence (where this name is used)', key='alt_ev')
        if st.button('Add other name', disabled=not (nm.strip() and ev.strip())):
            try:
                ss['gaz'], warn = ln.add_alt_name(g, gid, nm, ev)
                ln.save(ss['gaz'])
                if warn:
                    st.warning(warn)
                st.success(f'"{nm}" recorded for {row["name"]}.')
            except (ValueError, KeyError) as e:
                st.error(str(e))


def _saved_tab(ss, c):
    if c is None:
        st.caption('Choose or create a collection first.')
        return
    if not c['items']:
        st.caption('Nothing saved yet. After a search, record your decision under the results.')
        return
    rows = [dict(photo=it['photo_name'], status=(it.get('decision') or {}).get('status', ''),
                 lat=(it.get('decision') or {}).get('lat'), lon=(it.get('decision') or {}).get('lon'),
                 confidence=(it.get('decision') or {}).get('confidence', ''),
                 verdict=rc.VERDICT_LABEL.get((it.get('verdict') or {}).get('label'), ''),
                 saved=it['saved_at'][:16].replace('T', ' ')) for it in c['items']]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    d1, d2 = st.columns([3, 1], vertical_alignment='bottom')
    rm = d1.selectbox('Remove a saved photo', [None] + [it['id'] for it in c['items']],
                      format_func=lambda i: '' if i is None else next(x['photo_name'] for x in c['items'] if x['id'] == i),
                      key='rm_item')
    if d2.button('Remove', disabled=rm is None, width='stretch'):
        rc.remove_item(c, rm)
        st.rerun()
    st.markdown('**Export the collection**: CSV (columns lon and lat), GeoPackage (camera places, view cones, '
                'skyline ridges) and a README, in one zip.')
    data, name = rc.export_zip(c)
    st.download_button('Download collection' + (' (RESTRICTED)' if c.get('sensitivity') == 'restricted' else ''),
                       data, name, 'application/zip', key='dl_coll')
    st.markdown('**Public version**: restricted places are removed, or blurred to grid cells with their '
                'direction, view cone, skyline ridge, search start and reasons left out.')
    p1, p2 = st.columns(2)
    mode = p1.radio('Restricted places', ['generalise', 'remove'], horizontal=True, key='pub_mode')
    cell = p2.number_input('Grid cell size (km)', 1.0, 100.0, 10.0, key='pub_cell', disabled=mode == 'remove')
    pdata, pname = rc.export_zip(c, public=True, mode=mode, cell_km=cell)
    st.download_button('Download public version', pdata, pname, 'application/zip', key='dl_pub')


# ------------------------------------------------------------------------------------------
# scanned print / negative border
# ------------------------------------------------------------------------------------------
def border_controls(ss, photo, im):
    key = f"frame_{photo['hash']}"
    auto = ss.setdefault(f"auto_{photo['hash']}", sk.auto_frame(im))
    with st.expander('Scanned print or negative: leave out the border'
                     + (' (a border was found)' if any(auto) else '')):
        st.caption('A white print border or a dark negative edge can be read as the skyline. Set the margins so '
                   'that only the picture is inside. The top margin found automatically is kept small, because a '
                   'pale sky looks like a white border. Camera data (EXIF) is not used for the lens angle when a '
                   'border is left out, as the picture is then cropped.')
        use = st.checkbox('Leave out a border', value=any(auto), key=f'use_{key}')
        W, H = im.size
        cur = ss.get(key, auto)
        cols = st.columns(4)
        lim = (W // 3, H // 3, W // 3, H // 3)
        vals = tuple(int(cols[i].number_input(lab, 0, lim[i], int(min(cur[i], lim[i])), key=f'{key}_{i}',
                                              disabled=not use))
                     for i, lab in enumerate(['Left (px)', 'Top (px)', 'Right (px)', 'Bottom (px)']))
        ss[key] = vals
    return vals if use else (0, 0, 0, 0)


# ------------------------------------------------------------------------------------------
# decision about a result
# ------------------------------------------------------------------------------------------
def decision_panel(ss, photo, im, info, R, cands, sel, vkind, vtext, vratio, region, V, spacing, cam_h, max_km):
    res = R['res']
    sp_km = float(res['coarse'].get('spacing_km', spacing))
    area = (region or {}).get('area_km2')
    st.markdown('**Your decision** - which place, if any, do you accept, and why? The decision is what the '
                'downloads below record; the search only suggests.')
    c = current_collection(ss)
    dkey = f"decision_{photo['hash']}"
    with st.form(f'decide_{photo["hash"]}'):
        status = st.radio('This photo is', ['placed', 'not placed'], horizontal=True)
        k1, k2, k3 = st.columns(3)
        rank = k1.selectbox('Accepted place', list(range(len(cands))), index=sel,
                            format_func=lambda i: f"#{i + 1}  {cands[i]['lat']:.4f}, {cands[i]['lon']:.4f}")
        conf = k2.selectbox('Confidence', rc.CONFIDENCE,
                            index={'strong': 0, 'likely': 1}.get(vkind, 2))
        prec = k3.number_input('Precision radius (m)', 10.0, 50000.0, float(rc.default_precision_m(area, sp_km)),
                               help='Filled in from the area that fits almost as well (or the grid spacing). '
                                    'Widen it when the verdict is not Strong.')
        basis = st.multiselect('Evidence used', rc.BASIS, default=['skyline match'])
        why = st.text_area('Reason (one to three sentences)')
        sens = st.checkbox('This place is culturally sensitive (restricted even in a public collection)')
        ok = st.form_submit_button('Record decision' + (f' in "{c["name"]}"' if c else ''), type='primary')
    if ok:
        try:
            d = rc.decide(status, rank, cands[rank], prec, conf if status == 'placed' else '', basis, why, sens,
                          cam_h, ((os.environ.get('USERNAME') or os.environ.get('USER') or '') if dk.is_desktop() else ''))
            view = dict(cone_km=V['median_km'] if (V and rank == sel) else 8.0,
                        ridge=V['ridge'] if (V and rank == sel) else [])
            item = rc.make_item(photo['name'], photo['hash'],
                                dict(start=R['start'], radius_km=R['radius'], spacing_km=sp_km, hfov=R.get('hfov'),
                                     cam_h=cam_h, max_km=max_km, kind='pano' if R.get('cam') else 'photo'),
                                cands, (vkind, vtext, vratio), area, view, d)
            ss[dkey] = item
            if c is not None:
                rc.add_item(c, item)
                st.success(f'Decision recorded in "{c["name"]}".')
            else:
                st.success('Decision recorded for this session. Choose a collection at the top to keep it.')
        except ValueError as e:
            st.error(str(e))
    item = ss.get(dkey)
    if not item:
        st.caption('Record a decision to download the photo with GPS tags or a GeoPackage of this result.')
        return
    d = item['decision']
    restricted = restricted_now(ss) or d.get('sensitive')
    tag = 'RESTRICTED_' if restricted else ''
    stem = os.path.splitext(photo['name'])[0][:40]
    one = dict(name=(c or {}).get('name', 'session'), sensitivity='restricted' if restricted else 'public',
               items=[item])
    st.caption(f"Recorded: {d['status']}" + (f", place #{d['rank'] + 1}, {d['confidence']} confidence, "
                                              f"±{d['precision_m']:.0f} m" if d['status'] == 'placed' else '')
               + f". {d['reasoning']}")
    e1, e2 = st.columns(2)
    if d['status'] == 'placed':
        try:
            exif_in = dict(Image.open(io.BytesIO(photo['data'])).getexif())
        except Exception:     # noqa: BLE001
            exif_in = None
        jpg = rc.geotagged_jpeg(im, d, caption=photo['name'],
                                artist=((os.environ.get('USERNAME') or os.environ.get('USER') or '') if dk.is_desktop() else ''),
                                comment=(f"Ridgeline: {rc.VERDICT_LABEL.get(vkind, '')}; fit {d['rms_deg']:.2f} deg; "
                                         f"precision {d['precision_m']:.0f} m; confidence {d['confidence']}; "
                                         f"{'; '.join(d['basis'])}"
                                         + ('; RESTRICTED' if restricted else '')),
                                exif_in=exif_in)
        e1.download_button('Photo with GPS tags (JPEG)', jpg, f'{tag}{stem}_geotagged.jpg', 'image/jpeg',
                           key='dl_jpg', help='A copy of the photo with the accepted position, direction and '
                                              'precision in its EXIF data (readable by ArcGIS Pro "Geotagged '
                                              'Photos To Points").')
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pth = os.path.join(td, 'place.gpkg')
        rc.to_gpkg(one, [item], pth)
        with open(pth, 'rb') as f:
            gp = f.read()
    e2.download_button('This result as a GeoPackage', gp, f'{tag}ridgeline_{stem}.gpkg',
                       'application/geopackage+sqlite3', key='dl_gpkg',
                       disabled=d['status'] != 'placed')
    if restricted:
        st.caption(rc.RESTRICTED_NOTE)
