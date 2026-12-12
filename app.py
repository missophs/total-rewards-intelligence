"""Pay Equity & Compensation Intelligence — Northbridge Group (example data).
Built for Melissa Weiss's demo portfolio. All data is synthetic.
AI runs locally/deterministically (sklearn/numpy/pandas) — no paid APIs, no LLM keys.
The system flags and drafts; a human always approves. AI never changes anyone's pay.
"""
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import numpy as np, pandas as pd, streamlit as st
import streamlit.components.v1 as components
from datetime import datetime
from data_engine import (build_architecture, generate_employees, compute_metrics,
                         band_for, leveler_suggest, clean_title, FAMILIES, LOCATIONS, LOAD_FACTOR,
                         gap_summary, generate_prior_employees, race_audit, race_audit_by_population,
                         build_fix_list, market_mid, keep_up_cost, LOCATION_LAWS, fix_components,
                         example_staff_list, prepare_staff_list, compression_group,
                         with_load_factor)

st.set_page_config(page_title="Pay Equity & Compensation Intelligence", layout="wide")

# ---------------------------------------------------------------------------
# Design pass — ONE global style block for the whole app (the design system):
# the layered-blue palette is the single visual language; headings share one
# size ladder and one spacing rhythm; and the page selector reads as a row
# of pills. Content never comes from this block — it only styles.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  :root{
    --nb-navy:#14497e; --nb-blue:#2563eb; --nb-ink:#1f2a37; --nb-muted:#33475e;
    --nb-line:#b9d2ec; --nb-wash:#eef4fb;
  }
  [data-testid="stAppViewContainer"] h1{
    font-size:2.0rem; line-height:1.15; letter-spacing:-0.01em; color:#12395e;
    margin-bottom:0.35rem;
  }
  [data-testid="stAppViewContainer"] h2{
    font-size:1.45rem; line-height:1.25; color:var(--nb-navy);
    margin-top:0.6rem; margin-bottom:0.45rem;
  }
  [data-testid="stAppViewContainer"] h3{
    font-size:1.22rem; line-height:1.3; color:var(--nb-navy);
    margin-top:1.1rem; margin-bottom:0.35rem;
  }
  [data-testid="stAppViewContainer"] h4{
    font-size:1.08rem; line-height:1.3; color:var(--nb-navy);
    margin-top:1.15rem; margin-bottom:0.3rem;
  }
  [data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] li{
    line-height:1.5;
  }
  /* The page selector as a row of pills, one per page. */
  [data-testid="stRadio"] [role="radiogroup"]{ gap:0.35rem; flex-wrap:wrap; }
  [data-testid="stRadio"] [role="radiogroup"] label{
    background:var(--nb-wash); border:1px solid var(--nb-line);
    border-radius:999px; padding:0.18rem 0.65rem; margin:0;
  }
  [data-testid="stRadio"] [role="radiogroup"] label p{ font-size:0.92rem; }
  /* The pay-bands explainer box (Start Here and the Jobs page). */
  .bands-box{
    background:#ffffff; border:1px solid var(--nb-line); border-radius:8px;
    padding:4px 14px 8px 14px; margin:10px 0;
  }
  /* The flagged-groups color key, shown above the chart it belongs to. */
  .flag-key{ display:flex; flex-wrap:wrap; gap:0.5rem 1.2rem; margin:6px 0 2px 0; }
  .flag-key .sw{
    display:inline-block; width:14px; height:14px; border-radius:3px;
    border:1px solid #33475e; vertical-align:-2px; margin-right:6px;
  }
  /* Page changes must land INSTANTLY at the top — never a slow glide.
     (Streamlit renders this style block into the app's own document, so
     this rule governs the page the reader actually scrolls.) */
  html{ scroll-behavior:auto !important; }
  /* Tighter rhythm: less air around charts, captions and dividers, so a
     chart and the words that belong to it read as one block. */
  [data-testid="stAppViewContainer"] .block-container{ padding-top:1.4rem; padding-bottom:1rem; }
  [data-testid="stCaptionContainer"]{ margin-top:-6px; margin-bottom:8px; }
  [data-testid="stAppViewContainer"] hr{ margin:0.7rem 0 !important; }
  /* One direction-line style everywhere (Dec 10 sweep): every click
     instruction is bold + italic at the same size on every page. */
  .click-line{
    font-weight:700; font-style:italic; font-size:0.95rem; line-height:1.4;
    color:var(--nb-ink); margin:6px 0 8px 0;
  }
  /* The re-cost line: italic, tight to the words around it. */
  .recost-line{
    font-style:italic; font-size:0.95rem; line-height:1.45;
    color:var(--nb-muted); margin:4px 0 8px 0;
  }
  /* A summary whose lines sit close together as one block. */
  .tight-block p{ margin:0 0 3px 0; line-height:1.45; }
  /* The fix-pay budget explanation: italic, a touch larger than body. */
  .slider-explain{
    font-style:italic; font-size:1.05rem; line-height:1.5;
    color:var(--nb-ink); margin:2px 0 6px 0;
  }
  /* Table/chart toggle buttons: clear buttons, bold + italic like
     every other click instruction. */
  .st-key-fam_alloc_toggle [data-testid="stButton"] button,
  .st-key-bridge_toggle [data-testid="stButton"] button{
    background:var(--nb-wash) !important; color:var(--nb-navy) !important;
    border:2px solid var(--nb-navy) !important; border-radius:8px !important;
    padding:0.45rem 1rem !important;
  }
  .st-key-fam_alloc_toggle [data-testid="stButton"] button p,
  .st-key-bridge_toggle [data-testid="stButton"] button p{
    font-weight:700 !important; font-style:italic !important;
    font-size:0.95rem !important; color:var(--nb-navy) !important;
    margin:0 !important;
  }
  [data-testid="stExpander"]{ margin:6px 0; background:#f7fafd; }
  /* THE ANSWER, first: the hero strip. One navy band carries the page's
     bottom line; the KPI cards under it are the same stat cards used
     across the app. Navy = the answer, mid-blue = evidence (the charts),
     pale = detail backgrounds (expanders, the noticed callout) — the
     layered blues as one system, so nothing else competes with the hero. */
  .hero-strip{
    background:linear-gradient(135deg, #14497e, #2563eb); color:#ffffff;
    border-radius:10px; padding:14px 18px; margin:2px 0 12px 0;
    font-size:1.16rem; line-height:1.4; font-weight:600;
  }
  .hero-brief{ font-size:1.0rem; font-weight:400; }
  .hero-brief p{ margin:0 0 5px 0; line-height:1.45; color:#ffffff; }
  .hero-brief .hero-conf{ font-size:0.85rem; opacity:0.85; font-style:italic; margin-bottom:0; }
  /* THE ONE CHATBOT: a compact floating-action-button pill pinned to
     the bottom right of the screen on every page — always in the same
     place however far the reader scrolls. Tapping it opens the one
     shared chat panel just above the button; the same button (then
     labeled 'Close') closes it. The keyed containers are Streamlit's own
     st-key- classes, so the fixed positioning is part of the app's one
     global style block. EVERY size-bearing property is pinned in px with
     !important — font-size on the button AND on the words inside it,
     padding, line-height, width, height and min-height — because the
     framework's own button styles otherwise re-inflate the pill: an
     earlier pass that only set rem font-size/padding on the button
     itself left the live button ~620x110px with ~36px text. */
  .st-key-askchat_btn_wrap{
    position:fixed; right:22px; bottom:22px; z-index:1000001; width:fit-content;
  }
  .st-key-askchat_btn_wrap [data-testid="stButton"]{
    width:fit-content !important;
  }
  .st-key-askchat_btn_wrap [data-testid="stButton"] button{
    border-radius:999px; background:var(--nb-blue); color:#ffffff;
    border:2px solid var(--nb-navy); font-weight:700;
    font-size:17px !important; line-height:1.3 !important;
    padding:10px 18px !important; width:fit-content !important;
    height:auto !important; min-height:0 !important;
    box-shadow:0 6px 18px rgba(20,73,126,0.42);
    transition:background-color 150ms ease, border-color 150ms ease, transform 150ms ease;
  }
  /* A small chat-bubble glyph before the words, drawn as an inline SVG
     (not an emoji), so the button reads as the chat it opens. */
  .st-key-askchat_btn_wrap [data-testid="stButton"] button p::before{
    content:""; display:inline-block; width:1.15em; height:1.15em;
    margin-right:0.55em; vertical-align:-0.18em;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='white'%3E%3Cpath d='M4 3h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-5 4v-4H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z'/%3E%3C/svg%3E");
    background-size:contain; background-repeat:no-repeat;
  }
  @media (hover: hover) and (pointer: fine){
    .st-key-askchat_btn_wrap [data-testid="stButton"] button:hover{
      background:var(--nb-navy); color:#ffffff; border-color:var(--nb-navy);
      transform:scale(1.02);
    }
  }
  .st-key-askchat_btn_wrap [data-testid="stButton"] button p{
    font-size:17px !important; font-weight:700; color:#ffffff;
    line-height:1.3 !important; margin:0 !important; white-space:nowrap;
  }
  /* No icon toolbars on tables and no anchor-link icons on headings:
     the small hover icons Streamlit adds next to dataframes and
     headings are hidden app-wide, so words and tables stand alone. */
  [data-testid="stDataFrameToolbar"]{ display:none !important; }
  [data-testid="stElementToolbar"]{ display:none !important; }
  [data-testid="stHeaderActionElements"]{ display:none !important; }
  [data-testid="stAppViewContainer"] h1 a, [data-testid="stAppViewContainer"] h2 a,
  [data-testid="stAppViewContainer"] h3 a, [data-testid="stAppViewContainer"] h4 a,
  [data-testid="stAppViewContainer"] h5 a, [data-testid="stAppViewContainer"] h6 a{
    display:none !important;
  }
  /* The panel is always in the page; a marker inside it carries the
     open/closed state, so opening and closing are one retargetable CSS
     transition (transform + opacity only, strong ease-out, origin at the
     Ask Chat button below it) instead of the panel popping in and out
     of existence. Exit runs the same way entrance did. */
  .st-key-askchat_panel_wrap{
    position:fixed; right:22px; bottom:80px; z-index:1000000;
    width:min(440px, 94vw); max-height:72vh; overflow-y:auto;
    background:#ffffff; border:1px solid var(--nb-line);
    border-left:6px solid var(--nb-blue); border-radius:12px;
    box-shadow:0 10px 30px rgba(20,40,70,0.28); padding:12px 14px;
    transform-origin:100% 100%;
    transition:transform 250ms cubic-bezier(0.23, 1, 0.32, 1),
               opacity 250ms cubic-bezier(0.23, 1, 0.32, 1),
               visibility 0s;
  }
  .st-key-askchat_panel_wrap:has(.askchat-closed){
    opacity:0; visibility:hidden; transform:scale(0.95); pointer-events:none;
    transition:transform 250ms cubic-bezier(0.23, 1, 0.32, 1),
               opacity 250ms cubic-bezier(0.23, 1, 0.32, 1),
               visibility 0s linear 250ms;
  }
  .askchat-closed, .askchat-open{ height:0; overflow:hidden; }
  @media (prefers-reduced-motion: reduce){
    .st-key-askchat_panel_wrap{
      transition:opacity 200ms ease, visibility 0s;
    }
    .st-key-askchat_panel_wrap:has(.askchat-closed){
      transform:none;
      transition:opacity 200ms ease, visibility 0s linear 200ms;
    }
  }
  /* Page navigation buttons (Back / Continue at the foot of every page):
     solid and large, in colors of their own — Continue is a deep green
     fill, Back is white with a solid dark-slate outline. Neither is blue,
     so neither can be mistaken for the Ask Chat button, which stays
     bright blue. */
  .st-key-next_btn_0 [data-testid="stButton"] button, .st-key-next_btn_1 [data-testid="stButton"] button,
  .st-key-next_btn_2 [data-testid="stButton"] button, .st-key-next_btn_3 [data-testid="stButton"] button,
  .st-key-next_btn_4 [data-testid="stButton"] button, .st-key-next_btn_5 [data-testid="stButton"] button,
  .st-key-next_btn_6 [data-testid="stButton"] button, .st-key-next_btn_7 [data-testid="stButton"] button,
  .st-key-next_btn_8 [data-testid="stButton"] button, .st-key-next_btn_9 [data-testid="stButton"] button{
    background:#0b6e4f !important; color:#ffffff !important;
    border:2px solid #0b6e4f !important; border-radius:12px !important;
    font-size:1.1rem !important; font-weight:700 !important;
    padding:0.8rem 1.2rem !important;
  }
  .st-key-next_btn_0 [data-testid="stButton"] button p, .st-key-next_btn_1 [data-testid="stButton"] button p,
  .st-key-next_btn_2 [data-testid="stButton"] button p, .st-key-next_btn_3 [data-testid="stButton"] button p,
  .st-key-next_btn_4 [data-testid="stButton"] button p, .st-key-next_btn_5 [data-testid="stButton"] button p,
  .st-key-next_btn_6 [data-testid="stButton"] button p, .st-key-next_btn_7 [data-testid="stButton"] button p,
  .st-key-next_btn_8 [data-testid="stButton"] button p, .st-key-next_btn_9 [data-testid="stButton"] button p{
    font-size:1.1rem !important; font-weight:700 !important; color:#ffffff !important;
  }
  .st-key-prev_btn_1 [data-testid="stButton"] button, .st-key-prev_btn_2 [data-testid="stButton"] button,
  .st-key-prev_btn_3 [data-testid="stButton"] button, .st-key-prev_btn_4 [data-testid="stButton"] button,
  .st-key-prev_btn_5 [data-testid="stButton"] button, .st-key-prev_btn_6 [data-testid="stButton"] button,
  .st-key-prev_btn_7 [data-testid="stButton"] button, .st-key-prev_btn_8 [data-testid="stButton"] button, .st-key-prev_btn_9 [data-testid="stButton"] button{
    background:#ffffff !important; color:#22303f !important;
    border:2px solid #33475e !important; border-radius:12px !important;
    font-size:1.1rem !important; font-weight:700 !important;
    padding:0.8rem 1.2rem !important;
  }
  .st-key-prev_btn_1 [data-testid="stButton"] button p, .st-key-prev_btn_2 [data-testid="stButton"] button p,
  .st-key-prev_btn_3 [data-testid="stButton"] button p, .st-key-prev_btn_4 [data-testid="stButton"] button p,
  .st-key-prev_btn_5 [data-testid="stButton"] button p, .st-key-prev_btn_6 [data-testid="stButton"] button p,
  .st-key-prev_btn_7 [data-testid="stButton"] button p, .st-key-prev_btn_8 [data-testid="stButton"] button p, .st-key-prev_btn_9 [data-testid="stButton"] button p{
    font-size:1.1rem !important; font-weight:700 !important; color:#22303f !important;
  }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load(_cache_version="2026-12-10-race-starting-gaps"):
    df = generate_employees()
    M = compute_metrics(df)
    prior = gap_summary(generate_prior_employees())
    race = race_audit(df)
    racepop = race_audit_by_population(df)
    fixlist = build_fix_list(df, M)
    return df, build_architecture(), M, prior, race, racepop, fixlist
df, arch, M, PRIOR, RACE, RACEPOP, FIXLIST = load()
fmt = lambda x: f"${x:,.0f}"
EXAMPLE_M = M  # the built-in example's workings, kept under their own name:
# the dataset selection below may rebind M to an uploaded file's workings,
# and the 'what changed' comparison needs the example's figures as the
# baseline a visitor was looking at before their first upload.

# --- THE WORKING DATASET ---------------------------------------------------
# The app runs on ONE staff list at a time. By default that is the built-in
# example (Northbridge). When a visitor drops in their own staff list on
# the Overview page (see _activate_upload), the uploaded rows become the
# working dataset for the WHOLE session — every page's cards, charts,
# gaps, flagged groups and fix cost are worked out from that file, because
# every page and helper below reads these same module-level names. The
# banner at the top of every page says which dataset is on screen, and
# its button restores the built-in example. An uploaded file has no last
# cycle, so PRIOR is None while one is loaded and the two places that
# quote last cycle say so instead of quoting the example's.
EXAMPLE_DF = df
DATA_SOURCE_NAME = None
if st.session_state.get("dataset") == "upload" and "upload_bundle" in st.session_state:
    _bundle = st.session_state["upload_bundle"]
    df, M, PRIOR = _bundle["df"], _bundle["M"], None
    RACE, RACEPOP, FIXLIST = _bundle["race"], _bundle["racepop"], _bundle["fixlist"]
    DATA_SOURCE_NAME = _bundle["name"]

# --- THE EMPLOYER-COST LOAD (one company setting) -------------------------
# Benefits, payroll taxes and other employer costs are carried as ONE
# percentage on top of pay for the whole company — never per person.
# The setting lives on Page 1 (inside 'Put your numbers in'); it is a
# company setting, not a property of any file, so it applies to
# whichever dataset is active and survives dataset switches. Nothing
# set means the stated default: 32%. At 32% the frames and workings
# above are used exactly as they stand; at any other setting the
# active frame's fully-loaded column is reworked at the new rate and
# the metrics rebuilt from it — once per (dataset, setting), then
# cached in the session — so every loaded figure in the app (the
# total cost, the money parts, the per-job costs, the Leader page)
# follows the setting from this one place.
_lp_raw = st.session_state.get("load_pct")
if _lp_raw is None:
    # The Page 1 widget is not rendered on other pages, and a widget's
    # state does not survive the runs it is absent from — the setting
    # is mirrored in a plain session key (load_pct_setting, written by
    # the input section) precisely so it survives those runs.
    _lp_raw = st.session_state.get("load_pct_setting", 32)
LOAD_PCT = float(32 if _lp_raw is None else _lp_raw)
LOAD_PCT = min(80.0, max(0.0, LOAD_PCT))
LOAD_TXT = f"{LOAD_PCT:g}"
# The disclosure that travels with every loaded total: the benefits
# part is a percentage on top of pay, not a measured cost, and the app
# says so in these exact words wherever the total is shown.
LOAD_DISCLOSURE = (f"If no benefits cost is given, {LOAD_TXT}% is added on top of pay "
                   "to cover benefits, payroll taxes and other employer costs.")
EFF_LOAD = 1 + LOAD_PCT / 100
if abs(EFF_LOAD - LOAD_FACTOR) > 1e-12:
    _ds_key = (("upload", st.session_state.get("active_upload_id"),
                st.session_state.get("quarter_view"))
               if DATA_SOURCE_NAME else ("example",))
    _load_cache = st.session_state.setdefault("_load_cache", {})
    _hit = _load_cache.get((_ds_key, LOAD_PCT))
    if _hit is None:
        _loaded_df = with_load_factor(df, EFF_LOAD)
        _hit = (_loaded_df, compute_metrics(_loaded_df))
        _load_cache.clear()
        _load_cache[(_ds_key, LOAD_PCT)] = _hit
    df, M = _hit

def _file_identity(up):
    """One dropped file's identity: its name, its size and a hash of its
    bytes. The same file dropped twice is the same file; a different
    file that happens to share the name (or even the size) is a
    different one. This identity is what 'a new upload' means in every
    activation check below."""
    try:
        _digest = hashlib.md5(up.getvalue()).hexdigest()
    except Exception:
        _digest = ""
    return (up.name, up.size, _digest)

def _bundle_for(frame, name, full=None):
    """The working-dataset bundle for one staff frame: every shared
    working computed from its rows once. `full` is the whole file the
    frame came from — when a single quarter is on screen the frame is
    that quarter's rows and `full` keeps the whole year, so Whole
    year and the once-a-year save always have every row."""
    _m = compute_metrics(frame)
    return {"df": frame, "full_df": full if full is not None else frame,
            "name": name, "M": _m,
            "race": race_audit(frame),
            "racepop": race_audit_by_population(frame),
            "fixlist": build_fix_list(frame, _m),
            "bands_from_file": bool(frame.attrs.get("bands_from_file", True)),
            "prev_snapshot": None, "yoy_snapshot": None}

def _quarters_in(frame):
    """The quarters deciphered from a staff list's Quarter column:
    the sorted quarter numbers (1-4) actually present in its rows."""
    if frame is None or "quarter" not in frame.columns:
        return []
    return sorted({int(q) for q in frame["quarter"].dropna().unique()})

def _clear_dataset_leftovers():
    """Chat, working record and hand-edited raise percentages were
    built from the previous view's numbers — they start fresh on any
    dataset or quarter switch."""
    st.session_state["chat_history"] = []
    st.session_state["offer_checks"] = []
    st.session_state["_last_check_keys"] = {}
    st.session_state.pop("_offer_log_baseline", None)
    st.session_state.pop("perf_pct_edits", None)
    st.session_state.pop("perf_edits_basis", None)

def _reset_bundle_cache(key, bundle):
    """Start the per-view cache for one dataset: the whole-year bundle
    just computed is kept under (dataset, None), so Whole year and
    every quarter already looked at come back without recomputing.
    A different file (or saved year) starts its own cache."""
    st.session_state["_bundle_cache"] = {(key, None): bundle}
    st.session_state["_snap_cache"] = {}

def _set_quarter_view(q):
    """Look at one quarter of the file on screen, or the whole year
    (q=None). The app deciphers quarters from the file's own Quarter
    column: picking Q2 filters the working dataset to Q2's rows and
    every page recalculates; Whole year restores every row exactly.
    The what-changed comparison lines the picked quarter up against
    the quarter before it in the same file."""
    _b = st.session_state["upload_bundle"]
    _full = _b["full_df"]
    _key = st.session_state.get("active_upload_id")
    _cache = st.session_state.setdefault("_bundle_cache", {})
    _snaps = st.session_state.setdefault("_snap_cache", {})
    _cached = _cache.get((_key, q))
    if _cached is None:
        _frame = _full if q is None else _full[_full["quarter"] == q]
        _cached = _bundle_for(_frame, _b["name"], full=_full)
        _cache[(_key, q)] = _cached
    _new = dict(_cached)
    _new["prev_snapshot"] = _b.get("prev_snapshot")
    _new["yoy_snapshot"] = _b.get("yoy_snapshot")
    st.session_state["upload_bundle"] = _new
    st.session_state["quarter_view"] = q
    if q is None:
        st.session_state["prev_snapshot"] = _new["prev_snapshot"]
        st.session_state["yoy_snapshot"] = _new["yoy_snapshot"]
    else:
        _year = _quarter_view_year()
        _snaps[(_key, q)] = _snap(f"{_year}-Q{q}", _new["M"])
        _present = _quarters_in(_full)
        _earlier = [p for p in _present if p < q]
        if _earlier:
            _p = _earlier[-1]
            _prev = _snaps.get((_key, _p))
            if _prev is None:
                _pb = _cache.get((_key, _p))
                _pm = _pb["M"] if _pb is not None else compute_metrics(
                    _full[_full["quarter"] == _p])
                _prev = _snap(f"{_year}-Q{_p}", _pm)
                _snaps[(_key, _p)] = _prev
            st.session_state["prev_snapshot"] = _prev
        else:
            st.session_state["prev_snapshot"] = None
        st.session_state["yoy_snapshot"] = None
    _clear_dataset_leftovers()

def _quarter_view_year():
    """The year a quarter view belongs to: the saved year on screen,
    or the current year for a file just uploaded."""
    _active = st.session_state.get("active_quarter")
    if _active and _saved_name_parts(_active) and _saved_name_parts(_active)[1] is None:
        return _saved_name_parts(_active)[0]
    return datetime.now().year

def _load_staff_file(up):
    """Load one dropped staff list and make it the app's working dataset.
    The file is read, prepared by the engine (which names any missing
    columns in plain words instead of crashing), and every shared
    working is computed from its rows once and kept in the session —
    from then on, every page reads the file's numbers. A file the check
    cannot run on changes nothing: the app stays on the built-in example
    and the message says why. Each distinct file is processed once: its
    identity is remembered, so ordinary reruns — and the 'Back to the
    built-in example' button — never silently reload it."""
    _ident = _file_identity(up)
    st.session_state["_upload_seen"] = _ident
    try:
        # A staff list arrives as an Excel sheet (.xlsx) or a CSV — the
        # name says which reader to use; both feed the same preparation.
        if str(up.name).lower().endswith((".xlsx", ".xls")):
            raw = pd.read_excel(up)
        else:
            raw = pd.read_csv(up)
    except Exception:
        st.session_state["upload_error"] = ("That file could not be read as a staff list, so nothing was loaded — it needs to be an Excel (.xlsx) or CSV file with the columns listed above.")
        return
    prepared, err = prepare_staff_list(raw)
    if err:
        st.session_state["upload_error"] = ("That file doesn't have the columns this check needs, so nothing was loaded — the column list above shows the shape.")
        return
    try:
        _m = compute_metrics(prepared)
        bundle = _bundle_for(prepared, up.name)
    except Exception:
        st.session_state["upload_error"] = ("That file loaded, but the check could not run on it, so nothing was loaded — it may be too small, or a column holds words where the check needs numbers.")
        return
    st.session_state["upload_bundle"] = bundle
    st.session_state["dataset"] = "upload"
    st.session_state["active_upload_id"] = _ident
    _reset_bundle_cache(_ident, bundle)
    st.session_state.pop("active_quarter", None)
    st.session_state.pop("quarter_view", None)
    st.session_state.pop("yoy_snapshot", None)
    # A file has just been activated, so any earlier 'went back to the
    # example' deactivation is spent — it named a previous file.
    st.session_state.pop("deactivated_upload_id", None)
    st.session_state.pop("upload_error", None)
    # Continuous monitoring bookkeeping: the panel's 'What changed' block
    # compares this file with the dataset the visitor was looking at
    # before it (the previous file, or the built-in example after they
    # went back to it). The very first upload has nothing before it, so
    # its block carries the placeholder line instead.
    st.session_state["prev_snapshot"] = st.session_state.get("last_snapshot")
    bundle["prev_snapshot"] = st.session_state["prev_snapshot"]
    st.session_state["last_snapshot"] = _snap(up.name, _m)
    # The chat conversation and the offer-check record were built from
    # the previous dataset's numbers — quoting them under this file
    # would mix two companies' figures, so both start fresh here.
    st.session_state["chat_history"] = []
    st.session_state["offer_checks"] = []
    st.session_state["_last_check_keys"] = {}
    st.session_state.pop("_offer_log_baseline", None)
    st.session_state.pop("perf_pct_edits", None)
    st.session_state.pop("perf_edits_basis", None)

def _activate_upload():
    """The staff-list upload box's on-change: the moment a file lands,
    the whole app switches to it (see _load_staff_file) — with one
    exception. After 'Back to the built-in example', the deactivated
    file is still sitting in the box; if this change is only that same
    file being re-registered by the widget, it must not take over
    again — the example stays in charge."""
    st.session_state.pop("_quarter_saved_msg", None)
    up = st.session_state.get("staff_upload")
    if up is None:
        return
    if _file_identity(up) == st.session_state.get("deactivated_upload_id"):
        return
    _load_staff_file(up)

def _back_to_example():
    """The banner button: restore the built-in example as the working
    dataset — authoritatively, for the whole app and across reruns.
    The deactivated file's identity is remembered: it stays listed in
    the upload box, but neither activation path (the widget's on-change
    nor the page-driven check in the input section) may bring it back
    while it sits there. A genuinely different file still activates the
    moment it lands, and so does this same file once the box has been
    emptied and it is dropped in again. The uploaded bundle stays in
    the session. As on upload, the chat and the offer-check record
    start fresh — they were built from the file's numbers, not the
    example's."""
    _deact = st.session_state.get("active_upload_id") or st.session_state.get("_upload_seen")
    if _deact is not None:
        st.session_state["deactivated_upload_id"] = _deact
    st.session_state["dataset"] = "example"
    st.session_state.pop("active_quarter", None)
    st.session_state.pop("quarter_view", None)
    st.session_state.pop("yoy_snapshot", None)
    st.session_state["chat_history"] = []
    st.session_state["offer_checks"] = []
    st.session_state["_last_check_keys"] = {}
    st.session_state.pop("_offer_log_baseline", None)
    st.session_state.pop("perf_pct_edits", None)
    st.session_state.pop("perf_edits_basis", None)
    # Going back to the example makes IT the last dataset seen, so the
    # next upload's 'What changed' block compares against the example.
    st.session_state["last_snapshot"] = _snap("the built-in company", EXAMPLE_M)
    st.session_state["prev_snapshot"] = None

# --- YEARS AND QUARTERS (cloud saving) ------------------------------------
# Melissa, Dec 11-12 2026: the rhythm is annual — saving is done once
# a year, and quarters are for viewing: "the app needs to be able to
# decipher quarters basically." Saved years live in plain cloud
# storage someone can find: a Google Drive folder named
# "Pay Equity — Saved Years", shared with the people invited to the
# app, so the CFO can open Drive and see each saved year sitting
# there as a plain file. The app reaches that folder through the
# Drive API with an OAuth refresh token granted for the full Drive
# scope (https://www.googleapis.com/auth/drive — the narrower
# drive.file scope cannot see a folder Melissa created herself).
# The client id, client secret, refresh token and folder id come
# only from Streamlit secrets (drive_client_id, drive_client_secret,
# drive_refresh_token, drive_folder_id); they are never written into
# the code, never logged and never shown. With any of them missing,
# saving is simply not set up and the app runs exactly as before.
# Each saved year is two files in that folder: <year>.csv (the staff
# list, Quarter column included when the file carries one) and
# <year>.json (the saved date and headline figures, so a year can be
# lined up against the year before without loading both files).
# Quarters are deciphered from the staff list's own Quarter column —
# never saved separately. (A YYYY-Qn entry saved by an older build
# still lists and loads.) There is no delete in the app: a saved
# year stays saved; saving over a year asks first.
_YEAR_NAME_OK = re.compile(r"^\d{4}$")
_DRIVE_FOLDER_NAME = "Pay Equity \u2014 Saved Years"
_SAVED_FILE_OK = re.compile(r"^(\d{4}(?:-Q[1-4])?)\.(csv|json)$")

def _quarter_year(name):
    """(year, quarter) for a name like 2026-Q1, else None."""
    m = re.match(r"^(\d{4})-Q([1-4])$", str(name))
    return (int(m.group(1)), int(m.group(2))) if m else None

def _saved_name_parts(name):
    """(year, quarter-or-None) for a saved name: 2026 is the year,
    2026-Q1 a quarter saved by an older build; else None."""
    if _YEAR_NAME_OK.match(str(name)):
        return (int(name), None)
    return _quarter_year(name)

def _quarter_sort_key(name):
    parts = _saved_name_parts(name)
    if parts is None:
        return (1, 0, 0, str(name))
    # Within a year the annual entry comes first, then its quarters.
    return (0, parts[0], 0 if parts[1] is None else parts[1], "")

class _QuarterStoreError(Exception):
    """The saved years could not be reached — shown as one plain
    sentence, never as an error box, and the app carries on."""

def _drive_config():
    """The Drive settings from Streamlit secrets, or None when
    saving has not been set up (any one of them missing)."""
    keys = ("drive_client_id", "drive_client_secret",
            "drive_refresh_token", "drive_folder_id")
    try:
        cfg = {k: st.secrets.get(k) for k in keys}
    except Exception:
        return None
    if not all(cfg.values()):
        return None
    return {k: str(v) for k, v in cfg.items()}

def _drive_access_token(cfg):
    """A short-lived Drive access token, refreshed from the stored
    refresh token and kept for the visit until it is about to run
    out. The tokens themselves are never shown or logged."""
    cached = st.session_state.get("_drive_token")
    if cached and cached[1] > time.time() + 60:
        return cached[0]
    data = urllib.parse.urlencode({
        "client_id": cfg["drive_client_id"],
        "client_secret": cfg["drive_client_secret"],
        "refresh_token": cfg["drive_refresh_token"],
        "grant_type": "refresh_token",
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token", data=data, method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8") or "{}")
    except Exception:
        raise _QuarterStoreError("unreachable")
    token = body.get("access_token")
    if not token:
        raise _QuarterStoreError("unreachable")
    st.session_state["_drive_token"] = (
        token, time.time() + float(body.get("expires_in") or 3600))
    return token

def _drive_call(method, url, data=None, content_type=None):
    """One Drive API call. Returns (status, raw body bytes). A
    missing file comes back as 404 for the caller to read plainly;
    anything else that goes wrong raises _QuarterStoreError."""
    cfg = _drive_config()
    if cfg is None:
        raise _QuarterStoreError("not set up")
    headers = {"Authorization": f"Bearer {_drive_access_token(cfg)}"}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, method=method,
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return 404, b""
        raise _QuarterStoreError(str(e.code))
    except Exception:
        raise _QuarterStoreError("unreachable")

def _drive_list_files():
    """Every file sitting in the saved-years folder: [{id, name,
    mimeType}]. Other files someone keeps in the folder are listed
    here and ignored by the caller."""
    cfg = _drive_config()
    if cfg is None:
        raise _QuarterStoreError("not set up")
    files = []
    page_token = None
    while True:
        params = {"q": f"'{cfg['drive_folder_id']}' in parents "
                       "and trashed = false",
                  "fields": "nextPageToken,files(id,name,mimeType)",
                  "pageSize": "1000"}
        if page_token:
            params["pageToken"] = page_token
        status, body = _drive_call(
            "GET", "https://www.googleapis.com/drive/v3/files?"
            + urllib.parse.urlencode(params))
        if status == 404:
            raise _QuarterStoreError("folder missing")
        parsed = json.loads(body.decode("utf-8") or "{}")
        files.extend(parsed.get("files") or [])
        page_token = parsed.get("nextPageToken")
        if not page_token:
            return files

def _drive_find_file(name, files=None):
    """The Drive file id for a name in the folder, or None."""
    for entry in (files if files is not None else _drive_list_files()):
        if entry.get("name") == name:
            return entry.get("id")
    return None

def _drive_read_file(name, file_id=None):
    """A stored file's text, or None when it is not there."""
    fid = file_id or _drive_find_file(name)
    if not fid:
        return None
    status, body = _drive_call(
        "GET", "https://www.googleapis.com/drive/v3/files/"
        + urllib.parse.quote(str(fid), safe="") + "?alt=media")
    if status == 404:
        return None
    return body.decode("utf-8")

def _drive_write_file(name, text, mime_type):
    """Create or replace one file in the saved-years folder, under
    its plain name (2026.csv), so it is easy to find in Drive.
    Returns the file's Drive id."""
    cfg = _drive_config()
    if cfg is None:
        raise _QuarterStoreError("not set up")
    existing = _drive_find_file(name)
    if existing:
        status, body = _drive_call(
            "PATCH", "https://www.googleapis.com/upload/drive/v3/files/"
            + urllib.parse.quote(str(existing), safe="")
            + "?uploadType=media",
            data=text.encode("utf-8"), content_type=mime_type)
    else:
        boundary = "pay-equity-" + uuid.uuid4().hex
        metadata = json.dumps({"name": name,
                               "parents": [cfg["drive_folder_id"]],
                               "mimeType": mime_type})
        payload = (f"--{boundary}\r\n"
                   "Content-Type: application/json; charset=UTF-8\r\n\r\n"
                   f"{metadata}\r\n"
                   f"--{boundary}\r\n"
                   f"Content-Type: {mime_type}\r\n\r\n").encode("utf-8") \
            + text.encode("utf-8") \
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        status, body = _drive_call(
            "POST", "https://www.googleapis.com/upload/drive/v3/files"
            "?uploadType=multipart", data=payload,
            content_type=f"multipart/related; boundary={boundary}")
    try:
        return json.loads(body.decode("utf-8") or "{}").get("id") or existing
    except Exception:
        return existing

def _list_saved_quarters():
    """Every saved year (and any quarter an older build saved),
    oldest first, the annual entry before its quarters: [{name,
    saved, headlines}] — headlines from the JSON sidecar, or None
    when saved without one. Cached for the visit; saving clears the
    cache so the list re-reads."""
    cached = st.session_state.get("_quarters_cache")
    if cached is not None:
        return cached
    files = _drive_list_files()
    file_ids = {}
    quarters = {}
    for entry in files:
        m = _SAVED_FILE_OK.match(entry.get("name") or "")
        if not m:
            continue
        name, kind = m.group(1), m.group(2)
        file_ids[entry["name"]] = entry.get("id")
        q = quarters.setdefault(name, {"name": name, "saved": None,
                                       "headlines": None})
        if kind == "json":
            try:
                sidecar = json.loads(
                    _drive_read_file(entry["name"], entry.get("id")) or "{}")
                q["saved"] = sidecar.get("saved")
                q["headlines"] = sidecar.get("headlines")
            except Exception:
                pass
    out = [quarters[k] for k in sorted(quarters, key=_quarter_sort_key)]
    st.session_state["_drive_file_ids"] = file_ids
    st.session_state["_quarters_cache"] = out
    return out

def _quarter_headlines(m):
    return {"people": int(m["headcount"]),
            "starting_gap_pct": float(m["raw_gap_pct"]),
            "leftover_gap_pct": float(m["adjusted_gap_pct"]),
            "flagged_groups": int(len(m["triage"])),
            "fix_cost": float(m["cost_to_fix"])}

def _save_year(name):
    """Save the whole file on screen as the year `name` — saving is
    once a year, and the whole year is kept whichever quarter is on
    screen. The staff list goes as CSV with its Quarter column when
    the file carries one, plus the sidecar with today's date and the
    headline figures worked out at save time."""
    _full = st.session_state["upload_bundle"]["full_df"]
    _out = example_staff_list(_full)
    if _quarters_in(_full):
        _out["Quarter"] = ["" if pd.isna(q) else f"Q{int(q)}"
                           for q in _full["quarter"]]
    sidecar = {"name": name, "saved": datetime.now().strftime("%Y-%m-%d"),
               "headlines": _quarter_headlines(compute_metrics(_full))}
    _csv_id = _drive_write_file(f"{name}.csv", _out.to_csv(index=False),
                                "text/csv")
    _json_id = _drive_write_file(f"{name}.json",
                                 json.dumps(sidecar, indent=2),
                                 "application/json")
    _file_ids = st.session_state.setdefault("_drive_file_ids", {})
    _file_ids[f"{name}.csv"] = _csv_id
    _file_ids[f"{name}.json"] = _json_id
    # The saved-years list is cached for the visit; update that cache
    # in place so the rerun after saving does not re-read Drive.
    _cached_list = st.session_state.get("_quarters_cache")
    if _cached_list is not None:
        _entry = {"name": name, "saved": sidecar["saved"],
                  "headlines": sidecar["headlines"]}
        _cached_list[:] = [q for q in _cached_list if q["name"] != name]
        _cached_list.append(_entry)
        _cached_list.sort(key=lambda q: _quarter_sort_key(q["name"]))

def _load_saved(name, quarters):
    """Make a saved year (or a quarter an older build saved) the
    working dataset, exactly like an upload: every page recalculates
    from it, the view starts at the whole year, and the chat, the
    working record and any hand-edited raise percentages start fresh.
    The what-changed comparison lines a saved year up against the
    saved year before it, and a saved quarter against the saved
    quarter before it (crossing the year boundary), from the saved
    headline figures."""
    csv_text = _drive_read_file(
        f"{name}.csv",
        (st.session_state.get("_drive_file_ids") or {}).get(f"{name}.csv"))
    if csv_text is None:
        raise _QuarterStoreError("missing")
    prepared, err = prepare_staff_list(pd.read_csv(io.StringIO(csv_text)))
    if err:
        raise _QuarterStoreError("unreadable")
    parts = _saved_name_parts(name)
    _label = f"Saved year {name}" if parts and parts[1] is None else f"Saved quarter {name}"
    bundle = _bundle_for(prepared, _label)
    st.session_state["upload_bundle"] = bundle
    st.session_state["dataset"] = "upload"
    st.session_state["active_upload_id"] = ("saved", name)
    _reset_bundle_cache(("saved", name), bundle)
    st.session_state["active_quarter"] = name
    st.session_state.pop("quarter_view", None)
    st.session_state.pop("deactivated_upload_id", None)
    st.session_state.pop("upload_error", None)
    def _sidecar_snap(q):
        h = q.get("headlines") if q else None
        if not h:
            return None
        return {"name": q["name"], "raw": float(h["starting_gap_pct"]),
                "adjusted": float(h["leftover_gap_pct"]),
                "flagged": int(h["flagged_groups"]),
                "fix": float(h["fix_cost"])}
    # Like lines up against like: year against the year before it,
    # quarter against the quarter before it.
    _like = [q for q in quarters
             if _saved_name_parts(q["name"])
             and (_saved_name_parts(q["name"])[1] is None) == (parts[1] is None)]
    _names = [q["name"] for q in _like]
    prev = None
    if name in _names and _names.index(name) > 0:
        prev = _sidecar_snap(_like[_names.index(name) - 1])
    st.session_state["prev_snapshot"] = prev
    bundle["prev_snapshot"] = prev
    # Same quarter last year (2026-Q1 against 2025-Q1), for a saved
    # quarter when that quarter is saved too; otherwise nothing.
    yoy = None
    if parts and parts[1] is not None:
        last_year = f"{parts[0] - 1}-Q{parts[1]}"
        yoy = _sidecar_snap(next((q for q in quarters
                                  if q["name"] == last_year), None))
    st.session_state["yoy_snapshot"] = yoy
    bundle["yoy_snapshot"] = yoy
    st.session_state["last_snapshot"] = _snap(_label, bundle["M"])
    _clear_dataset_leftovers()

def _annual_overview(year, year_quarters):
    """One year looked at as a whole: each saved quarter's headline
    figures in quarter order, then the change from the first saved
    quarter of the year to the last. Read from the saved headline
    figures only — it never replaces the staff list on screen;
    pulling a quarter up from the dropdown is still how a quarter is loaded."""
    st.markdown(f"**{year} as a whole**")
    def _move(a, b):
        d = b - a
        if abs(d) < 0.05:
            return "unchanged"
        return f"{'down' if d < 0 else 'up'} {abs(d):.1f} points"
    _with_figures = []
    for q in year_quarters:
        h = q.get("headlines")
        if not h:
            st.markdown(f"- **{q['name']}** — the headline figures were not stored with this quarter; pull the quarter itself up from the dropdown to look at it.")
            continue
        _with_figures.append(q)
        st.markdown(f"- **{q['name']}** — {int(h['people']):,} people; starting gap {float(h['starting_gap_pct']):.1f}%; gap left after fair reasons {float(h['leftover_gap_pct']):.1f}%; flagged groups (leftover gap 5% or bigger): {int(h['flagged_groups'])}; cost to fix {fmt(float(h['fix_cost']))}.")
    if len(_with_figures) > 1:
        _first, _last = _with_figures[0], _with_figures[-1]
        _a, _b = _first["headlines"], _last["headlines"]
        st.write(f"**Change across {year}, {_first['name']} to {_last['name']}:** starting gap {float(_a['starting_gap_pct']):.1f}% → {float(_b['starting_gap_pct']):.1f}% ({_move(float(_a['starting_gap_pct']), float(_b['starting_gap_pct']))}); gap left after fair reasons {float(_a['leftover_gap_pct']):.1f}% → {float(_b['leftover_gap_pct']):.1f}% ({_move(float(_a['leftover_gap_pct']), float(_b['leftover_gap_pct']))}); flagged groups {int(_a['flagged_groups'])} → {int(_b['flagged_groups'])}; cost to fix {fmt(float(_a['fix_cost']))} → {fmt(float(_b['fix_cost']))}.")

def _on_saved_year_pick():
    """The saved-year dropdown's on-change: picking a year pulls it
    up as the working dataset (Melissa, Dec 12 — upload 2026, then
    drop down and pull 2024 up). Picking a year 'as a whole' shows
    that year's saved quarters together without replacing the staff
    list on screen; picking the neutral first option loads nothing."""
    pick = st.session_state.get("saved_year_pick") or ""
    if not pick:
        st.session_state.pop("annual_year", None)
        return
    if pick.startswith("annual:"):
        try:
            st.session_state["annual_year"] = int(pick.split(":", 1)[1])
        except ValueError:
            pass
        # Remember what was on screen when the overview was picked,
        # so a different file taking over clears it (see the section).
        st.session_state["_annual_pick_basis"] = (
            st.session_state.get("dataset"),
            st.session_state.get("active_upload_id"),
            st.session_state.get("active_quarter"))
        return
    quarters = st.session_state.get("_quarters_cache") or []
    try:
        _load_saved(pick, quarters)
    except _QuarterStoreError:
        st.session_state["_saved_year_load_error"] = (
            "That could not be loaded just now — the app still works "
            "from the file on screen. Try again in a few minutes.")
        st.session_state["saved_year_pick"] = \
            st.session_state.get("active_quarter") or ""
    else:
        st.session_state.pop("annual_year", None)

def _save_file_control():
    """The ONE save control — the Year dropdown (pick the year to
    save as; Melissa, Dec 12) and the 'Save this
    file' button, with the saved confirmation — directly below the
    staff-list upload box on Page 1, right where the file was
    dropped in (Melissa, Dec 12), before the employer-costs
    percentage input. Saving is annual, offered only for a file
    the visitor brought — never the built-in company — and only
    ever on the save click; the whole year file is kept, whichever
    quarter is on screen. Nothing is saved on its own. With no
    uploaded file active, no save control shows, as before."""
    if not (_upload_is_active()
            and st.session_state.get("dataset") == "upload"):
        return
    if _drive_config() is None:
        return
    try:
        quarters = _list_saved_quarters()
    except _QuarterStoreError:
        # Said once, here under the upload; the Years and quarters
        # section below sees the flag and does not repeat it.
        st.session_state["_saved_years_unreachable_shown"] = True
        st.write("The saved years and quarters could not be reached just now — the app still works from the file on screen. Try again in a few minutes.")
        return
    if st.session_state.get("quarter_view"):
        st.write("Saving keeps the whole year file, whichever quarter is on screen.")
    # The year to save as is picked from a dropdown, not typed
    # (Melissa, Dec 12): a range around the current year, current
    # year preselected, plus any already-saved years even when
    # they fall outside the range.
    _now_year = datetime.now().year
    _year_options = {str(y) for y in range(_now_year - 3, _now_year + 4)}
    for q in quarters:
        _parts = _saved_name_parts(q["name"])
        if _parts:
            _year_options.add(str(_parts[0]))
    _year_options = sorted(_year_options)
    if st.session_state.get("quarter_name") not in _year_options:
        st.session_state["quarter_name"] = str(_now_year)
    st.selectbox("Year — save this file as", _year_options,
                 key="quarter_name",
                 help="The year this staff list belongs to. Saving is once a year, and the saved year is kept in the Google Drive folder \u201cPay Equity \u2014 Saved Years\u201d for everyone invited to open.")
    _name = str(st.session_state.get("quarter_name") or "").strip()
    _existing = {q["name"] for q in quarters}
    _saved_msg = st.session_state.get("_quarter_saved_msg")
    def _file_saved_badge(col):
        # Green "File saved" pill right next to the save button
        # (Melissa, Dec 12). Dark green on white text passes contrast.
        if _saved_msg:
            col.markdown(
                '<span style="display:inline-block; background:#146c2e; '
                'color:#ffffff; font-weight:700; padding:8px 16px; '
                'border-radius:8px; margin-top:2px;">File saved</span>',
                unsafe_allow_html=True)
    if st.session_state.get("_quarter_replace_confirm") == _name and _name:
        st.write(f"**{_name} is already saved. Saving again replaces the staff list and figures stored under that year.**")
        _save_cols = st.columns([1, 3])
        _file_saved_badge(_save_cols[1])
        if _saved_msg:
            st.write(_saved_msg)
        if _save_cols[0].button(f"Yes, replace {_name}", key="quarter_replace_btn"):
            try:
                _save_year(_name)
            except _QuarterStoreError:
                st.write("That could not be saved just now — nothing was changed. Try again in a few minutes.")
            else:
                st.session_state.pop("_quarter_replace_confirm", None)
                st.session_state["_quarter_saved_msg"] = f"**Saved. {_name} now holds the file on screen, in the Google Drive folder \u201cPay Equity \u2014 Saved Years\u201d.**"
                st.rerun()
    else:
        _save_cols = st.columns([1, 3])
        _file_saved_badge(_save_cols[1])
        _save_clicked = _save_cols[0].button("Save this file", key="quarter_save_btn")
        if _saved_msg:
            st.write(_saved_msg)
        if _save_clicked:
            if not _YEAR_NAME_OK.match(_name):
                st.write("That name cannot be used — saving is by year, like 2026. Quarters are read from the file's Quarter column. Nothing was saved.")
            elif _name in _existing:
                st.session_state["_quarter_replace_confirm"] = _name
                st.rerun()
            else:
                try:
                    _save_year(_name)
                except _QuarterStoreError:
                    st.write("That could not be saved just now — nothing was changed. Try again in a few minutes.")
                else:
                    st.session_state["_quarter_saved_msg"] = f"**Saved as {_name}, in the Google Drive folder \u201cPay Equity \u2014 Saved Years\u201d. Pull it up from the dropdown under Years and quarters below whenever you want it.**"
                    st.rerun()

def _years_quarters_section():
    """Page 1's Years and quarters section, inside 'Put your numbers
    in'. Order (Melissa, Dec 11-12): the heading and how it works,
    then the saved-year dropdown that pulls a year up. The ONE save
    control is NOT here: the Year dropdown and 'Save this file' button
    sit directly below the upload box, above this section (see
    _save_file_control). The quarter picker is NOT here either:
    it sits with the numbers it changes, immediately above the
    Your-numbers panel (see _quarter_picker). Saving is annual,
    offered only for a file the visitor brought — never the
    built-in company — and only ever on the save click; the whole
    year file is kept, whichever quarter is on screen. Nothing is
    saved on its own. Saved years sit in the Google Drive folder
    named in the how-it-works line, where anyone invited can find
    them."""
    st.markdown("#### Years and quarters")
    st.write("Look at results by year or by quarter. The app reads the quarter from the staff list itself — a Quarter column saying Q1, Q2, Q3 or Q4 beside each person. Save once a year — the Year dropdown and the Save this file button sit right under the upload box above — and that year is kept in the Google Drive folder \u201cPay Equity \u2014 Saved Years\u201d, ready for everyone invited to open. Pull a saved year up from the dropdown below and every page works from it.")
    if _drive_config() is None:
        st.write("Saving years is not set up yet — each file works for this visit only.")
        return
    try:
        quarters = _list_saved_quarters()
    except _QuarterStoreError:
        if not st.session_state.pop("_saved_years_unreachable_shown", None):
            st.write("The saved years and quarters could not be reached just now — the app still works from the file on screen. Try again in a few minutes.")
        return
    if st.session_state.get("_saved_year_load_error"):
        st.write(st.session_state.pop("_saved_year_load_error"))
    if not quarters:
        return
    # The dropdown: saved years newest first — within a year the
    # annual entry first, then any quarters an older build saved,
    # then that year as a whole. The neutral first option loads
    # nothing.
    _options = [""]
    _labels = {"": "Pick a saved year"}
    _years = {}
    for q in quarters:
        parts = _saved_name_parts(q["name"])
        _years.setdefault(parts[0] if parts else None, []).append(q)
    for year in sorted((y for y in _years if y is not None), reverse=True) + \
            ([None] if None in _years else []):
        _entries = sorted(_years[year],
                          key=lambda q: _quarter_sort_key(q["name"]))
        for q in _entries:
            parts = _saved_name_parts(q["name"])
            _what = f"{year} — the year" if parts and parts[1] is None else q["name"]
            _options.append(q["name"])
            _labels[q["name"]] = _what + \
                (f", saved {q['saved']}" if q.get("saved") else "")
        # The whole year together, from the saved headline figures,
        # when quarters of that year were saved by an older build.
        if year is not None and any(
                _saved_name_parts(q["name"])
                and _saved_name_parts(q["name"])[1] is not None
                for q in _entries):
            _options.append(f"annual:{year}")
            _labels[f"annual:{year}"] = f"{year} as a whole"
    # Keep the dropdown honest: it names the saved year on screen,
    # so once a different file takes over it goes back to neutral —
    # and picking that year again pulls it up again.
    _pick = st.session_state.get("saved_year_pick") or ""
    _basis = (st.session_state.get("dataset"),
              st.session_state.get("active_upload_id"),
              st.session_state.get("active_quarter"))
    if _pick not in _options or (
            _pick and not _pick.startswith("annual:")
            and _pick != st.session_state.get("active_quarter")) or (
            _pick.startswith("annual:")
            and st.session_state.get("_annual_pick_basis") != _basis):
        st.session_state["saved_year_pick"] = ""
        if _pick.startswith("annual:"):
            st.session_state.pop("annual_year", None)
    st.markdown("***Pull up a saved year from the dropdown — every page works itself out from that year's staff list.***")
    st.selectbox("Saved year — pick one to pull it up", _options,
                 key="saved_year_pick",
                 format_func=lambda v: _labels.get(v, v),
                 on_change=_on_saved_year_pick)
    _annual = st.session_state.get("annual_year")
    if _annual is not None:
        _year_quarters = [q for q in quarters
                          if _saved_name_parts(q["name"])
                          and _saved_name_parts(q["name"])[0] == _annual
                          and _saved_name_parts(q["name"])[1] is not None]
        if _year_quarters:
            _annual_overview(_annual, _year_quarters)

def _quarter_picker():
    """The Whole year / Q1-Q4 picker, immediately above the
    Your-numbers panel — with the numbers it changes, not separated
    from them by the save controls (Melissa, Dec 11). Quarters are
    deciphered from the file on screen; only quarters actually
    present are offered. Buttons switch through a callback, so one
    click is one run of the page."""
    _present = []
    if _upload_is_active():
        _present = _quarters_in(st.session_state["upload_bundle"]["full_df"])
    if not _present:
        st.write("Quarters appear when the staff list carries a Quarter column — then each quarter can be looked at on its own, and the whole year together as well.")
        return
    st.markdown("***Look at the whole year, or pick a quarter — every page works itself out from the people in that quarter.***")
    _view = st.session_state.get("quarter_view")
    _cols = st.columns(len(_present) + 1)
    _on_screen = ('<span style="display:inline-block; background:#14497e; '
                  'color:#ffffff; font-weight:700; padding:8px 14px; '
                  'border-radius:8px;">{}</span>')
    if _view is None:
        _cols[0].markdown(_on_screen.format("Whole year — on screen now"),
                          unsafe_allow_html=True)
    else:
        _cols[0].button("Whole year", key="quarter_view_whole",
                        on_click=_set_quarter_view, args=(None,))
    for _i, _q in enumerate(_present):
        if _view == _q:
            _cols[_i + 1].markdown(_on_screen.format(f"Q{_q} — on screen now"),
                                   unsafe_allow_html=True)
        else:
            _cols[_i + 1].button(f"Q{_q}", key=f"quarter_view_{_q}",
                                  on_click=_set_quarter_view, args=(_q,))

def _upload_is_active():
    """True only while an uploaded staff list is the ACTIVE working
    dataset — the very state the back-to-example fix maintains:
    dataset is 'upload', a bundle is loaded, and the active file is
    not the one deactivated by 'Back to the built-in example'. Read
    fresh from the session at render time, never from a snapshot
    taken earlier in the run, so anything gated on it — the
    Your-numbers panel above all — appears and disappears with the
    dataset actually in charge: the moment the visitor goes back to
    the built-in example, the panel is gone, whether or not the file
    is still sitting in the upload box."""
    if st.session_state.get("dataset") != "upload":
        return False
    if "upload_bundle" not in st.session_state:
        return False
    _active = st.session_state.get("active_upload_id")
    if _active is None:
        return False
    return _active != st.session_state.get("deactivated_upload_id")

def _dataset_banner():
    """While an uploaded staff list is the working dataset, every page
    carries the way back to the built-in example at the top. There is
    no banner naming the file: the Your-numbers panel on the Overview
    page is where the loaded file's figures are shown."""
    if not DATA_SOURCE_NAME:
        return
    st.button("Back to the built-in company", key="back_to_example_btn", on_click=_back_to_example)


def _ctx_rewrite(text):
    """Chat answers are written for the company on screen. While a
    visitor's own file is the working dataset, the same answers are
    re-pointed at that file — the figures already come from the file's
    own workings; this only fixes whose company the words name."""
    if not DATA_SOURCE_NAME:
        return text
    return (text.replace("In this company,", f"In your file ({DATA_SOURCE_NAME}),")
                .replace("of this company's flagged groups", "of your file's flagged groups"))

# Stated demo assumptions, shown openly wherever they are used:
SHARE_PRICE = 25.0        # stated share price, used only to turn stock dollars into shares (Money View page)
POOL_SHARES = 2_000_000   # shares set aside for employee stock awards (Money View page)
LEAVE_SHARE = 0.20        # assumed share of compression-risk staff who would leave within a year (Overview page)
REPLACE_SHARE = 0.50      # assumed cost of replacing someone who leaves: 50% of their yearly pay (Overview page)
DO_NOTHING_COST = M["compression_risk_n"] * LEAVE_SHARE * M["compression_mean_base"] * REPLACE_SHARE

def _stock_years():
    """How many years the stock pool lasts at the current pace — or None
    when the staff list holds no stock awards at all (a file with no
    Level 6+ staff, or a one-person file, has none), so every page that
    quotes the figure words that case instead of dividing by zero."""
    _per_year = M["stock_yearly_dollars"] / SHARE_PRICE
    return (POOL_SHARES / _per_year) if _per_year > 0 else None

def raise_split(pct=3.0):
    """The raise pot at a budget of pct% of all base pay, shared out in the
    app's set order — computed in this ONE place and used by every page and
    answer that quotes the pot or what is left of it (the Yearly Pay Raises
    page's hero and its budget slider, the Money View 'Paying for the fix'
    block, and the chat's raise-budget answer).

    The pot is rounded to whole dollars FIRST, and the must-fix money then
    comes out of that rounded pot. Working the remainder out from the
    unrounded pot instead put two pages $1 apart: $4,787,662 left on the
    Yearly Pay Raises page against $4,787,663 on the Money View page.

    Returns (pot, used_below_range, used_fix_groups, left_for_raises)."""
    pool = round(M["total_base"] * pct / 100)
    used1 = min(pool, M["cost_below_min"])
    used2 = min(max(pool - used1, 0), M["cost_adjust_groups"])
    left = max(pool - used1 - used2, 0)
    return pool, used1, used2, left

def _all_title_options():
    """Every job title in the architecture, as picker entries:
    (label, family, numeric level, step). The label reads
    'Title \u2014 Family, Level 5A' \u2014 the way the pickers on the
    Jobs, Offer and Compare pages show it."""
    out = []
    for r in arch.itertuples():
        core = r.title_example.split(" \u2014 ")[0]
        out.append((f"{core} \u2014 {r.family}, Level {r.step}", r.family, int(r.level), r.step))
    return out


def _current_merit_pct():
    """The raise-budget percentage the reader last set — the single
    source every quote of the pot reads. The slider's own widget
    state ('merit_pct') is the freshest copy while it exists, so it
    wins; but Streamlit drops a widget's state once the widget
    leaves the screen, so the Raises page also mirrors the value
    into the plain session key 'merit_pct_live' (see page_merit),
    which survives navigation. Without the mirror, anything reading
    the pot away from that page — the chat's person-raise answer,
    the Export raise list — fell back to a stale 3% default after
    the reader had moved the slider and moved on, and page and
    chat disagreed."""
    for _k in ("merit_pct", "merit_pct_live"):
        _v = st.session_state.get(_k)
        if _v is not None:
            return float(_v)
    return 3.0

def _merit_picture(pct):
    """The raise-budget picture at one budget percentage, worked out
    the same way everywhere it is shown \u2014 the Merit page's top and
    lower sections, the Money View budget comparison, and the chat:
    the pot, how much of the fix it funds in the written-down order,
    what is left for raises for strong work, and the leftover gap
    after the planned raises are applied."""
    pool, used1, used2, left = raise_split(pct)
    below_s, adjust_s = fix_components(df, M)
    need1, need2 = M["cost_below_min"], M["cost_adjust_groups"]
    s1 = (used1 / need1) if need1 else 0.0
    s2 = (used2 / need2) if need2 else 0.0
    planned = (below_s.reindex(df.employee_id).fillna(0).values * s1
               + adjust_s.reindex(df.employee_id).fillna(0).values * s2)
    _perf = _performance_assignment(pct)
    if len(_perf):
        planned = planned + _perf.dollars.reindex(df.employee_id).fillna(0).values
    gap_after = gap_summary(df.assign(base_salary=df.base_salary.values + planned))["adjusted_gap_pct"]
    return {"pool": pool, "used1": used1, "used2": used2, "left": left,
            "fix_funded": used1 + used2, "gap_after": gap_after}


# How the performance share of the pot could be shared out, person by
# person, by rating: a stronger rating carries a bigger weight. The
# weights are scaled so the performance money is spent exactly — at
# the default 3% pot that reads about 3.0% of pay for the top rating
# and about 0.6% for the lowest. A percentage changed by hand in the
# team view (session state 'perf_pct_edits', keyed by employee id,
# with 'perf_edits_basis' naming the budget % it was made at) wins
# over the rating-based figure until reset, a dataset switch, or the
# budget slider moves — moving the slider re-bases the percentages,
# so edits made at another budget are not carried over.
PERF_RATING_WEIGHTS = {1: 0.35, 2: 0.60, 3: 1.00, 4: 1.35, 5: 1.65}

def _performance_assignment(pct):
    """Each person's performance raise at one budget: a DataFrame
    indexed by employee_id with rating, pct (percent of base pay)
    and dollars. Empty when the file carries no performance ratings
    — then the performance money stays unassigned. The rating-based
    percentages spend the performance share of the pot exactly;
    hand-changed percentages move the assigned total away from that
    share (the page shows assigned / left / over), never the pot."""
    _pool, _u1, _u2, _left = raise_split(pct)
    if not df.attrs.get("performance_in_file", True):
        return pd.DataFrame(columns=["rating", "pct", "dollars", "edited"])
    _rating = pd.to_numeric(df.performance, errors="coerce")
    _weights = _rating.map(PERF_RATING_WEIGHTS).fillna(0.0)
    _base = df.base_salary.astype(float)
    _denom = float((_base * _weights).sum())
    _scale = (_left / _denom) if _denom > 0 else 0.0
    _pct = _weights * _scale * 100
    _edited = pd.Series(False, index=df.index)
    if st.session_state.get("perf_edits_basis") == float(pct):
        for _eid, _v in (st.session_state.get("perf_pct_edits") or {}).items():
            _hit = df.index[df.employee_id == _eid]
            if len(_hit):
                _pct.loc[_hit[0]] = min(15.0, max(0.0, float(_v)))
                _edited.loc[_hit[0]] = True
    out = pd.DataFrame({"rating": _rating, "pct": _pct,
                        "dollars": _base * _pct / 100, "edited": _edited})
    out.index = df.employee_id.values
    return out

def _raise_list_frame(pct):
    """The person-by-person raise list at one budget percentage, with
    the download's column names — computed the one way, from the same
    split _merit_picture uses: below-range fixes scaled by the share of
    that need the pot covers, then 'Fix the pay' group raises scaled
    the same way. The Export page serves this file (at the Merit page's
    current budget %, or the 3% default if that page was never visited);
    only people getting a raise are listed, biggest raise first."""
    _pool, _u1, _u2, _left = raise_split(pct)
    _n1, _n2 = M["cost_below_min"], M["cost_adjust_groups"]
    _below_s, _adjust_s = fix_components(df, M)
    _s1 = (_u1 / _n1) if _n1 else 0.0
    _s2 = (_u2 / _n2) if _n2 else 0.0
    _top = _below_s.reindex(df.employee_id).fillna(0).values * _s1
    _fix = _adjust_s.reindex(df.employee_id).fillna(0).values * _s2
    _perf = _performance_assignment(pct)
    if len(_perf):
        _perf_d = _perf.dollars.reindex(df.employee_id).fillna(0).values
        _perf_p = _perf.pct.reindex(df.employee_id).fillna(0).values
        _rating = _perf.rating.reindex(df.employee_id).values
    else:
        _perf_d = np.zeros(len(df)); _perf_p = np.zeros(len(df))
        _rating = np.full(len(df), np.nan)
    _planned = _top + _fix + _perf_d
    _alloc = pd.DataFrame({"Name": df.name.values, "Employee ID": df.employee_id.values,
                           "Kind of job": df.family.values, "Team": df.department.values,
                           "Level": df.level.values,
                           "Current pay": df.base_salary.values,
                           "Below-range top-up": np.round(_top, 2),
                           "Fair-pay fix": np.round(_fix, 2),
                           "Performance rating": _rating,
                           "Performance raise (%)": np.round(_perf_p, 2),
                           "Performance raise": np.round(_perf_d, 2),
                           "Planned raise": np.round(_planned, 2)})
    _alloc = _alloc[_alloc["Planned raise"] > 0].sort_values("Planned raise", ascending=False)
    _alloc["New pay"] = _alloc["Current pay"] + _alloc["Planned raise"]
    return _alloc


def _person_raise_parts(row, pct):
    """One person's raise build-up at one budget — the pieces the
    chat explains for a named person (item 17) and the worked example
    on the Yearly Pay Raises page shows (item 18), computed in this
    ONE place so the two always agree: where the pay sits in its
    range, the below-range top-up and the fair-pay fix, each scaled
    by the share of its need the pot covers at this budget, and the
    performance part, which the system never assigns to named
    people."""
    _pool, _u1, _u2, _left = raise_split(pct)
    _below_s, _adjust_s = fix_components(df, M)
    _s1 = (_u1 / M["cost_below_min"]) if M["cost_below_min"] else 0.0
    _s2 = (_u2 / M["cost_adjust_groups"]) if M["cost_adjust_groups"] else 0.0
    _top_need = float(_below_s.get(row.employee_id, 0.0))
    _fix_need = float(_adjust_s.get(row.employee_id, 0.0))
    _top = _top_need * _s1; _fix = _fix_need * _s2
    _perf = _performance_assignment(pct)
    if len(_perf) and row.employee_id in _perf.index:
        _pr = _perf.loc[row.employee_id]
        _perf_d, _perf_p = float(_pr.dollars), float(_pr.pct)
        _rating, _edited = _pr.rating, bool(_pr.edited)
    else:
        _perf_d = _perf_p = 0.0; _rating = None; _edited = False
    _mn, _mid, _mx = band_for(row.family, int(row.level), row.location)
    return {"pay": float(row.base_salary), "band_min": _mn, "band_mid": _mid, "band_max": _mx,
            "top_need": _top_need, "fix_need": _fix_need, "top": _top, "fix": _fix,
            "perf_dollars": _perf_d, "perf_pct": _perf_p, "rating": _rating,
            "perf_edited": _edited, "has_perf": _rating is not None,
            "s1": _s1, "s2": _s2, "left": _left, "total": _top + _fix + _perf_d}


def _person_raise_texts(row, pct):
    """The build-up's sentences, word for word the same in the chat's
    answer and in the worked example — from _person_raise_parts, so
    the figures can never differ either."""
    P = _person_raise_parts(row, pct)
    _pos = ("below the low end of their range" if P["pay"] < P["band_min"] else
            "above the top end of their range" if P["pay"] > P["band_max"] else "inside their range")
    position = (f"Their pay today is {fmt(P['pay'])}, which sits {_pos} — the range for their job is "
                f"{fmt(P['band_min'])}–{fmt(P['band_max'])} (middle {fmt(P['band_mid'])}).")
    top = (f"top-up to the low end of their range **{fmt(P['top'])}**"
           + (f" (the full top-up is {fmt(P['top_need'])}; at this budget the pot covers {P['s1']:.0%} of that need)" if P["s1"] < 0.999 else "")
           if P["top_need"] > 0 else
           "top-up to the low end **$0** — their pay is already at or above the low end of their range")
    fix = (f"fair-pay fix **{fmt(P['fix'])}** — their group ({row.family} at Level {int(row.level)}) is labeled 'Fix the pay' and they are on the fix list"
           + (f" (the full fix is {fmt(P['fix_need'])}; at this budget the pot covers {P['s2']:.0%} of that need)" if P["s2"] < 0.999 else "")
           if P["fix_need"] > 0 else
           "fair-pay fix **$0** — their group is not one of the 'Fix the pay' groups, so no fix raise is owed")
    if P["has_perf"]:
        perf = (f"Performance raise **{fmt(P['perf_dollars'])}** — their rating is {int(P['rating'])} of 5, "
                f"so {P['perf_pct']:.2f}% of pay"
                + (" (the percentage was changed by hand in the team view)" if P["perf_edited"] else "")
                + f". The system shares the performance money out by rating, person by person — "
                f"{fmt(P['left'])} of the pot is the performance share — and a person still approves "
                f"every raise before it is final.")
    else:
        perf = (f"The performance part is not assigned to named people by the system — this file carries no "
                f"performance ratings to base it on, so {fmt(P['left'])} of the pot is left for raises for "
                f"strong work, and a person decides who gets it, in your own merit cycle.")
    total = (f"**Total planned raise: {fmt(P['total'])}**, taking their pay to {fmt(P['pay'] + P['total'])}."
             if P["total"] > 0 else
             "**Total planned raise: $0** — every piece comes to zero, for the reasons above.")
    return {"position": position, "top": top, "fix": fix, "perf": perf, "total": total, "parts": P}


PAGE_LABELS = ["1. Overview", "2. Jobs, Levels & Career Paths",
               "3. Fair Pay & Open Pay Ranges", "4. Check a Job Offer", "5. Compare Pay & Look Ahead",
               "6. Yearly Pay Raises & the Budget", "7. Leader What-If Planner", "8. Money View for Finance",
               "9. If you have a question", "10. Export"]

def _go_to(label):
    """Nav-button callback: move the page selector's state to the target
    page. The scroll back to the very top is handled where the page change
    is detected (see SCROLL_TOP_JS at the foot of this file) — instantly,
    not as a glide."""
    st.session_state["page_nav"] = label

def nav_buttons(current_label):
    """The foot of every page: BOTH ways — '← Back' and 'Continue →' side
    by side (page 1 has no Back; the last page's Continue goes back to the
    start). Both buttons, like the page selector, work through the ONE
    page-state path (_go_to sets st.session_state['page_nav']), so every
    route to a page behaves the same way, and every page change lands
    instantly at the top of the new page."""
    idx = PAGE_LABELS.index(current_label)
    st.markdown("---")
    _c_prev, _c_next = st.columns(2)
    if idx > 0:
        _prev = PAGE_LABELS[idx - 1]
        _c_prev.button(f"\u2190 Back: {_prev.split('. ', 1)[1]}", key=f"prev_btn_{idx}",
                       on_click=_go_to, args=(_prev,), use_container_width=True)
    if idx < len(PAGE_LABELS) - 1:
        _next = PAGE_LABELS[idx + 1]
        _c_next.button(f"Continue: {_next.split('. ', 1)[1]} \u2192", key=f"next_btn_{idx}",
                       on_click=_go_to, args=(_next,), use_container_width=True)
    else:
        _c_next.button("Continue: Overview \u2192", key=f"next_btn_{idx}",
                       on_click=_go_to, args=(PAGE_LABELS[0],), use_container_width=True)

def next_button(current_label):
    """Backwards-compatible alias — every page now ends with nav_buttons."""
    nav_buttons(current_label)

def _html_bold(text):
    """Turn **bold** markdown markers into <strong> tags. Text placed
    inside a raw-HTML box is never markdown-parsed, so without this the
    markers would show literally in the box."""
    import re as _re
    return _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)

def bands_box():
    """How the pay bands were built — and where they came from. Shown ONLY
    at the top of the Jobs page — the bands live in exactly one place in
    the app, so the first question a leader asks about them is answered
    there and nowhere else needs to repeat it. The box states ONLY the
    canonical facts of the formula, plainly: a live rendering carried
    derived figures of its own (a step count across ladders, a percentage
    above the middle, a starting middle that matched no job family), and
    derived numbers in the box read as facts — so there are none here now,
    only the formula itself and two worked examples of its starting
    middles, taken from the engine (Operations $42,000 x its 1.00 family
    factor; Engineering & Tech $52,500 = $42,000 x 1.25). The box is raw
    HTML, so its content is written as HTML too — markdown markers inside
    a raw-HTML block are never parsed and would show literally."""
    st.markdown(
     '<div class="bands-box">'
     "<h4>How the pay bands were built — and where they came from</h4>"
     "<ul>"
     "<li><strong>Each kind of job has its own starting middle pay at Level 1</strong> — the starting middle differs by kind of job, because the outside market pays differently for different work. Operations starts at <strong>$42,000</strong>; Engineering &amp; Tech starts at <strong>$52,500</strong>.</li>"
     "<li><strong>The middle pay grows by \u00d71.27 for each level up</strong> — the same rise on every ladder.</li>"
     "<li><strong>Then the middle is adjusted for the location</strong> — New York is \u00d71.25, because pay there has to stretch further.</li>"
     "<li><strong>The range is the middle \u221215% to +15%</strong> — the low end is 85% of the middle and the top end is 115%, the same rule for every job.</li>"
     "<li><strong>Every ladder has 9 levels:</strong> Levels 1\u20134, then 5A and 5B (the two Director levels, sharing one range), then Levels 6\u20138.</li>"
     "<li><strong>Honest note:</strong> these bands were built by that formula — they were not bought from a salary survey, and they do not come from one. In use, the starting middles are set from survey data and this same shape is kept.</li>"
     "</ul>"
     "</div>", unsafe_allow_html=True)

def near_flag_groups():
    """Gender groups (same kind of job, same level, at least 8 women and 8
    men — the same rule as the flag check) whose pay gap sits between 4%
    and 5%: just under the 5% flag line, so they are the ones to watch.
    Returns a list of (family, level, gap %) sorted biggest gap first."""
    # Worked out once per dataset view and kept for the visit: the
    # cells depend only on the rows on screen, and recomputing them
    # on every rerun made quarter switches feel slow.
    _cache_key = ("near", st.session_state.get("active_upload_id")
                  if DATA_SOURCE_NAME else "example",
                  st.session_state.get("quarter_view"), len(df))
    _cells_cache = st.session_state.setdefault("_flag_cells_cache", {})
    if _cache_key in _cells_cache:
        return _cells_cache[_cache_key]
    rows = []
    for (fam, lv), g in df.groupby(["family", "level"]):
        f = g[g.gender == "Female"]; ml = g[g.gender == "Male"]
        if len(f) >= 8 and len(ml) >= 8:
            gap = (1 - f.base_salary.median() / ml.base_salary.median()) * 100
            if 4.0 <= gap < 5.0:
                rows.append((fam, int(lv), round(float(gap), 1)))
    rows = sorted(rows, key=lambda r: -r[2])
    if len(_cells_cache) > 8: _cells_cache.clear()
    _cells_cache[_cache_key] = rows
    return rows

def gender_flag_cells():
    """EVERY gender group cell the audit measures — same kind of job, same
    level, at least 8 women and 8 men (the audit's own minimum-people
    rule) — each with its pay gap, the label the audit's rule gives it,
    and its people count, sorted biggest gap first. This is the flagged
    chart's data scope: not just the cells at or above the 5% flag line,
    so the chart's flag-line slider can genuinely recount at 4% (where
    more groups cross the line) as well as at 6%. The cells at or above
    5% are exactly M['triage'] — same middle-pay comparison, same
    rounding, same tenure rule for the label — so the standard 5% audit
    results (20 groups, their labels, the fix cost) do not move; the
    cells below 5% simply join the data, labeled by the same rule, and
    sit greyed out at the standard line. Order: the flagged cells come
    first, in the exact order the audit table sorted by gap has always
    put them in (so the standard view's bars do not move at all), then
    the remaining measured cells, biggest gap first."""
    # Worked out once per dataset view and kept for the visit: the
    # cells depend only on the rows on screen, and recomputing them
    # on every rerun made quarter switches feel slow.
    _cache_key = ("gender", st.session_state.get("active_upload_id")
                  if DATA_SOURCE_NAME else "example",
                  st.session_state.get("quarter_view"), len(df))
    _cells_cache = st.session_state.setdefault("_flag_cells_cache", {})
    if _cache_key in _cells_cache:
        return _cells_cache[_cache_key]
    rows = []
    for (fam, lv), g in df.groupby(["family", "level"]):
        f = g[g.gender == "Female"]; ml = g[g.gender == "Male"]
        if len(f) >= 8 and len(ml) >= 8:
            gap = (1 - f.base_salary.median() / ml.base_salary.median()) * 100
            tenure_diff = ml.tenure_years.median() - f.tenure_years.median()
            action = "Explained" if tenure_diff >= 2.5 else "Justify" if gap < 8 and tenure_diff >= 1 else "Adjust"
            rows.append(dict(family=fam, level=int(lv), n_female=int(len(f)), n_male=int(len(ml)),
                             gap_pct=round(float(gap), 1), tenure_diff=round(float(tenure_diff), 1),
                             action=action))
    # The frame is ALWAYS built with its columns — with a tiny file there
    # may be no measured cells at all, and an empty frame without columns
    # is what crashed this page (attribute access on a columnless frame).
    out = pd.DataFrame(rows, columns=["family", "level", "n_female", "n_male",
                                      "gap_pct", "tenure_diff", "action"])
    if not len(out):
        if len(_cells_cache) > 8: _cells_cache.clear()
        _cells_cache[_cache_key] = out
        return out
    flagged = M["triage"].sort_values("gap_pct", ascending=False)
    flagged_keys = list(zip(flagged["family"], flagged["level"]))
    keyset = set(flagged_keys)
    rest = out[[(f, l) not in keyset for f, l in zip(out["family"], out["level"])]]
    rest = rest.sort_values("gap_pct", ascending=False, kind="stable")
    head = out.set_index(["family", "level"]).loc[flagged_keys].reset_index()
    out = pd.concat([head, rest]).reset_index(drop=True)
    if len(_cells_cache) > 8: _cells_cache.clear()
    _cells_cache[_cache_key] = out
    return out

def _flag_line():
    """The flag line on screen (4, 5 or 6 percent; 5 unless moved)."""
    line = st.session_state.get("flag_line_pct", 5)
    return line if line in (4, 5, 6) else 5

def _set_flag_line(line):
    st.session_state["flag_line_pct"] = line

def _triage_at_line(line):
    """Flagged women-versus-men groups at a chosen line, biggest first.
    At 5 this is exactly M['triage'] (20 groups built in)."""
    cells = gender_flag_cells()
    if not len(cells):
        return cells
    return cells[cells.gap_pct >= line].sort_values(
        "gap_pct", ascending=False, kind="stable").reset_index(drop=True)

def _cost_at_line(line):
    """Cost to fix priced on a chosen flag line: below-range top-ups
    (the same at every line) plus women in that line's 'Fix the pay'
    groups raised by their group's gap, capped at the range top —
    the engine's own formula. At 5 this is M['cost_to_fix']."""
    if line == 5:
        return float(M["cost_to_fix"])
    cost = float(M["cost_below_min"])
    tri = _triage_at_line(line)
    if len(tri):
        for r in tri[tri.action == "Adjust"].itertuples():
            sub = df[(df.family == r.family) & (df.level == r.level)
                     & (df.gender == "Female")]
            lift = np.minimum(sub.base_salary * (r.gap_pct / 100),
                              sub.band_max - sub.base_salary).clip(lower=0)
            cost += float(lift.sum())
    return cost

def _flag_line_control():
    """Obvious 4/5/6 buttons (Melissa, Dec 12: the old segmented
    control did not respond for her in Safari, and only the picture
    changed). Plain buttons with a clear selected pill, the same
    pattern as the quarter picker; moving the line re-flags the
    table, the picture, the counts and the cost to fix."""
    line = _flag_line()
    st.markdown("**Flag groups with a leftover gap (women versus men) of at least:**")
    cols = st.columns([1, 1, 1, 3])
    for i, opt in enumerate((4, 5, 6)):
        if opt == line:
            cols[i].markdown(
                '<span style="display:inline-block; background:#14497e; '
                'color:#ffffff; font-weight:700; padding:8px 18px; '
                f'border-radius:8px;">{opt}% — on screen now</span>',
                unsafe_allow_html=True)
        else:
            cols[i].button(f"{opt}%", key=f"flag_line_btn_{opt}",
                           on_click=_set_flag_line, args=(opt,))
    st.caption(f"The line is at {line}% now. The table below, the flagged picture, the counts and the cost to fix are all worked out on the {line}% line. 5% is the standard line, borrowed from the European joint-review rule.")
    return line

def _go_to_explanation(origin_label):
    st.session_state["_explain_origin"] = origin_label
    st.session_state["page_nav"] = "1. Overview"

def _back_from_explanation():
    origin = st.session_state.pop("_explain_origin", "1. Overview")
    st.session_state["page_nav"] = origin

def _explanation_link(origin_label, key):
    st.button("What “fair reasons” and “leftover gap” mean →", key=key,
              on_click=_go_to_explanation, args=(origin_label,))

def race_flag_cells():
    """EVERY race group cell the race check measures — same kind of job,
    same level, at least 8 people in the group and at least 8 other
    people in that same job and level — each with its pay gap compared
    with EVERYONE in that job and level as a whole (White included as
    one of the groups, never the yardstick) and its people counts. The
    flagged picture's data scope, widened the same way as the gender
    chart's: the cells shown at 5% or bigger are exactly
    RACE['flagged'], in the order the flagged list sorted by gap has
    always shown them, then the remaining measured cells biggest gap
    first — and the cells below 5% join the data so the 4/5/6 choice
    recounts honestly at every setting."""
    _cache_key = ("race", st.session_state.get("active_upload_id")
                  if DATA_SOURCE_NAME else "example",
                  st.session_state.get("quarter_view"), len(df))
    _cells_cache = st.session_state.setdefault("_flag_cells_cache", {})
    if _cache_key in _cells_cache:
        return _cells_cache[_cache_key]
    races = [r for r in ["White", "Black", "Hispanic/Latino", "Asian",
                         "Other / Multiracial"]
             if r in set(df.race_ethnicity)]
    rows = []
    for (fam, lv), g in df.groupby(["family", "level"]):
        cell_med = float(g.base_salary.median())
        for r in races:
            sub = g[g.race_ethnicity == r]
            if len(sub) >= 8 and len(g) - len(sub) >= 8:
                gap = (1 - float(sub.base_salary.median()) / cell_med) * 100
                rows.append(dict(family=fam, level=int(lv), group=r,
                                 n_group=int(len(sub)), n_everyone=int(len(g)),
                                 gap_pct=round(float(gap), 1)))
    # Always built with its columns — see gender_flag_cells: an empty,
    # columnless frame is what crashed the Fair Pay page on a tiny file.
    out = pd.DataFrame(rows, columns=["family", "level", "group",
                                      "n_group", "n_everyone", "gap_pct"])
    if not len(out):
        if len(_cells_cache) > 8: _cells_cache.clear()
        _cells_cache[_cache_key] = out
        return out
    flagged = RACE["flagged"].sort_values("gap_pct", ascending=False)
    flagged_keys = list(zip(flagged["family"], flagged["level"], flagged["group"]))
    keyset = set(flagged_keys)
    rest = out[[(f, l, r) not in keyset for f, l, r in zip(out["family"], out["level"], out["group"])]]
    rest = rest.sort_values("gap_pct", ascending=False, kind="stable")
    head = out.set_index(["family", "level", "group"]).loc[flagged_keys].reset_index()
    out = pd.concat([head, rest]).reset_index(drop=True)
    if len(_cells_cache) > 8: _cells_cache.clear()
    _cells_cache[_cache_key] = out
    return out

def cost_parts_by_name():
    """The five parts of the true total people cost as ONE ordered dict,
    label -> dollars, worked out from the staff list exactly as the Money
    View page states them: base pay, bonuses, overtime, one year's worth
    of stock awards, and the employer costs added on top (the load) as the
    balancing part — so the five parts always add up to the stated total,
    to the dollar. Every reader of these figures (the doughnut chart, the
    chat answers) reads them from this dict BY NAME, so a label and its
    figure can never drift apart into separate arrays."""
    parts = {"Base pay": float(df.base_salary.sum()),
             "Bonuses": float(df.bonus.sum()),
             "Overtime": float(df.overtime.sum()),
             "Stock awards — one year's worth": float(round(df.equity_grant_value.sum() / 4))}
    parts["Benefits, payroll taxes and other employer costs"] = (
        float(round(M["total_labor_cost"])) - sum(parts.values()))
    return parts

def cost_parts():
    """The five parts as (label, dollars) pairs, read straight from the
    one by-name dict above — never built as a separate list."""
    return list(cost_parts_by_name().items())

# ---------------------------------------------------------------------------
# If you have a question — the chat box. NOT person-to-person chat: the visitor
# types a question about the numbers and the system answers from this
# app's own figures only. The matching is a local, deterministic
# intent-matcher (keyword and phrase patterns) over answers computed from
# the shared engine — no outside service, no AI keys, and no figure is
# ever invented: a question the matcher cannot place gets an honest
# fallback that lists what can be answered.
# ---------------------------------------------------------------------------
_PRESET_ANSWERS = {
 "Is our pay fair?": f"In this company, mostly yes, with problems in a few places. The pay gap left after accounting for fair reasons is {M['adjusted_gap_pct']:.1f}%, and {M['pct_in_band']:.1f}% of people are paid inside their pay range. Numbers used: the adjusted pay gap and the share of people inside their range.",
 "What does it cost to fix?": f"In this company, {fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all base pay): {fmt(M['cost_below_min'])} to bring people up to the low end of their range + {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups. Numbers used: the worked-out cost of the fixes.",
 "Where is the biggest risk?": f"In this company, in who gets promoted into level 6 and above (women {M['promo_female']:.1f}% vs men {M['promo_male']:.1f}%), in who gets overtime, and in stock awards for senior staff ({M['equity_gap_pct']:.1f}% gap between women's middle stock award and men's middle stock award). Numbers used: promotion, overtime, and stock-award figures.",
 "Who falls below band?": f"In this company, {M['below_min_n']} employees are paid below the low end of their pay range today. Numbers used: the count of people outside their range.",
}

_CHAT_TOPICS = ("the cost of the fix and its share of payroll; the pay gap — starting, explained, and left over; "
 "the race check, including women split by race; the flagged groups and the worst one; the fix money by kind of job; "
 "the yearly raise budget and what it does to the gap; the stock pool, its yearly burn, and how long it lasts; "
 "team budgets and which budget code is furthest over plan; how our pay compares with the market for a kind of job; "
 "last cycle against this cycle; the cost of doing nothing; how the pay bands were built; who is below their pay range; "
 "the promotion, overtime, stock-award, and pay-compression figures; the pay-openness law trigger; and how the system itself works and what it cannot do")

def _chat_figures():
    """Every figure the chat box may quote, worked out from the same shared
    numbers as the rest of the app, in the same way as the page it comes
    from — so a chat answer can never disagree with its page."""
    c = {}
    c["parts"] = cost_parts()
    # Team budgets: the demo budgets, worked out exactly as the Money View page does.
    fc = df.groupby("cost_center").fully_loaded.sum()
    bd = fc * np.linspace(0.94, 1.06, len(fc))
    # fillna(0): if a loaded file's costs sum to zero, the raw variance
    # is all-NaN and idxmax/idxmin would raise — 0% variance is the
    # honest reading of that case.
    var = ((fc - bd) / bd * 100).fillna(0)
    c["worst_cc"] = var.idxmax(); c["worst_var"] = float(var.max())
    c["best_cc"] = var.idxmin(); c["best_var"] = float(var.min())
    # The yearly raise budget at its standard 3% setting, and its after picture,
    # worked out exactly as the Yearly Pay Raises page does at that budget.
    pool, used1, used2, left = raise_split(3.0)
    below_s, adjust_s = fix_components(df, M)
    s1 = (used1 / M["cost_below_min"]) if M["cost_below_min"] else 0.0
    s2 = (used2 / M["cost_adjust_groups"]) if M["cost_adjust_groups"] else 0.0
    planned = (below_s.reindex(df.employee_id).fillna(0).values * s1
               + adjust_s.reindex(df.employee_id).fillna(0).values * s2)
    c["merit"] = {"pool": pool, "used1": used1, "used2": used2, "left": left,
                  "after_gap": gap_summary(df.assign(base_salary=df.base_salary.values + planned))["adjusted_gap_pct"]}
    c["fix_by_family"] = FIXLIST.groupby("family").raise_needed.sum().sort_values(ascending=False)
    c["stock_shares_year"] = M["stock_yearly_dollars"] / SHARE_PRICE
    # No stock awards in the file means no yearly burn to divide by.
    c["stock_years"] = (POOL_SHARES / c["stock_shares_year"]) if c["stock_shares_year"] > 0 else None
    c["triage_sorted"] = M["triage"].sort_values("gap_pct", ascending=False) if len(M["triage"]) else M["triage"]
    c["trigger_n"] = int(M["triage"].action.isin(["Adjust", "Justify"]).sum()) if len(M["triage"]) else 0
    return c

_FAMILY_WORDS = [("engineering", "Engineering & Tech"), ("tech", "Engineering & Tech"),
                 ("clinical", "Clinical / Healthcare"), ("healthcare", "Clinical / Healthcare"),
                 ("health care", "Clinical / Healthcare"), ("customer service", "Customer Service"),
                 ("customer", "Customer Service"), ("sales", "Sales & Business Development"),
                 ("business development", "Sales & Business Development"),
                 ("manufacturing", "Manufacturing"), ("finance", "Finance & Accounting"),
                 ("accounting", "Finance & Accounting"), ("human resources", "Human Resources"),
                 ("people team", "Human Resources"), ("marketing", "Marketing"),
                 ("admin", "Admin / Support"), ("operations", "Operations"), ("support", "Admin / Support")]

def _chat_answer(question):
    """Answer one typed question from the app's numbers only. Returns the
    honest fallback — never an invented figure — when no intent matches."""
    import re as _re
    # Normalise the question before matching: lower case, punctuation
    # turned into spaces, runs of spaces collapsed, and "pay range" /
    # "pay band" folded onto "range" / "band" — so "below their pay
    # range", "below their range" and "below the range" are the same
    # words to the matcher, however the question was phrased. Every
    # intent phrase below is normalised with this same function before
    # it is tested, so phrases and questions always meet in the middle.
    def _norm(text):
        t = _re.sub(r"[^a-z0-9%]+", " ", text.lower())
        t = " " + " ".join(t.split()) + " "
        return (t.replace(" pay ranges ", " ranges ").replace(" pay range ", " range ")
                 .replace(" pay bands ", " bands ").replace(" pay band ", " band "))
    q = _norm(question)
    C = _chat_figures()
    tri = C["triage_sorted"]
    action_word = {"Adjust": "Fix the pay", "Justify": "Write down the reason", "Explained": "Explained"}

    def ans_fix_pct():
        return (f"In this company, fixing the pay problems would cost **{fmt(M['cost_to_fix'])}**, which is **{M['cost_pct_payroll']:.2f}% of all base pay** "
                f"(all base pay added together is {fmt(M['total_base'])}). Numbers used: the cost to fix and all base pay, from the Fair Pay page's workings.")
    def ans_fix_cost():
        if M['adjusted_gap_pct'] < 0 and M['cost_to_fix'] == 0:
            return (f"In this company, fixing everything would cost **$0** — the leftover gap runs the other way on this measure, "
                    f"so there is nothing to fix on this measure: nobody is below the low end of their pay range, and no group is flagged for a fix. "
                    f"Numbers used: the cost to fix and the leftover gap, from the Fair Pay page.")
        return (f"In this company, fixing everything would cost **{fmt(M['cost_to_fix'])}**: {fmt(M['cost_below_min'])} to bring {M['below_min_n']} people up to the low end of their pay range, "
                f"plus {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups. Numbers used: the two parts of the cost to fix, from the Fair Pay page.")
    def ans_total_cost():
        return (f"In this company, the true total cost of all pay and benefits is **{fmt(M['total_labor_cost'])}** for {M['headcount']:,} people — pay with about another {LOAD_TXT} cents per $1 added "
                f"for benefits, payroll taxes, and other employer costs (the employer costs are worked out at {LOAD_TXT}% on top of pay). {LOAD_DISCLOSURE} Base pay on its own is {fmt(M['total_base'])}. "
                f"Numbers used: the fully loaded total cost and all base pay, from the Money View for Finance page.")
    def ans_split():
        p = dict(C["parts"])
        stock_part = p["Stock awards — one year's worth"]
        load_part = p["Benefits, payroll taxes and other employer costs"]
        return (f"The true total cost of {fmt(M['total_labor_cost'])} breaks down as: base pay {fmt(p['Base pay'])}; bonuses {fmt(p['Bonuses'])}; "
                f"overtime {fmt(p['Overtime'])}; stock awards — one year's worth {fmt(stock_part)}; and benefits, payroll taxes and other "
                f"employer costs {fmt(load_part)} (worked out at {LOAD_TXT}% on top of pay). Numbers used: the five parts of the total cost, from the Money View for Finance page.")
    def ans_gap():
        if M['adjusted_gap_pct'] < 0:
            return (f"In this company, the starting gap is **{M['raw_gap_pct']:.1f}%** — men's middle pay is {fmt(M['median_base_male'])} against women's {fmt(M['median_base_female'])}. "
                    f"Fair reasons (kind of job, level, location, time in the job, performance) explain **{M['explained_pct']:.1f} points** of it. "
                    f"The **{M['adjusted_gap_pct']:.1f}%** left over runs the other way — after the fair reasons, women are paid more than men on this measure, by {abs(M['adjusted_gap_pct']):.1f}%. "
                    f"Numbers used: the starting gap, the explained part, and the leftover gap, from the Overview and Fair Pay pages.")
        return (f"In this company, the starting gap is **{M['raw_gap_pct']:.1f}%** — men's middle pay is {fmt(M['median_base_male'])} against women's {fmt(M['median_base_female'])}. "
                f"Fair reasons (kind of job, level, location, time in the job, performance) explain **{M['explained_pct']:.1f} points** of it, leaving "
                f"**{M['adjusted_gap_pct']:.1f}%** that those reasons do not explain. Numbers used: the starting gap, the explained part, and the leftover gap, from the Overview and Fair Pay pages.")
    def ans_fair():
        # The plain verdict question — "Is our pay fair?" — answered
        # directly from the check's own figures: the starting gap, the
        # leftover gap after fair reasons, the groups flagged at 5% or
        # bigger, and the cost to fix. Before this intent existed the
        # question matched no rule and fell back to "I can't answer
        # that", which was wrong: the app's whole first check IS this
        # answer.
        n_flag = len(M["triage"])
        if M["adjusted_gap_pct"] <= 0 and n_flag == 0:
            lead = "Yes — on this check, pay here is fair."
        elif n_flag:
            lead = "Mostly — with problems in a few places that need fixing."
        else:
            lead = "Mostly — a small leftover gap remains, though no single group crosses the flag line."
        if M["adjusted_gap_pct"] < 0:
            leftover = (f"the leftover gap is **{M['adjusted_gap_pct']:.1f}%** — it runs the other way, so after "
                        f"the fair reasons women are paid more than men on this measure")
        else:
            leftover = f"the leftover gap — the part those reasons do not explain — is **{M['adjusted_gap_pct']:.1f}%**"
        return (f"In this company, {lead} The starting gap is **{M['raw_gap_pct']:.1f}%** — men's middle pay is "
                f"{fmt(M['median_base_male'])} against women's {fmt(M['median_base_female'])}. After the fair reasons "
                f"(kind of job, level, location, time in the job, performance) are held equal, {leftover}. "
                f"**{n_flag} groups are flagged** at a leftover gap of 5% or bigger, and fixing the pay problems "
                f"would cost **{fmt(M['cost_to_fix'])}**. Numbers used: the starting gap, the leftover gap, the "
                f"flagged groups and the cost to fix, from the Fair Pay page.")
    def ans_race():
        rows = RACE["by_group"][RACE["by_group"].shown]
        bits = "; ".join(f"{r.group} {float(r.leftover_gap_pct):.1f}%" for r in rows.itertuples())
        flag_bits = ""
        if len(RACE["flagged"]):
            w = RACE["flagged"].sort_values("gap_pct", ascending=False).iloc[0]
            flag_bits = (f" Job by job, {len(RACE['flagged'])} race groups are flagged at 5% or bigger — the biggest is {w.family} at Level {int(w.level)}, "
                         f"where {w.group} staff sit {float(w.gap_pct):.1f}% below everyone in that same job and level as a whole (small groups — a prompt to look, not proof).")
        if not bits:
            return ("In this company, no group has the 30 people the race check needs before it shows a company-wide figure, "
                    "so the race check shows no leftover gaps for this file." + flag_bits +
                    " Numbers used: the race check on the Fair Pay page.")
        return (f"In this company, once fair reasons are held equal, the leftover pay gap by race — each group, White included, compared with the company as a whole — is: {bits}. "
                f"A minus figure means that group is paid slightly more than the company as a whole once fair reasons are held equal; zero means level with the company as a whole." + flag_bits +
                f" Numbers used: the race check on the Fair Pay page.")
    def ans_women_race():
        rows = RACE["women_by_race"][RACE["women_by_race"].shown]
        bits = "; ".join(f"{r.group} {float(r.leftover_gap_pct):.1f}%" for r in rows.itertuples())
        if not bits:
            return ("In this company, no group of women has the 30 people the check needs before it shows a figure, "
                    "so the women-split-by-race check shows nothing for this file. "
                    "Numbers used: the women-by-race check — the Women view of the combined race picture on the Fair Pay page.")
        return (f"In this company, the leftover gap for women split by race — each group of women, White women included, compared with women as a whole after the same fair reasons are held equal — is: {bits}. "
                f"A minus figure means that group of women is paid slightly more than women as a whole. The figures are small, which points the problem at sex and promotion rather than at one group of women. "
                f"Numbers used: the women-by-race check — the Women view of the combined race picture on the Fair Pay page.")
    def ans_flagged():
        if not len(tri):
            return "In this company, no group is flagged at a pay gap of 5% or bigger in this cycle's check. Numbers used: the flagged-group table on the Fair Pay page."
        w = tri.iloc[0]
        counts = {a: int((tri.action == a).sum()) for a in ("Adjust", "Justify", "Explained")}
        return (f"In this company, **{len(tri)} groups are flagged** at a pay gap of 5% or bigger. The worst is **{w.family} at Level {int(w.level)} — {float(w.gap_pct):.1f}%**, "
                f"labeled '{action_word[w.action]}'. In all: {counts['Adjust']} groups are 'Fix the pay', {counts['Justify']} are 'Write down the reason', and "
                f"{counts['Explained']} are 'Explained'. Numbers used: the flagged-group table on the Fair Pay page.")
    def ans_fix_family():
        fams = C["fix_by_family"]
        if not len(fams):
            return ("In this company, no fix money is assigned to any kind of job in this check — the fix costs $0 in all. "
                    "Numbers used: the person-by-person fix list, added up by kind of job.")
        top = "; ".join(f"{fam} {fmt(val)}" for fam, val in list(fams.items())[:3])
        return (f"In this company, the fix money by kind of job is led by: {top}. In all, {len(fams)} kinds of job share the {fmt(M['cost_to_fix'])} fix. "
                f"The full split sits next to the fix-money picture on the Yearly Pay Raises & the Budget page. Numbers used: the person-by-person fix list, added up by kind of job.")
    def ans_merit():
        mm = C["merit"]
        return (f"In this company, at the standard 3% raise budget, the pot is **{fmt(mm['pool'])}**. It pays {fmt(mm['used1'])} to bring people up to the low end of their range and "
                f"{fmt(mm['used2'])} to the 'Fix the pay' groups, leaving {fmt(mm['left'])} for raises for strong work. Run again on the planned pay, the leftover gap moves "
                f"from {M['adjusted_gap_pct']:.1f}% to about **{mm['after_gap']:.1f}%**. The Yearly Pay Raises & the Budget page lets you change the budget and watch this move. "
                f"Numbers used: the raise-budget workings at a 3% budget.")
    def ans_stock():
        if C["stock_years"] is None:
            return (f"In this company, there are no stock awards in this staff list, so no shares are being used each year and the pool of {POOL_SHARES:,} shares set aside is not going down. "
                    f"Numbers used: the stock figures on the Money View for Finance page.")
        return (f"In this company, one year's worth of stock awards across all current grants is **{fmt(M['stock_yearly_dollars'])}** — about **{C['stock_shares_year']:,.0f} shares a year** "
                f"at the stated share price of {fmt(SHARE_PRICE)} a share. With {POOL_SHARES:,} shares set aside, the pool lasts about **{C['stock_years']:.1f} years** "
                f"at the current speed. Numbers used: the stock figures on the Money View for Finance page.")
    def ans_variance():
        return (f"In this company, the budget code furthest over its plan is **{C['worst_cc']}** — its expected true cost sits **{C['worst_var']:.1f}% above** its planned budget. "
                f"The furthest under plan is {C['best_cc']}, at {C['best_var']:.1f}%. The planned budgets are worked out from the forecast. "
                f"Numbers used: the team budget table on the Money View for Finance page.")
    def ans_market():
        fam = next((f for w, f in _FAMILY_WORDS if w in q), None)
        lvl = 4
        m = _re.search(r"level\s*(\d)", q) or _re.search(r"\bl(\d)\b", q)
        if m:
            lvl = min(8, max(1, int(m.group(1))))
        if fam is None:
            fam, lvl = "Operations", 4
            lead = "Tell me a kind of job and I will price it exactly — like 'How do we compare with the market for Engineering & Tech at Level 5?' Using Operations at Level 4: "
        else:
            lead = f"For {fam} at Level {lvl} (Remote US): "
        our = band_for(fam, lvl, "Remote US")[1]; mkt = market_mid(fam, lvl, "Remote US")
        diff = (our - mkt) / mkt * 100
        side = "about the same as" if abs(diff) < 1 else (f"about {abs(diff):.1f}% below" if diff < 0 else f"about {abs(diff):.1f}% above")
        return (lead + f"our middle pay is {fmt(our)} and the market middle here is {fmt(mkt)} — we pay {side} the market for this job. "
                f"The market figures here are not from a real survey — real market pay comes from paid salary surveys this app does not have. "
                f"Numbers used: the market comparison on the Compare Pay & Look Ahead page.")
    def ans_trend():
        if PRIOR is None:
            return ("Your file is a single staff list, so there is no last cycle in it to line up against this one. "
                    "Load last cycle's staff list the same way and the app would put the two side by side. "
                    "Numbers used: none — a trend needs two lists.")
        return (f"In this company, last cycle the starting gap was {PRIOR['raw_gap_pct']:.1f}% and the leftover gap was **{PRIOR['adjusted_gap_pct']:.1f}%**. This cycle, the starting gap is "
                f"{M['raw_gap_pct']:.1f}% and the leftover gap is **{M['adjusted_gap_pct']:.1f}%** — the leftover gap has narrowed by "
                f"{PRIOR['adjusted_gap_pct'] - M['adjusted_gap_pct']:.1f} points, but it has not closed. Numbers used: last cycle's check and this cycle's check, from the Overview page.")
    def ans_do_nothing():
        return (f"In this company, if nothing is done, about **{fmt(DO_NOTHING_COST)}** would be at risk from people leaving over pay. The working: {M['compression_risk_n']} long-serving people are at "
                f"risk of pay compression; it assumes about 1 in 5 of them ({LEAVE_SHARE:.0%}) leaves within a year, and that replacing each person costs about half a year's "
                f"pay ({REPLACE_SHARE:.0%} of their average pay of {fmt(M['compression_mean_base'])}). Those two shares are stated assumptions, shown so you can judge them. "
                f"Numbers used: the doing-nothing working on the Overview page.")
    def ans_bands():
        return ("The pay bands are built by one formula: each kind of job starts from a starting middle pay at Level 1, the middle grows by \u00d71.27 for each level up, "
                "then it is adjusted for the location (New York is \u00d71.25). The range is the middle \u00b115% — the low end is 85% of the middle, the top end 115%. "
                "The bands were built by that formula; they were not bought from a salary survey. "
                "Numbers used: the band formula stated on the Jobs, Levels & Career Paths page.")
    def ans_below():
        return (f"In this company, **{M['below_min_n']} people** are paid below the low end of their pay range today, and {M['above_max_n']} are above the top end — "
                f"{M['pct_in_band']:.1f}% of people are paid inside their range. Bringing the {M['below_min_n']} people up to the low end costs {fmt(M['cost_below_min'])}. "
                f"Numbers used: the range counts on the Fair Pay page.")
    def ans_promo():
        return (f"In this company, women hold level 6 and above jobs at **{M['promo_female']:.1f}%** against **{M['promo_male']:.1f}%** for men — those are the shares of each group who are in "
                f"senior jobs. That is why the Overview's findings call who gets promoted the bigger problem underneath the pay gap. Numbers used: the promotion shares from the shared workings.")
    def ans_overtime():
        return (f"In this company, in levels 1\u20134, overtime adds **{M['overtime_pct_male']:.1f}%** of base pay for men against **{M['overtime_pct_female']:.1f}%** for women. "
                f"Numbers used: the overtime figures on the Fair Pay page.")
    def ans_equity():
        return (f"In this company, for senior staff (level 6 and above), the middle stock award is {fmt(M['equity_median_male'])} for men against {fmt(M['equity_median_female'])} for women — "
                f"a **{M['equity_gap_pct']:.1f}%** gap. Stock awards start at Level 6 and are not guaranteed: some people at that level get one and some do not. "
                f"Numbers used: the stock-award figures on the Fair Pay page.")
    def ans_compression():
        return (f"In this company, **{M['compression_risk_n']} long-serving people** (5 or more years in the job) are paid below the middle pay position of new starters in the same kind of job "
                f"at the same level. That is pay compression — it is unfair, and it pushes good people to leave. Numbers used: the compression count from the shared workings.")
    def ans_law():
        return (f"Under the European pay-openness rule, a group whose pay gap is 5% or bigger and cannot be explained by fair reasons triggers a joint, detailed pay review "
                f"with employee representatives. **{C['trigger_n']} of this company's flagged groups would trigger it** — the 'Fix the pay' and 'Write down the reason' groups. "
                f"The list sits on the Fair Pay page, directly under the flagged groups it comes from. This is general information, not legal advice. "
                f"Numbers used: the flagged groups and the trigger rule.")
    def ans_fixlist():
        return (f"In this company, the fix list names **{len(FIXLIST):,} people** who get a raise, with each person's exact amount — it adds up to the {fmt(M['cost_to_fix'])} cost to fix. "
                f"It can be downloaded from the Fair Pay page as a file a payroll system can read. Numbers used: the person-by-person fix list.")
    def ans_headcount():
        return (f"**{M['headcount']:,} people** work here, across {len(FAMILIES)} kinds of job and {len(LOCATIONS)} locations. "
                f"Numbers used: the staff list the whole app is built on.")
    def ans_ai():
        return ("The system's AI runs on this app's own numbers, on the spot — nothing is sent to an outside service, and there are no outside AI keys. It levels jobs and "
                "tidies messy job titles, guesses fair pay with a pattern-finding tool that is never given sex, race, or age, flags fairness problems, splits the raise "
                "budget in a written-down order, and writes the first drafts of statements. A person approves every pay decision; the system never changes anyone's "
                "pay on its own. What it cannot do: it holds no real market salary data (the market figures here are not from a real survey), it cannot give legal advice, and "
                "it cannot give personal tax advice. Numbers used: none — this answer describes the system itself, from the Overview page.")

    # Specific topic intents. These are the only rules allowed to answer
    # first: each one names a subject, so a match here means the question
    # is about that subject, whatever else it also says.
    specific_intents = [
        ("women_race", ["women by race", "women of colour", "women of color", "black women", "women split by race", "women in each race", "women by background"], ans_women_race),
        ("fix_pct", ["share of payroll", "% of payroll", "percent of payroll", "percentage of payroll", "share of all pay", "of all pay", "of payroll"], ans_fix_pct),
        ("flagged", ["flag", "worst group", "worst gap", "worst flagged", "biggest gap", "largest gap", "groups that need", "need a look", "need action"], ans_flagged),
        ("fix_family", ["by kind of job", "by family", "per family", "each family", "which family", "which kind of job gets", "fix money by"], ans_fix_family),
        ("merit", ["merit", "raise budget", "budget for raises", "after picture", "after the raises", "gap after", "budget move"], ans_merit),
        ("stock_pool", ["stock pool", "pool last", "pool lasts", "years of stock", "stock left", "shares a year", "burn", "vesting", "share pool"], ans_stock),
        ("variance", ["variance", "over budget", "over plan", "cost centre", "cost center", "furthest over", "team budget", "budget code"], ans_variance),
        ("market", ["market", "benchmark", "competitive", "outside pay"], ans_market),
        ("trend", ["last cycle", "previous cycle", "getting better", "trend", "last time", "previous check", "compared to last", "last year"], ans_trend),
        ("do_nothing", ["do nothing", "doing nothing", "nothing is done", "leaving over pay", "walk out"], ans_do_nothing),
        ("bands", ["bands built", "bands come from", "how are the bands", "how did we get the pay bands", "how are pay ranges", "ranges built", "ranges come from", "band formula", "pay bands made", "set the pay bands"], ans_bands),
        ("split", ["where does the money go", "where the money goes", "split of the cost", "cost split", "breakdown of the cost", "made up of", "parts of the cost"], ans_split),
        ("total_cost", ["fully loaded", "total cost", "labor cost", "labour cost", "people cost", "cost of all pay"], ans_total_cost),
        ("fix_cost", ["cost to fix", "cost of the fix", "cost of fixing", "fix cost", "how much to fix", "how much does it cost to fix", "what does the fix cost", "fixing cost"], ans_fix_cost),
        ("below", ["below band", "below their band", "below range", "below the range", "below their range", "below their pay range", "below the low end", "low end of their range", "falls below", "fall below", "under their range", "under the range", "under the low end", "under range", "paid below", "underpaid", "below minimum", "below the minimum", "outside their range", "inside their range", "within range", "in range"], ans_below),
        ("promotion", ["promot", "senior jobs", "senior roles", "who leads"], ans_promo),
        ("overtime", ["overtime"], ans_overtime),
        ("equity_gap", ["stock gap", "stock award gap", "equity gap", "stock awards for senior", "senior stock"], ans_equity),
        ("compression", ["compression", "caught up", "new starters", "long-serving", "long serving"], ans_compression),
        ("law", ["law", "legal", "european", "joint pay review", "transparency directive"], ans_law),
        ("fixlist", ["fix list", "download", "payroll file", "person by person"], ans_fixlist),
        ("ai", ["how does the ai", "how is ai", "what ai", "artificial intelligence", "how does the system work", "cannot do", "can't do", "limits of", "machine learning"], ans_ai),
        ("race", ["race", "racial", "ethnic", "by background", "black staff", "hispanic", "latino", "asian", "multiracial"], ans_race),
        ("fair", ["is our pay fair", "is the pay fair", "is pay fair", "is the pay here fair", "pay here fair", "are we paying fairly", "do we pay fairly", "paying fairly", "pay fair"], ans_fair),
        ("gap", ["pay gap", "the gap", "gender gap", "gap left", "leftover", "explained"], ans_gap),
    ]
    # Generic intents, tried ONLY when no specific topic matched. "How
    # many people…" is the opening of many specific questions ("How many
    # people are below their pay range?", "How many people are on the
    # fix list?"), so the bare headcount rule must never shadow a topic
    # rule — it answers only a question that is about nothing else.
    # The same trap was audited in the specific list: the bare words
    # "background" (race) and "can the system" (ai) were dropped for
    # the same reason — each could fire on questions about other topics.
    generic_intents = [
        ("headcount", ["how many people", "how many employees", "how many staff", "headcount"], ans_headcount),
    ]

    def _pick(intent_list):
        best_name, best_score, best_fn = None, 0, None
        for name, phrases, fn in intent_list:
            score = sum(1 for p in phrases if _norm(p) in q)
            if score > best_score:
                best_name, best_score, best_fn = name, score, fn
        return best_name, best_score, best_fn

    def ans_person_raise(name):
        # One person's raise, explained piece by piece at the budget
        # the Merit page is currently set to — built by the shared
        # helper (_person_raise_texts), so this answer and the worked
        # example on the Yearly Pay Raises page are the same words
        # and figures.
        row = df[df.name == name].iloc[0]
        try:
            pct = _current_merit_pct()
        except Exception:
            pct = 3.0
        T = _person_raise_texts(row, pct)
        return (f"**{name}** — {row.family}, Level {int(row.level)}, {row.location}. {T['position']} "
                f"At the {pct:g}% raise budget, their raise is built piece by piece: "
                f"{T['top']}; {T['fix']}. {T['perf']} {T['total']} "
                f"Numbers used: the raise workings on the Yearly Pay Raises & the Budget page, at the budget set there.")
    def ans_fix_buildup():
        if M['cost_to_fix'] == 0:
            return ("In this company, the cost to fix builds up to **$0** \u2014 nobody is below the low end of their pay range, and no group is "
                    "labeled 'Fix the pay', so neither part of the build-up has anything in it. Numbers used: the two parts of the cost to fix, from the Fair Pay page.")
        return (f"In this company, the cost to fix is built in two parts, person by person. First, everyone paid below the low end of their pay range "
                f"is raised to that low end: {M['below_min_n']} people, {fmt(M['cost_below_min'])}. Second, in the groups labeled 'Fix the pay' \u2014 a leftover "
                f"gap of 5% or bigger that fair reasons do not explain \u2014 the women in those groups are raised by their group's gap, up to the top of their "
                f"range: {fmt(M['cost_adjust_groups'])}. Added together: {fmt(M['cost_below_min'])} + {fmt(M['cost_adjust_groups'])} = **{fmt(M['cost_to_fix'])}**. "
                f"Numbers used: the two parts of the cost to fix, from the Fair Pay page's workings.")
    def ans_gap_buildup():
        _dir = (f" The {M['adjusted_gap_pct']:.1f}% left over runs the other way \u2014 after the fair reasons, women are paid more than men on this measure."
                if M['adjusted_gap_pct'] < 0 else "")
        return (f"In this company, the leftover gap is what remains of the starting gap once the fair reasons are taken out. The starting gap is "
                f"**{M['raw_gap_pct']:.1f}%** \u2014 men's middle pay {fmt(M['median_base_male'])} against women's {fmt(M['median_base_female'])}. The check holds the "
                f"fair reasons equal \u2014 same kind of job, same level, same location, same time in the job, same performance \u2014 and those reasons explain "
                f"**{M['explained_pct']:.1f} points** of the gap. What is left is the leftover gap: **{M['adjusted_gap_pct']:.1f}%**.{_dir} "
                f"Numbers used: the gap workings on the Fair Pay page.")
    def ans_family_buildup(fam):
        rows = tri[tri.family == fam] if len(tri) else tri
        fam_people = FIXLIST[FIXLIST.family == fam]
        money = float(C["fix_by_family"].get(fam, 0.0))
        if not len(rows):
            return (f"In this company, {fam} has no flagged groups in this check, so there is no fix figure to build up for it \u2014 no {fam} group sits "
                    f"at a leftover gap of 5% or bigger. Numbers used: the flagged-group table on the Fair Pay page.")
        bits = "; ".join(f"{fam} at Level {int(r.level)} \u2014 {float(r.gap_pct):.1f}%, labeled '{action_word[r.action]}'"
                         for r in rows.itertuples())
        return (f"In this company, {fam}'s figure is built from its flagged groups: {bits}. The fix list names {len(fam_people):,} people in {fam}, "
                f"and their raises add up to **{fmt(money)}** of the {fmt(M['cost_to_fix'])} total fix. "
                f"Numbers used: the flagged-group table and the person-by-person fix list.")

    # Explanation routing (seventeenth review): a question that names
    # a person and asks about their raise, a question that names a
    # kind of job and asks how its figure was got, and "how did we
    # get\u2026" questions about the fix cost or the leftover gap are
    # answered with the build-up of the thing named \u2014 before the
    # topic intents, which would otherwise answer with the headline
    # figure only.
    _person_hit = None
    _qlow = question.lower()
    for _nm in df.name.values:
        if _nm.lower() in _qlow:
            _person_hit = _nm
            break
    if _person_hit is not None and any(w in q for w in (" raise ", " rise ", " increase ", " got ", " get ", " explain ")):
        return ans_person_raise(_person_hit)
    if any(w in q for w in ("how did we get the fix", "how is the fix cost", "how was the fix cost",
                            "fix cost made up", "fix cost built", "build up of the fix", "made up of the fix")):
        return ans_fix_buildup()
    if any(w in q for w in ("how did we get the leftover", "how is the leftover gap", "how was the leftover gap",
                            "how did we get the gap", "how do we get the leftover", "leftover gap made up")):
        return ans_gap_buildup()
    _fam_hit = next((f for w, f in _FAMILY_WORDS if w in q), None)
    if _fam_hit is None:
        _fam_hit = next((f for f in FAMILIES if _norm(f) in q), None)
    if _fam_hit is not None and any(w in q for w in (" how did ", " how was ", " worked out ", " build ", " built ",
                                                     " figure ", " got its ", " get its ", " come from ")):
        return ans_family_buildup(_fam_hit)

    best_name, best_score, best_fn = _pick(specific_intents)
    if best_fn is None:
        best_name, best_score, best_fn = _pick(generic_intents)
    # A question that names race is answered by the race check, even when it
    # also uses gap words — unless it is specifically about women by race or
    # about the flagged race groups, which the race answer covers too.
    if best_name not in ("women_race",) and any(w in q for w in (" race ", " racial ", " ethnic ")):
        best_fn = ans_race; best_score = max(best_score, 1)
    if best_fn is None or best_score == 0:
        return ("I can't answer that from these numbers yet — here is what I can answer: " + _CHAT_TOPICS +
                ". Try one of those, in your own words.")
    return best_fn()

def _ask_preset(qtext):
    """A tapped quick question goes into the same conversation as a typed
    one: the question and its grounded answer join the chat history, and
    the chat opens so the answer is on screen."""
    hist = st.session_state.setdefault("chat_history", [])
    hist.append({"role": "user", "text": qtext})
    hist.append({"role": "assistant", "text": _ctx_rewrite(_PRESET_ANSWERS[qtext])})
    st.session_state["ask_chat_open"] = True

def _chat_submit_typed(question):
    """Append ONE typed exchange (question + grounded answer) to the
    shared chat history — or nothing. Submission is idempotent, three
    ways: the chat form clears itself on submit (clear_on_submit=True in
    render_ask_chat), an empty or whitespace-only question is ignored
    here, and a question identical to the one in the exchange that
    already closes the history is treated as a re-fire of that same
    submit (for example Enter pressed once more after the answer came
    back) and is NOT appended a second time. Returns True when an
    exchange was appended."""
    q = (question or "").strip()
    if not q:
        return False
    hist = st.session_state.setdefault("chat_history", [])
    if (len(hist) >= 2 and hist[-2]["role"] == "user" and hist[-1]["role"] == "assistant"
            and hist[-2]["text"] == q):
        return False
    hist.append({"role": "user", "text": q})
    hist.append({"role": "assistant", "text": _ctx_rewrite(_chat_answer(q))})
    return True

def _toggle_chat():
    """The Ask Chat button's one job: flip the chat open or closed. The
    state lives in session state, so the chat stays as the reader left it
    while they move through the app."""
    st.session_state["ask_chat_open"] = not st.session_state.get("ask_chat_open", False)

def _chat_contents(form_key, in_page=False):
    """The chat's contents — heading, the shared conversation and the
    question form — rendered in ONE place and used in two: inside the
    floating drawer (on every page but Page 9, and only while the
    drawer is open) and as Page 9's own in-page section. The question
    box and the Ask button live in a single form, so Enter and Ask are
    the same one submit, and _chat_submit_typed makes that submit
    idempotent — the form clears on submit, empty questions are
    ignored, and an identical repeat of the last exchange is treated
    as a re-fire — so each exchange is appended exactly once. The form
    key differs between the two homes so the two can never collide.
    in_page marks the Page 9 home: there the chat sits in the page's
    own flow, so its newest-answer scroll (below) moves the PAGE to
    the answer instead of scrolling the drawer's panel."""
    for _msg in st.session_state.get("chat_history", []):
        with st.chat_message(_msg["role"]):
            st.markdown(_msg["text"])
    # The newest answer must be in view the moment it lands
    # (sixteenth review): an anchor div carrying the message count
    # sits under the last message, and a small script \u2014 its text
    # keyed to that same count, so Streamlit re-mounts and re-runs
    # it exactly when a new message arrives. In the drawer the
    # script scrolls the panel to its bottom, where the newest
    # answer and the question box sit; on Page 9, where the chat
    # sits in the page's own flow, the script instead moves the
    # page itself so the anchor \u2014 and the answer above it \u2014 is
    # in view.
    _hist_n = len(st.session_state.get("chat_history", []))
    if _hist_n and not in_page:
        st.markdown(f'<div id="askchat-latest" data-count="{_hist_n}"></div>',
                    unsafe_allow_html=True)
        components.html(
            "<script>\n/* askchat-scroll " + str(_hist_n) + " */\n"
            "(function () {\n"
            "  var doc = window.parent.document;\n"
            "  function go() {\n"
            "    var panel = doc.querySelector('.st-key-askchat_panel_wrap');\n"
            "    if (panel) { panel.scrollTop = panel.scrollHeight; }\n"
            "  }\n"
            "  go(); setTimeout(go, 150); setTimeout(go, 450);\n"
            "})();\n</script>",
            height=0)
    if _hist_n and in_page:
        # Page 9's chat is in the page's own flow: there is no panel
        # to scroll — the PAGE must move so the newest answer is in
        # view. Same anchor, same count-keyed re-mount (so this runs
        # exactly when a new answer lands, and only then — a page
        # change emits no new count and the navigation reset is
        # untouched), but the movement is the page's own scroll,
        # eased by the same set of candidate scrollers the
        # navigation reset uses. It moves only when the anchor is
        # actually out of view, and only by the distance that brings
        # it in — an answer already on screen moves nothing.
        st.markdown(f'<div id="askchat-latest" data-count="{_hist_n}"></div>',
                    unsafe_allow_html=True)
        components.html(
            "<script>\n/* askchat-page-scroll " + str(_hist_n) + " */\n"
            "(function () {\n"
            "  var p = window.parent;\n"
            "  var doc = p.document;\n"
            "  var sels = ['[data-testid=\"stAppViewContainer\"]', '[data-testid=\"stMain\"]', 'section.main', '.main'];\n"
            "  function go() {\n"
            "    var anchor = doc.getElementById('askchat-latest');\n"
            "    if (!anchor) { return; }\n"
            "    var rect = anchor.getBoundingClientRect();\n"
            "    var H = p.innerHeight || 0;\n"
            "    var delta = 0;\n"
            "    if (rect.bottom > H - 24) { delta = rect.bottom - (H - 24); }\n"
            "    else if (rect.top < 0) { delta = rect.top - 80; }\n"
            "    if (!delta) { return; }\n"
            "    try { p.scrollBy(0, delta); } catch (e) {}\n"
            "    if (doc.documentElement) { doc.documentElement.scrollTop += delta; }\n"
            "    if (doc.body) { doc.body.scrollTop += delta; }\n"
            "    for (var i = 0; i < sels.length; i++) {\n"
            "      var els = doc.querySelectorAll(sels[i]);\n"
            "      for (var j = 0; j < els.length; j++) { els[j].scrollTop += delta; }\n"
            "    }\n"
            "  }\n"
            "  go(); setTimeout(go, 150); setTimeout(go, 450);\n"
            "})();\n</script>",
            height=0)
    with st.form(form_key, clear_on_submit=True):
        _ci1, _ci2 = st.columns([5, 1])
        with _ci1:
            _typed_q = st.text_input("Your question", label_visibility="collapsed",
                                     placeholder="Ask about the numbers \u2014 e.g. 'What does the fix cost as a share of payroll?'")
        with _ci2:
            _sent_q = st.form_submit_button("Ask", use_container_width=True)
    if _sent_q and _chat_submit_typed(_typed_q):
        st.rerun()

def render_ask_chat():
    """THE ONE CHATBOT's floating home — rendered once per run, after
    the page itself: a compact chat pill pinned to the bottom right of
    the screen (styled in the global CSS block via the containers'
    st-key- classes) and, while it is open, the drawer panel above it
    carrying the ONE shared conversation (st.session_state
    ['chat_history'] — ask on one page, keep going on another).

    The panel's CONTENTS are rendered only while the drawer is open,
    and never on Page 9 (which carries the full chat section in its
    own page flow instead — see page_ask). An earlier build rendered
    the heading, history and form inside the panel on every run,
    closed or not, so a full 'Ask about the numbers' section sat in
    every page's flow after its real content — after the Leadership
    downloads on Page 10. Now a closed
    drawer leaves only the state marker in the panel container, and
    each page's flow ends with its own last block. The marker is
    rendered on every run, open or closed, so the CSS transition
    still has an element to run on in both directions."""
    _open = bool(st.session_state.get("ask_chat_open", False))
    _on_ask_page = st.session_state.get("page_nav") == "9. If you have a question"
    with st.container(key="askchat_panel_wrap"):
        st.markdown(f'<div class="{"askchat-open" if _open else "askchat-closed"}"></div>',
                    unsafe_allow_html=True)
        if _open and not _on_ask_page:
            _chat_contents("chat_form")
    with st.container(key="askchat_btn_wrap"):
        st.button("\u2715 Close" if _open else "Have a question? Ask", key="ask_chat_toggle",
                  on_click=_toggle_chat)

def chartjs_chart(frame_id, config, height=360, js_replacements=None, aria_label="Chart"):
    """Render one Chart.js chart in a self-contained component frame.

    The chart is always an added picture: the same figures are already in a
    table or in the words beside it. If Chart.js cannot load, a watchdog hides
    this frame so the page never shows a broken blank chart. The shared
    defaults keep every chart in the app's layered-blue palette, with readable
    type and restrained ticks. Animation is switched off for readers who ask
    their device to reduce motion. The canvas carries a one-line text
    description of the chart (role="img" + aria-label), and every Chart.js
    chart in the app has a plain-words hover tooltip with the exact figure.
    """
    config_json = json.dumps(config)
    for token, js in (js_replacements or {}).items():
        config_json = config_json.replace(json.dumps(token), js)
    html = r"""
<div id="__ID__-wrap" style="position:relative;width:100%;height:__HEIGHT__px;">
  <canvas id="__ID__" role="img" aria-label="__ARIA__"></canvas>
</div>
<script>
  window['__ID__Watchdog'] = setTimeout(function () {
    if (!window['__ID__OK']) {
      var wrap = document.getElementById('__ID__-wrap');
      if (wrap) wrap.style.display = 'none';
    }
  }, 7000);
</script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script>
(function () {
  try {
    if (!window.Chart) throw new Error('Chart.js did not load');
    Chart.defaults.font.family = 'Arial, sans-serif';
    Chart.defaults.font.size = 13;
    Chart.defaults.color = '#33475e';
    Chart.defaults.borderColor = 'rgba(51, 71, 94, 0.16)';
    var reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    var config = __CONFIG__;
    config.options = config.options || {};
    config.options.responsive = true;
    config.options.maintainAspectRatio = false;
    config.options.animation = reduced ? false : (config.options.animation || {duration: 550, easing: 'easeOutQuart'});
    new Chart(document.getElementById('__ID__'), config);
    window['__ID__OK'] = true;
  } catch (e) {
    var wrap = document.getElementById('__ID__-wrap');
    if (wrap) wrap.style.display = 'none';
  }
})();
</script>
"""
    components.html(html.replace("__ID__", frame_id).replace("__HEIGHT__", str(height))
                    .replace("__ARIA__", aria_label).replace("__CONFIG__", config_json),
                    height=height + 10)

D3_URL = "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"

# Chart.js click-to-pin readout (third review, rule G3): a clickable
# chart's answer shows ON the chart. Clicking a bar stores the readout
# text on the chart (chart.$pinText, set by the chart's own onClick
# replacement below); this plugin draws it in a box inside the chart
# area, wrapped to fit — it never lives only in a line under the chart.
PIN_PLUGIN_JS = r"""
{
  id: 'pinReadout',
  afterDatasetsDraw: function(chart) {
    if (!chart.$pinText) return;
    var ctx = chart.ctx, area = chart.chartArea;
    var maxW = Math.min(area.right - area.left - 16, 560);
    ctx.save();
    ctx.font = '700 13.5px Arial, sans-serif';
    var words = String(chart.$pinText).split(' '), lines = [], cur = '';
    words.forEach(function(wd) {
      var t = cur ? cur + ' ' + wd : wd;
      if (cur && ctx.measureText(t).width > maxW - 22) { lines.push(cur); cur = wd; }
      else cur = t;
    });
    if (cur) lines.push(cur);
    var widest = 0;
    lines.forEach(function(l){ widest = Math.max(widest, ctx.measureText(l).width); });
    var w = Math.min(maxW, widest + 22), h = lines.length * 18 + 14;
    var x = area.left + 8, y = area.top + 8;
    ctx.fillStyle = '#eef4fb'; ctx.strokeStyle = '#14497e'; ctx.lineWidth = 2;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, 6); else ctx.rect(x, y, w, h);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#1f2a37'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    lines.forEach(function(l, i){ ctx.fillText(l, x + 11, y + 16 + i * 18); });
    ctx.restore();
  }
}
"""

PIN_CLICK_MONEY_JS = r"""
function(evt, elements, chart) {
  if (!elements || !elements.length) return;
  var el = elements[0];
  var v = chart.data.datasets[el.datasetIndex].data[el.index];
  var lbl = chart.data.labels[el.index];
  if (Array.isArray(lbl)) lbl = lbl.join(' ');
  chart.$pinText = lbl + ': $' + Math.round(Number(v)).toLocaleString('en-US');
  chart.update();
}
"""

def d3_component(frame_id, data, js_fn, height=360, aria_label="Chart"):
    """Render one D3 chart in a self-contained component frame, following
    the D3 Visualizations and Web Accessibility skills: the chart is an
    added picture (the same figures are always in a table or in the words
    beside it, so nothing is lost if it cannot load); the frame carries a
    text description for screen readers (role="img" + aria-label); key
    values are labeled directly on the chart rather than left to axes;
    and meaning is never carried by color alone — bars carry their words
    as well as their colors. If D3 cannot load, a watchdog hides the
    frame so the page never shows a broken blank chart. Animation is
    switched off for readers who ask their device to reduce motion.
    The data handed to the chart is also kept in session state (invisible)
    so the build's tests can check exactly what each chart was fed."""
    st.session_state.setdefault("_viz_data", {})[frame_id] = data
    st.session_state.setdefault("_viz_heights", {})[frame_id] = height
    html = r"""
<div id="__ID__-wrap" role="img" aria-label="__ARIA__" style="position:relative;width:100%;height:__HEIGHT__px;font-family:Arial,sans-serif;color:#1f2a37;"></div>
<script>
  window['__ID__Watchdog'] = setTimeout(function () {
    if (!window['__ID__OK']) {
      var wrap = document.getElementById('__ID__-wrap');
      if (wrap) wrap.style.display = 'none';
    }
  }, 7000);
</script>
<script src="__D3URL__"></script>
<script>
(function () {
  try {
    if (!window.d3) throw new Error('D3 did not load');
    var reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    var root = document.getElementById('__ID__-wrap');
    (__FN__)(__DATA__, root, reduced, window.d3);
    window['__ID__OK'] = true;
  } catch (e) {
    var wrap = document.getElementById('__ID__-wrap');
    if (wrap) wrap.style.display = 'none';
  }
})();
</script>
"""
    html = (html.replace("__ID__", frame_id).replace("__HEIGHT__", str(height))
                .replace("__ARIA__", aria_label).replace("__D3URL__", D3_URL)
                .replace("__DATA__", json.dumps(data)).replace("__FN__", js_fn))
    components.html(html, height=height + 10)

# The gap in one picture (Overview): a true waterfall — starting gap, the
# fair-reason step coming off it, and what is left over, with the fix cost
# attached to the final step.
WATERFALL_JS = r"""
function(data, root, reduced, d3) {
  var W = root.clientWidth || 960, H = 250;
  var m = {t: 26, r: 20, b: 64, l: 46};
  var steps = data.steps;
  // The answer box comes FIRST in the frame — at the TOP of the
  // chart, inside its border, above the bars — so a clicked bar's
  // answer is part of the chart itself, never a line underneath it
  // that a reader has to scroll to find. It opens showing the FIRST
  // step's answer; clicking a bar, hovering it, or keyboard-focusing
  // it puts that step's answer in the box (see showAnswer below).
  var answerBox = d3.select(root).append('div')
    .attr('class', 'wf-answer')
    .style('margin-bottom', '10px')
    .style('background', '#eef4fb')
    .style('border', '2px solid #14497e')
    .style('border-radius', '8px')
    .style('padding', '8px 12px')
    .style('font-size', '14px')
    .style('line-height', '1.4')
    .style('color', '#1f2a37')
    .style('box-sizing', 'border-box')
    .style('height', '62px')
    .style('display', 'flex').style('align-items', 'center')
    .text(steps[0].meaning || '');
  var svg = d3.select(root).append('svg')
    .attr('width', W).attr('height', H)
    .attr('role', 'img').attr('aria-label', data.aria);
  var x = d3.scaleBand().domain(steps.map(function(s){ return s.label; }))
    .range([m.l, W - m.r]).padding(0.34);
  // The scale must cover NEGATIVE steps too: when the fair reasons explain
  // more than the whole starting gap, the leftover runs below zero, and a
  // [0, max] domain drew that bar off the bottom of the picture with its
  // label on top of the fix-cost note. The domain now runs from below the
  // lowest step to above the highest, with headroom at both ends, and a
  // zero line is drawn so a bar hanging below it reads correctly.
  var lo = Math.min(0, d3.min(steps, function(s){ return Math.min(s.start, s.end); }));
  var hi = Math.max(0, d3.max(steps, function(s){ return Math.max(s.start, s.end); }));
  var span = Math.max(hi - lo, 1);
  var y = d3.scaleLinear().domain([lo - span * 0.10, hi + span * 0.16]).range([H - m.b, m.t]);
  svg.append('g').attr('transform', 'translate(0,' + (H - m.b) + ')')
    .call(d3.axisBottom(x))
    .selectAll('text').style('font-size', '13px').style('fill', '#33475e');
  svg.append('g').attr('transform', 'translate(' + m.l + ',0)')
    .call(d3.axisLeft(y).ticks(5).tickFormat(function(v){ return v + '%'; }))
    .selectAll('text').style('font-size', '12px').style('fill', '#33475e');
  svg.append('line')
    .attr('x1', m.l).attr('x2', W - m.r)
    .attr('y1', y(0)).attr('y2', y(0))
    .attr('stroke', '#33475e').attr('stroke-width', 1);
  function barTop(s) { return y(Math.max(s.start, s.end)); }
  function barHeight(s) { return Math.max(Math.abs(y(s.start) - y(s.end)), 1); }
  for (var i = 0; i < steps.length - 1; i++) {
    var cur = steps[i], nxt = steps[i + 1];
    var fromLevel = (cur.kind === 'float') ? cur.start : cur.end;
    svg.append('line')
      .attr('x1', x(cur.label) + x.bandwidth()).attr('x2', x(nxt.label))
      .attr('y1', y(fromLevel)).attr('y2', y(nxt.end))
      .attr('stroke', '#66788d').attr('stroke-dasharray', '4 3');
  }
  var bars = svg.selectAll('rect.step').data(steps).enter().append('rect')
    .attr('class', 'step')
    .attr('x', function(s){ return x(s.label); })
    .attr('width', x.bandwidth())
    .attr('fill', function(s){ return s.color; })
    .attr('stroke', '#33475e').attr('stroke-width', 0.5);
  if (reduced) {
    bars.attr('y', barTop).attr('height', barHeight);
  } else {
    bars.attr('y', barTop).attr('height', 1)
      .transition().duration(600).ease(d3.easeCubicOut)
      .attr('y', barTop)
      .attr('height', barHeight);
  }
  // Value labels sit above their bar — except a total bar that ends below
  // zero: there is no room above it that is not the zero line itself, so
  // its label sits inside the bar, just under the zero line, in white.
  svg.selectAll('text.val').data(steps).enter().append('text')
    .attr('class', 'val')
    .attr('x', function(s){ return x(s.label) + x.bandwidth() / 2; })
    .attr('y', function(s){ return (s.kind === 'total' && s.end < 0) ? y(0) + 17 : barTop(s) - 8; })
    .attr('text-anchor', 'middle')
    .style('font-size', '14px').style('font-weight', '700')
    .style('fill', function(s){ return (s.kind === 'total' && s.end < 0) ? '#ffffff' : '#1f2a37'; })
    .text(function(s){ return s.vlabel; });
  // Interactivity: the answer box at the top of the chart (created
  // above, before the SVG). The last step's answer carries its note
  // — the fix cost, or that there is nothing to fix — inside its
  // meaning, so the note lives in the box when the last bar is
  // chosen, never as a loose line floating over or under the picture
  // (and never as text inside the SVG, where it used to land on top
  // of the leftover bar's label whenever the leftover ran negative).
  // A <title> on each bar carries the same words for pointer hover.
  bars.append('title').text(function(s){ return s.meaning || s.label; });
  bars.attr('tabindex', 0);
  function showAnswer(s) { answerBox.text(s.meaning || ''); }
  bars.on('click', function(event, s){ showAnswer(s); })
      .on('mouseover', function(event, s){ showAnswer(s); })
      .on('focus', function(event, s){ showAnswer(s); });
}
"""

# Flagged groups (Fair Pay): horizontal bars, biggest first. Every bar
# carries its gap AND its word in words ('Fix the pay' / 'Write down the
# reason' / 'Explained' / 'Needs a look') printed beside it — the meaning
# never rides on the color alone. The data covers EVERY group the check
# measured, not just the ones at or above the standard 5% line (the bars
# shown are the biggest ones; the rest are counted, not drawn) — so the
# 4% / 5% / 6% choice above the chart genuinely recounts at every
# setting: only bars at or above the chosen line are drawn, and the
# count line counts groups at or above the line among ALL measured groups
# (the app hands the counts over as data.counts / data.total, worked out
# from the full set). Clicking a bar (or focusing it and pressing Enter)
# shows that group's detail in the panel beside the chart;
# hovering a bar shows the same detail as a tooltip.
FLAG_BARS_JS = r"""
function(data, root, reduced, d3) {
  // Rows arrive either as one flat list (data.rows — a single
  // untitled block) or as labeled blocks (data.blocks), drawn one
  // after another in the SAME chart, under one 4/5/6 choice and
  // one click panel. The layout below flattens the blocks into one
  // row list with a worked-out top for every row and every title.
  var blocks = data.blocks || [{ title: null, rows: data.rows }];
  var rows = [];
  var rowBlock = [];
  blocks.forEach(function(b, bi){ b.rows.forEach(function(r){ rows.push(r); rowBlock.push(bi); }); });
  var W = root.clientWidth || 960;
  // Layout: the chart on the left, the click answer in a panel BESIDE
  // it on the right — never in a line below the chart that a reader
  // has to scroll to find after clicking.
  var layout = d3.select(root).append('div')
    .style('display', 'flex').style('gap', '16px').style('align-items', 'flex-start');
  var left = layout.append('div').style('flex', '1 1 auto').style('min-width', '0');
  // The answer column: the box sits BESIDE the clicked line, level
  // with that row, and moves with whichever row is clicked — never
  // fixed at the top, where a click far down looked like nothing
  // happened. There is no placeholder box: the bold-italic click
  // line above the chart already says what to do, so the figures
  // box appears only once a bar is clicked.
  var answerCol = layout.append('div')
    .style('flex', '0 0 272px').style('position', 'relative');
  var panel = answerCol.append('div')
    .attr('class', 'flag-answer')
    .style('display', 'none')
    .style('position', 'absolute').style('left', '0').style('right', '0')
    .style('top', '0')
    .style('background', '#eef4fb')
    .style('border', '2px solid #14497e').style('border-radius', '8px')
    .style('padding', '10px 12px').style('font-size', '13.5px')
    .style('line-height', '1.45').style('color', '#1f2a37');
  var chartW = Math.max(W - 288, 320);
  // Text measuring: canvas where the browser offers it, a
  // per-character estimate where it does not. Every layout decision
  // below is made from measured widths, so nothing is placed by a
  // guessed constant that the real labels can outgrow.
  var mctx = null;
  try { mctx = document.createElement('canvas').getContext('2d'); } catch (e) { mctx = null; }
  function measure(t, font) {
    if (mctx) { mctx.font = font; return mctx.measureText(t).width; }
    return t.length * 7.0;
  }
  var FONT = '12.5px Arial, sans-serif';
  // Every drawn bar is a group paid LESS, so its gap is worded that
  // way — '14.4% less', never a bare percentage a reader has to
  // guess the direction of. (A below-line row, never drawn, could
  // run the other way; it is worded 'more' so its detail stays true.)
  function gapWords(gap) {
    return gap >= 0 ? gap.toFixed(1) + '% less'
                    : Math.abs(gap).toFixed(1) + '% more';
  }
  var ctl = left.append('div')
    .style('margin', '2px 0 6px 0').style('font-size', '13px').style('color', '#1f2a37');
  // The count line inside the chart. Where the page hands the line
  // over, the choice buttons above the chart already say what the
  // line is, so inside the chart only the count stands.
  if (data.line == null) ctl.append('span').text('Flag line: ');
  // Where the page picks the line itself it hands the pick over as
  // data.line (the Fair Pay merged chart does — the app sizes that
  // chart's frame from the line, so the line has to be the app's own
  // value, not one kept inside this frame). Where no line is handed
  // over (the Your-numbers chart), the chart carries its own slider
  // and applyLine reads it instead.
  var slider = null;
  if (data.line == null) {
    slider = ctl.append('input')
      .attr('type', 'range').attr('min', 4).attr('max', 6).attr('step', 1).attr('value', 5)
      .attr('aria-label', 'Flag line, in percent')
      .style('vertical-align', 'middle').style('margin', '0 8px').style('width', '130px');
  }
  var lineVal = (data.line == null)
    ? ctl.append('span').style('font-weight', '700') : null;
  var countTxt = ctl.append('span')
    .style('margin-left', (data.line == null) ? '14px' : '0');
  if (data.clickLine) {
    ctl.append('div')
      .style('font-weight', '700').style('font-style', 'italic')
      .style('font-size', '15.2px').style('line-height', '1.4')
      .style('margin', '3px 0 2px 0')
      .text(data.clickLine);
  }
  // Each row is TWO lines: the group's name on its own line, the bar
  // under it. A name is start-anchored at the left edge and measured
  // before it is drawn, so a full family name always fits — row
  // labels are never clipped at either edge, at any frame width.
  var rowH = 46, top = 4;
  // A block title with its one-line explanation under it takes a
  // taller title band than a bare title.
  function titleBand(b) { return b.title ? (b.subtitle ? 62 : 28) : 0; }
  // Provisional positions for every row and title, computed as if
  // all rows were drawn. applyLine() re-lays the chart out for the
  // rows at or above the picked flag line — the only rows ever
  // drawn — and these first positions are replaced before the
  // reader sees the chart.
  var rowY = [], titleY = [];
  var _yy = top;
  blocks.forEach(function(b, bi){
    if (b.title) { titleY.push({ text: b.title, sub: b.subtitle || null, y: _yy, block: bi }); _yy += titleBand(b); }
    b.rows.forEach(function(){ rowY.push(_yy); _yy += rowH; });
  });
  var H = _yy + 8;
  // The value labels sit beside their bar's end, so the plot stops
  // short of the right edge by the widest value label (measured, not
  // guessed) plus a margin — and the reserve is capped so the plot
  // itself always keeps more than half the chart.
  var valW = 0;
  rows.forEach(function(r){
    valW = Math.max(valW, measure(gapWords(r.gap) + ' \u2014 ' + r.action, FONT));
  });
  // The floor is low on purpose: with '% less' in every value label
  // the widest label is long, and at a narrow frame the plot must
  // give way so the label still fits inside the frame whole.
  var plotR = Math.max(chartW - valW - 14, 40);
  var svg = left.append('svg')
    .attr('width', chartW).attr('height', H)
    .attr('role', 'img').attr('aria-label', data.aria);
  var readout = panel;
  var maxGap = d3.max(rows, function(r){ return r.gap; }) || 1;
  // The scale starts at zero and there is NO vertical axis line:
  // every drawn bar is at or above the picked line (4% or bigger),
  // so a zero line would only strike through the group names, which
  // start at the same left edge as the bars. Names and bars share
  // x=0; nothing vertical crosses any text.
  var x = d3.scaleLinear().domain([0, Math.max(maxGap * 1.05, 1)]).range([0, plotR]);
  var barEls = [], labEls = [], nameEls = [], hitRows = [], titleEls = [];
  function detail(r) {
    var group = r.everyone
      ? r.family + ' \u2014 everyone at Level ' + r.level + ' in ' + r.family
      : r.label;
    return group + ': gap ' + gapWords(r.gap) + ' \u2014 labeled \u2018' + r.action +
      '\u2019 \u2014 ' + r.people + ' people in the group.';
  }
  titleY.forEach(function(t){
    var tel = svg.append('text')
      .attr('x', 0).attr('y', t.y + 19)
      .style('font-size', '13.5px').style('font-weight', '700').style('fill', '#14497e')
      .style('pointer-events', 'none')
      .text(t.text);
    var sel = null;
    if (t.sub) {
      // The explanation is handed over pre-split into two lines so
      // the title band is a fixed height the page can size the frame
      // from; the type shrinks a little rather than clip if a line
      // is wider than a narrow frame.
      var subLines = Array.isArray(t.sub) ? t.sub : [t.sub];
      var subPx = 12;
      var widest = Math.max.apply(null, subLines.map(function(l){ return measure(l, '12px Arial, sans-serif'); }));
      if (widest > chartW - 4) subPx = Math.max(9.5, Math.floor(120 * (chartW - 4) / widest) / 10);
      sel = svg.append('text')
        .attr('x', 0).attr('y', t.y + 37)
        .style('font-size', subPx + 'px').style('fill', '#33475e')
        .style('pointer-events', 'none');
      subLines.forEach(function(l, li){
        sel.append('tspan').attr('x', 0).attr('dy', li === 0 ? 0 : 16).text(l);
      });
    }
    titleEls.push({ el: tel, sub: sel, block: t.block });
  });
  rows.forEach(function(r, i) {
    var gy = rowY[i];
    // The group's name, on its own line. If a name is somehow wider
    // than the whole chart, its type shrinks to fit — it still never
    // clips.
    var labPx = 12.5;
    var lw = measure(r.label, FONT);
    if (lw > chartW - 4) labPx = Math.max(10, Math.floor(125 * (chartW - 4) / lw) / 10);
    var nameEl = svg.append('text')
      .attr('x', 0).attr('y', gy + 13)
      .style('font-size', labPx + 'px').style('fill', '#1f2a37')
      .style('pointer-events', 'none')
      .text(r.label);
    nameEls.push(nameEl);
    var barY = gy + 20;
    var bar = svg.append('rect')
      .attr('x', 0).attr('y', barY)
      .attr('height', 18)
      .attr('fill', r.color).attr('stroke', '#33475e').attr('stroke-width', 0.5);
    bar.append('title').text(detail(r));
    if (reduced) { bar.attr('width', Math.max(x(r.gap), 1)); }
    else {
      bar.attr('width', 1).transition().duration(550).ease(d3.easeCubicOut)
        .attr('width', Math.max(x(r.gap), 1));
    }
    // The value label sits directly after its bar's end, so the row
    // reads as one line: name, bar, then its gap and label.
    var vtext = gapWords(r.gap) + ' \u2014 ' + r.action;
    var lab = svg.append('text')
      .attr('x', Math.max(x(r.gap), 1) + 8).attr('y', barY + 13).attr('text-anchor', 'start')
      .style('font-size', '12.5px').style('fill', '#1f2a37')
      .style('pointer-events', 'none');
    lab.append('tspan').style('font-weight', '700').text(gapWords(r.gap));
    lab.append('tspan').text(' \u2014 ' + r.action);
    barEls.push(bar); labEls.push(lab);
    hitRows.push({ r: r, gy: gy, bar: bar });
  });
  // The click target is a transparent hit rect over the WHOLE row —
  // name, bar and value label — painted last, on top of everything.
  // A mouse click anywhere on the row lands on it and updates the
  // panel, exactly as keyboard Enter on the same rect does; the text
  // elements carry pointer-events:none as a second guarantee, so no
  // label can ever swallow a click meant for the bar.
  var selectedIdx = -1;
  var curRowY = rowY.slice();
  function showAnswer(i) {
    selectedIdx = i;
    var h = hitRows[i];
    panel.style('display', 'block')
      .style('font-weight', '400').style('font-style', 'normal')
      .text(detail(h.r));
    var svgTop = svg.node().offsetTop || 0;
    var topPx = svgTop + (curRowY[i] >= 0 ? curRowY[i] : 0);
    var layoutH = layout.node().clientHeight || 0;
    var maxTop = layoutH ? Math.max(0, layoutH - 104) : topPx;
    panel.style('top', Math.min(topPx, maxTop) + 'px');
  }
  var hitG = svg.append('g');
  hitRows.forEach(function(h, hi) {
    var hit = hitG.append('rect')
      .attr('class', 'hit');
    h.hit = hit;
    hit
      .attr('x', 0).attr('y', h.gy).attr('width', chartW).attr('height', rowH)
      .attr('fill', '#ffffff').attr('opacity', 0).style('pointer-events', 'all')
      .attr('tabindex', 0).attr('role', 'button')
      .attr('aria-label', detail(h.r) + ' Press Enter to see the detail beside this line.')
      .style('cursor', 'pointer');
    hit.append('title').text(detail(h.r));
    hit.on('click', function(){ showAnswer(hi); })
      .on('keydown', function(event){
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); showAnswer(hi); }
      })
      .on('mouseover', function(){ h.bar.attr('stroke-width', 2); })
      .on('mouseout', function(){ h.bar.attr('stroke-width', 0.5); });
  });
  function applyLine() {
    var line = (data.line != null) ? +data.line : +slider.property('value');
    if (lineVal) lineVal.text(line + '%');
    // ONLY the groups at or above the picked line are drawn. An
    // earlier build drew every measured group and greyed the ones
    // under the line — but a greyed bar still carried its triage
    // label ('Fix the pay' on a 3.0% bar at the 5% line), which
    // contradicted the flag rule the chart exists to show. Now the
    // chart is re-laid-out for the picked line: below-line rows and
    // any block left empty are removed from the drawing entirely,
    // the remaining rows close up, and the chart's height follows.
    var vis = rows.map(function(r){ return r.gap >= line; });
    var drawn = 0;
    var y = top;
    var newRowY = new Array(rows.length).fill(-1);
    var newTitleY = {};
    blocks.forEach(function(b, bi) {
      var anyVis = rows.some(function(r, i){ return rowBlock[i] === bi && vis[i]; });
      if (!anyVis) return;
      if (b.title) { newTitleY[bi] = y; y += titleBand(b); }
      rows.forEach(function(r, i) {
        if (rowBlock[i] === bi && vis[i]) { newRowY[i] = y; y += rowH; drawn++; }
      });
    });
    var newH = y + 8;
    svg.attr('height', newH);
    curRowY = newRowY;
    titleEls.forEach(function(t) {
      if (newTitleY[t.block] == null) {
        t.el.style('display', 'none');
        if (t.sub) t.sub.style('display', 'none');
      } else {
        t.el.style('display', null).attr('y', newTitleY[t.block] + 19);
        if (t.sub) t.sub.style('display', null).attr('y', newTitleY[t.block] + 37);
      }
    });
    rows.forEach(function(r, i) {
      var els = [barEls[i], labEls[i], nameEls[i], hitRows[i].hit];
      if (!vis[i]) {
        els.forEach(function(el){ if (el) el.style('display', 'none'); });
        return;
      }
      var gy = newRowY[i];
      els.forEach(function(el){ if (el) el.style('display', null); });
      // The surviving rows glide to their new places (one
      // retargetable transition, the app's ease-out curve) instead
      // of jumping; with reduced motion they simply land there.
      if (reduced) {
        nameEls[i].attr('y', gy + 13);
        barEls[i].attr('y', gy + 20);
        labEls[i].attr('y', gy + 33);
      } else {
        nameEls[i].transition().duration(300).ease(d3.easeCubicOut).attr('y', gy + 13);
        barEls[i].transition().duration(300).ease(d3.easeCubicOut).attr('y', gy + 20);
        labEls[i].transition().duration(300).ease(d3.easeCubicOut).attr('y', gy + 33);
      }
      barEls[i].attr('fill', r.color);
      labEls[i].style('opacity', 1);
      if (hitRows[i].hit) hitRows[i].hit.attr('y', gy);
    });
    // The count is over EVERY group the check measured, not just the
    // bars on screen: where the app handed over counts worked out
    // from the full set (data.counts / data.total), use those;
    // otherwise count the drawn bars. When some at-or-above groups
    // were not handed over to be drawn, the line says so.
    var total = (data.total != null) ? data.total : rows.length;
    var count = (data.counts && data.counts[line] != null) ? data.counts[line] : drawn;
    var txt = count + ' of ' + total + ' groups have a leftover gap of ' + line + '% or bigger';
    // The merged picture carries both checks, so the count line says
    // how the total splits — how many from the sex check and how
    // many by race — at whichever line is picked. The split counts
    // come from the app (data.splitCounts), worked out from the
    // active dataset the same way as the merged count.
    if (data.splitCounts && data.splitCounts.sex && data.splitCounts.race
        && data.splitCounts.sex[line] != null && data.splitCounts.race[line] != null) {
      txt += ' \u2014 ' + data.splitCounts.sex[line] +
        ' from the sex check (women versus men) and ' +
        data.splitCounts.race[line] + ' by race';
    }
    txt += '.';
    if (drawn < count) txt += ' Showing the ' + drawn + ' biggest of them.';
    countTxt.text(txt);
    // The answer box stays beside its row when the line changes; if
    // that row is no longer drawn, the box goes away again — there
    // is no placeholder to fall back to.
    if (selectedIdx >= 0) {
      if (curRowY[selectedIdx] >= 0) { showAnswer(selectedIdx); }
      else {
        selectedIdx = -1;
        panel.style('display', 'none').style('top', '0').text('');
      }
    }
  }
  if (slider) slider.on('input', applyLine);
  applyLine();
}

"""

# The combined race chart (Fair Pay): ONE chart, four labeled blocks —
# women versus men, then by race for everyone, women and men — no
# switching. A zero line runs through every block (level with the
# whole at 0.0%); clicking a bar shows that group's figures in the panel
# beside the chart. A group with too few people is hatched and worded,
# never given a shaky number.
RACE_COMBINED_JS = r"""
function(data, root, reduced, d3) {
  var blocks = data.blocks;
  var W = root.clientWidth || 960;
  // Text measuring: canvas where the browser offers it, a
  // per-character estimate where it does not.
  var mctx = null;
  try { mctx = document.createElement('canvas').getContext('2d'); } catch (e) { mctx = null; }
  function measure(t, font) {
    if (mctx) { mctx.font = font; return mctx.measureText(t).width; }
    return t.length * 7.0;
  }
  var FONT = '12.5px Arial, sans-serif';
  // The label column is measured from the longest group name in ANY
  // block, so a name always fits whole; the right reserve only has to
  // hold the short value labels ('0.1%', '-0.3%'), so the plot keeps
  // the rest of the width.
  var labelW = 120;
  blocks.forEach(function(b){ b.rows.forEach(function(r){
    labelW = Math.max(labelW, Math.ceil(measure(r.group, FONT)) + 22);
  }); });
  var rightPad = Math.max(56, Math.ceil(measure('0.0%', FONT)) + 22);
  // Layout: the chart on the left, the click answer in a panel BESIDE
  // it on the right — never in a line below the chart.
  var layout = d3.select(root).append('div')
    .style('display', 'flex').style('gap', '16px').style('align-items', 'flex-start');
  var left = layout.append('div').style('flex', '1 1 auto').style('min-width', '0');
  var panel = layout.append('div')
    .style('flex', '0 0 248px').style('background', '#eef4fb')
    .style('border', '2px solid #14497e').style('border-radius', '8px')
    .style('padding', '10px 12px').style('font-size', '13.5px')
    .style('line-height', '1.45').style('color', '#1f2a37')
    .style('min-height', '60px')
    .style('font-weight', '700').style('font-style', 'italic')
    .text('Click a bar \u2014 that group\u2019s figures show here.');
  var chartW = Math.max(W - 264, 320);
  // Geometry: each block is its title line plus one row per group,
  // stacked down the chart — all four blocks on screen at once, no
  // switching. Row tops are worked out block by block.
  var titleH = 26, rowH = 36, blockGap = 8;
  var H = 30;
  blocks.forEach(function(b){ H += titleH + b.rows.length * rowH + blockGap; });
  var svg = left.append('svg')
    .attr('width', chartW).attr('height', H)
    .attr('role', 'img').attr('aria-label', data.aria);
  var defs = svg.append('defs');
  var pat = defs.append('pattern').attr('id', 'toofew').attr('width', 7).attr('height', 7)
    .attr('patternUnits', 'userSpaceOnUse').attr('patternTransform', 'rotate(45)');
  pat.append('rect').attr('width', 7).attr('height', 7).attr('fill', '#e8edf2');
  pat.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', 7)
    .attr('stroke', '#8394a5').attr('stroke-width', 2.5);
  var readout = panel;
  function detailFor(r) {
    if (!r.shown) return r.group + ': too few people to judge (' + r.n + ' people) \u2014 the check gives no number for a group this small.';
    if (r.gap === 0) return r.group + ': leftover gap 0.0% compared with ' + r.against + ' \u2014 ' + r.n + ' people, middle pay ' + r.median + ' \u2014 level with the whole, once fair reasons are held equal.';
    return r.group + ': leftover gap ' + (r.gap > 0 ? '+' : '') + r.gap.toFixed(1) +
      '% compared with ' + r.against + ' \u2014 ' + r.n + ' people, middle pay ' + r.median + ' \u2014 ' +
      (r.gap > 0 ? 'paid less once fair reasons are held equal.' : 'paid more once fair reasons are held equal.');
  }
  var maxAbs = 0;
  blocks.forEach(function(b){ b.rows.forEach(function(r){ if (r.shown) maxAbs = Math.max(maxAbs, Math.abs(r.gap)); }); });
  maxAbs = Math.max(maxAbs * 1.25, 1.0);
  var x = d3.scaleLinear().domain([-maxAbs, maxAbs]).range([labelW, chartW - rightPad]);
  var zeroX = x(0);
  // The zero line runs through every block: zero means level with
  // the whole (the company as a whole, or women / men as a whole in
  // their blocks; men in the first block).
  svg.append('line').attr('x1', zeroX).attr('x2', zeroX).attr('y1', 4).attr('y2', H - 22)
    .attr('stroke', '#33475e').attr('stroke-width', 1.5);
  svg.append('text').attr('x', zeroX).attr('y', H - 5).attr('text-anchor', 'middle')
    .style('font-size', '11.5px').style('fill', '#33475e')
    .style('pointer-events', 'none')
    .text('0% = level with the company as a whole');
  var hitByGroup = {};
  var y = 4;
  blocks.forEach(function(b, bi) {
    svg.append('text').attr('class', 'rblock').attr('x', 0).attr('y', y + 17)
      .style('font-size', '13.5px').style('font-weight', '700').style('fill', '#14497e')
      .style('pointer-events', 'none').text(b.title);
    y += titleH;
    b.rows.forEach(function(r) {
      var rowTop = y;
      svg.append('text').attr('x', labelW - 10).attr('y', rowTop + rowH / 2 + 4)
        .attr('text-anchor', 'end').style('font-size', '12.5px').style('fill', '#1f2a37')
        .style('pointer-events', 'none').text(r.group);
      var bar = svg.append('rect').attr('class', 'rbar')
        .attr('stroke', '#33475e').attr('stroke-width', 0.5)
        .attr('y', rowTop + 5).attr('height', rowH - 12)
        .attr('fill', r.shown ? (r.gap >= 0 ? '#b1611a' : '#2563eb') : 'url(#toofew)');
      bar.append('title').text(detailFor(r));
      if (reduced || !r.shown) {
        bar.attr('x', r.shown && r.gap < 0 ? x(r.gap) : zeroX)
          .attr('width', r.shown ? Math.max(Math.abs(x(r.gap) - zeroX), 1) : 26);
      } else {
        bar.attr('x', zeroX).attr('width', 1)
          .transition().duration(600).ease(d3.easeCubicOut)
          .attr('x', r.gap >= 0 ? zeroX : x(r.gap))
          .attr('width', Math.max(Math.abs(x(r.gap) - zeroX), 1));
      }
      function labText(r2) {
        if (!r2.shown) return 'too few to judge';
        return r2.gap.toFixed(1) + '%';
      }
      // A negative bar's label sits left of its bar only when the
      // whole label clears the group-name column; otherwise it sits
      // right of the zero line. A too-few label starts right of its
      // hatch mark and is pulled back inside the frame when it would
      // run off the right edge. So a value label never sits on top
      // of a group name, at any frame width.
      function labLeft(r2) {
        return r2.gap < 0 && r2.shown && (x(r2.gap) - 8 - measure(labText(r2), FONT) >= labelW + 2);
      }
      var lab = svg.append('text').attr('class', 'rlab')
        .attr('y', rowTop + rowH / 2 + 4)
        .style('font-size', '12.5px').style('pointer-events', 'none')
        .style('fill', r.shown ? '#1f2a37' : '#5b6b7c')
        .style('font-style', r.shown ? 'normal' : 'italic')
        .text(labText(r));
      if (!r.shown) {
        var sx = zeroX + 34;
        var w = measure(labText(r), FONT);
        if (sx + w > chartW - 4) sx = Math.max(chartW - 4 - w, labelW + 4);
        lab.attr('x', sx);
      } else if (r.gap >= 0) {
        lab.attr('x', x(r.gap) + 8);
      } else if (labLeft(r)) {
        lab.attr('x', x(r.gap) - 8).attr('text-anchor', 'end');
      } else {
        lab.attr('x', zeroX + 8);
      }
      y += rowH;
    });
    y += blockGap;
  });
  // The click target is a transparent hit rect over each group's
  // whole row, painted last, on top of everything: a mouse click
  // anywhere on the row lands on it and updates the panel, exactly
  // as keyboard Enter on the same rect does; the text elements carry
  // pointer-events:none, so no label can ever swallow a click.
  var hitG = svg.append('g');
  y = 4;
  blocks.forEach(function(b, bi) {
    y += titleH;
    b.rows.forEach(function(r) {
      var hit = hitG.append('rect').attr('class', 'hit')
        .attr('x', 0).attr('y', y + 1)
        .attr('width', chartW).attr('height', rowH - 2)
        .attr('fill', '#ffffff').attr('opacity', 0).style('pointer-events', 'all')
        .attr('tabindex', 0).attr('role', 'button')
        .attr('aria-label', r.group + ' \u2014 press Enter to see this group\u2019s figures beside the chart.')
        .style('cursor', 'pointer');
      hit.append('title').text(detailFor(r));
      hit.on('click', function(){ readout.text(detailFor(r)); })
        .on('keydown', function(event){
          if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); readout.text(detailFor(r)); }
        });
      hitByGroup[bi + ':' + r.group] = hit;
      y += rowH;
    });
    y += blockGap;
  });
}
"""

# Where the money goes (Money View): a doughnut whose labels sit OUTSIDE
# the circle on leader lines, each with its name and its dollars. The ring
# turns slowly; the labels are recomputed every frame and never rotate
# themselves, so they stay upright and readable. The total sits in the
# centre and never moves. No turning at all under reduced motion.
DOUGHNUT_JS = r"""
function(data, root, reduced, d3) {
  var parts = data.parts;
  var W = root.clientWidth || 960, H = 440;
  // The outside labels (a name and its dollars on a leader line) need
  // room beside the ring. The long benefits name wraps onto two
  // lines (see labelLines below), so the layout canvas only needs to
  // be 880 units wide and the ring itself can be big: radius 0.34 of
  // the height, filling the frame instead of sitting small in pooled
  // blank. The svg is fitted into the frame through a viewBox, so
  // every label stays fully inside, left and right, at any width.
  var LW = Math.max(W, 880);
  var cx = LW / 2, cy = H / 2;
  var R = Math.min(LW, H) * 0.34;
  // The click readout sits ABOVE the ring (third review, rule G3):
  // the answer shows above the chart, never only in a line below it.
  var readout = d3.select(root).append('div')
    .style('text-align', 'center').style('font-size', '15.2px').style('font-weight', '700')
    .style('font-style', 'italic')
    .style('color', '#14497e').style('min-height', '21px').style('margin', '0 0 4px 0')
    .text('Click a slice to see that part\u2019s detail \u2014 it shows here, above the chart.');
  var svg = d3.select(root).append('svg')
    .attr('width', W).attr('height', Math.round(H * W / LW))
    .attr('viewBox', '0 0 ' + LW + ' ' + H)
    .attr('preserveAspectRatio', 'xMidYMid meet')
    .attr('role', 'img').attr('aria-label', data.aria);
  var pieGen = d3.pie().value(function(d){ return d.value; }).sort(null).padAngle(0.02);
  var arc = d3.arc().innerRadius(R * 0.62).outerRadius(R);
  var g = svg.append('g').attr('transform', 'translate(' + cx + ',' + cy + ')');
  var base = pieGen(parts);
  var paths = g.selectAll('path.slice').data(base).enter().append('path')
    .attr('class', 'slice')
    .attr('fill', function(d){ return d.data.color; })
    .attr('stroke', '#ffffff').attr('stroke-width', 2)
    .style('cursor', 'pointer');
  // Hover tooltip in plain words, and a click readout above the chart:
  // clicking a slice names that part, its dollars, and its share of the
  // true total cost.
  paths.append('title').text(function(d){
    return d.data.label + ' \u2014 ' + fmtMoney(d.data.value) + ' \u2014 ' +
      (100 * d.data.value / data.totalValue).toFixed(1) + '% of the true total cost.';
  });
  paths.on('click', function(event, d){
    readout.text(d.data.label + ' \u2014 ' + fmtMoney(d.data.value) + ' \u2014 ' +
      (100 * d.data.value / data.totalValue).toFixed(1) + '% of the true total cost.');
  });
  var lines = g.selectAll('polyline.lead').data(base).enter().append('polyline')
    .attr('class', 'lead').attr('fill', 'none').attr('stroke', '#57789f').attr('stroke-width', 1.2);
  var nameT = g.selectAll('text.nm').data(base).enter().append('text')
    .attr('class', 'nm').style('font-size', '12.5px').style('font-weight', '700').style('fill', '#1f2a37');
  var dlT = g.selectAll('text.dl').data(base).enter().append('text')
    .attr('class', 'dl').style('font-size', '12.5px').style('fill', '#1f2a37');
  var centre = svg.append('g').attr('transform', 'translate(' + cx + ',' + cy + ')');
  centre.append('text').attr('text-anchor', 'middle').attr('y', -2)
    .style('font-size', '23px').style('font-weight', '700').style('fill', '#14497e')
    .text(data.total);
  centre.append('text').attr('text-anchor', 'middle').attr('y', 18)
    .style('font-size', '12px').style('fill', '#33475e').text('true total cost');
  function fmtMoney(v){ return '$' + Math.round(v).toLocaleString('en-US'); }
  function labelLines(label) {
    // Wrap a long part name onto two lines so the ring can fill the
    // frame: 'Benefits, payroll taxes and' / 'other employer costs'.
    if (label.length <= 26) return [label];
    var words = label.split(' '), lines = [''];
    words.forEach(function(wd) {
      var cur = lines[lines.length - 1];
      if (cur && (cur + ' ' + wd).length > 26) lines.push(wd);
      else lines[lines.length - 1] = cur ? cur + ' ' + wd : wd;
    });
    return lines;
  }
  function posOf(d) {
    var mid = (d.startAngle + d.endAngle) / 2;
    var sx = Math.sin(mid), cyv = -Math.cos(mid);
    var p1 = [sx * (R + 3), cyv * (R + 3)];
    var p2 = [sx * (R + 24), cyv * (R + 24)];
    var side = sx >= 0 ? 1 : -1;
    var p3 = [p2[0] + side * 16, p2[1]];
    return { p1: p1, p2: p2, p3: p3, side: side };
  }
  function render(angle) {
    var arcs = pieGen.startAngle(angle).endAngle(angle + 2 * Math.PI)(parts);
    paths.data(arcs).attr('d', arc);
    // Label placement with collision handling: each label is one block
    // (the name line with its dollars line 15px under it, ~30px tall in
    // all). Blocks on the same side are sorted by height and pushed apart
    // to a minimum vertical separation, then kept inside the frame — so
    // two labels can never print over each other (the small Stock and
    // Overtime slices sit side by side and their labels used to touch).
    // A block's leader line ends at the block's resolved height, so the
    // line still points at its own label after the push.
    var MIN_GAP = 50, YLO = -(H / 2) + 40, YHI = (H / 2) - 48;
    var items = arcs.map(function(d){
      var p = posOf(d);
      return { d: d, p1: p.p1, p2: p.p2, x: p.p3[0], y: p.p3[1], side: p.side };
    });
    [1, -1].forEach(function(side){
      var col = items.filter(function(it){ return it.side === side; });
      col.sort(function(a, b){ return a.y - b.y; });
      for (var i = 1; i < col.length; i++) {
        if (col[i].y < col[i - 1].y + MIN_GAP) col[i].y = col[i - 1].y + MIN_GAP;
      }
      for (var j = col.length - 1; j >= 0; j--) {
        var cap = YHI - (col.length - 1 - j) * MIN_GAP;
        if (col[j].y > cap) col[j].y = cap;
        if (col[j].y < YLO) col[j].y = YLO;
      }
      col.sort(function(a, b){ return a.y - b.y; });
      for (var k = 1; k < col.length; k++) {
        if (col[k].y < col[k - 1].y + MIN_GAP) col[k].y = col[k - 1].y + MIN_GAP;
      }
    });
    var byArc = new Map(items.map(function(it){ return [it.d, it]; }));
    lines.data(arcs).attr('points', function(d){
      var it = byArc.get(d);
      return it.p1[0] + ',' + it.p1[1] + ' ' + it.p2[0] + ',' + it.p2[1] + ' ' + it.x + ',' + it.y;
    });
    nameT.data(arcs)
      .attr('x', function(d){ var it = byArc.get(d); return it.x + it.side * 5; })
      .attr('y', function(d){ return byArc.get(d).y - 1; })
      .attr('text-anchor', function(d){ return byArc.get(d).side > 0 ? 'start' : 'end'; })
      .each(function(d) {
        var it = byArc.get(d);
        var sel = d3.select(this);
        sel.selectAll('tspan').remove();
        labelLines(d.data.label).forEach(function(l, li) {
          sel.append('tspan')
            .attr('x', it.x + it.side * 5).attr('dy', li === 0 ? 0 : 15)
            .text(l);
        });
      });
    dlT.data(arcs)
      .attr('x', function(d){ var it = byArc.get(d); return it.x + it.side * 5; })
      .attr('y', function(d){ return byArc.get(d).y + 14 + (labelLines(d.data.label).length - 1) * 15; })
      .attr('text-anchor', function(d){ return byArc.get(d).side > 0 ? 'start' : 'end'; })
      .text(function(d){ return fmtMoney(d.data.value); });
  }
  render(0.5);
  if (!reduced) {
    var t0 = Date.now();
    var timer = d3.timer(function() {
      var elapsed = (Date.now() - t0) / 1000;
      render(0.5 + elapsed * 0.05);
      if (!document.body.contains(root)) { timer.stop(); }
    });
  }
}
"""

# ---------------------------------------------------------------------------
# The career ladder (Jobs page): ONE self-contained inline component.
#
# Three declared-component builds (Streamlit's declare-a-component
# route over ladder_component/) failed identically on Streamlit Cloud — the
# component iframe never executed, not even its static text — while
# every inline components.html visual in this app (the D3 and Chart.js
# charts, which travel as srcDoc inside the app protocol) renders fine
# live. So the ladder rides the channel that demonstrably works:
# components.html with the pinned three.js 0.160.0 ES-module build via
# importmap from jsDelivr — the pattern this ladder itself used live
# for days before the component experiment, and the one the Workforce
# Intelligence 3D scenes proved on the same deployment route.
#
# The component OWNS the job summary card. It is fed every step's bar
# AND every step's full description, built from the same arch rows the
# Jobs page used to render as a Streamlit block; clicking a bar lights
# the bar up and opens that step's description card directly under the
# bars, inside the component. There is no second description on the
# page and no separate level picker — the component is the picker.
# (The ladder_component/ folder is still in the repo, unreferenced.)
# ---------------------------------------------------------------------------

LADDER_ORDER = ["1", "2", "3", "4", "5A", "5B", "6", "7", "8"]
LADDER_SCENE_H = 380

def _ladder_step_payload(rows, step, no_stock=False):
    """One step's bar + full description, shaped exactly the way the
    Jobs page's description block used to render it from the same arch
    row: title and summary, the same-band note for the Level 5 pair,
    the years guide, the pay range, the bonus and stock lines, the
    work and the decisions it owns, the true-cost block (middle pay,
    bonus aim, the 32-cents load, the total — Operations Level 6 comes
    to $219,797 a year), skills, what doing the job well looks like,
    and the whole next-level block, whose readiness list is the
    standard list split on its separators."""
    row = rows.loc[step]
    lvl = int(row.level)
    bonus_amt = row.band_mid * row.bonus_target_pct / 100 if row.bonus_target_pct else 0
    pay_total = row.band_mid + bonus_amt
    load_amt = pay_total * (EFF_LOAD - 1)
    d = {
        "code": step, "label": f"L{step}", "mid": float(row.band_mid),
        "pay": fmt(row.band_mid),
        "title": f"{row.title_example} (Level {step})",
        "summary": row.jd_summary,
        "same_band": step in ("5A", "5B"),
        "experience": row.experience_guide,
        "band_min": fmt(row.band_min), "band_mid": fmt(row.band_mid),
        "band_max": fmt(row.band_max),
        "bonus": (f"{row.bonus_target_pct}%" if row.bonus_target_pct
                  else "None — starts at Level 5"),
        "stock": ("No stock awards in this file." if no_stock else
                  (f"{fmt(row.equity_guideline_low)} – {fmt(row.equity_guideline_high)}"
                   if lvl >= 6 else "None — starts at Level 6")),
        "stock_note": ("" if no_stock else
                       ("Stock awards are not guaranteed — some people at this level "
                        "get one and some do not." if lvl >= 6 else "")),
        "no_stock": bool(no_stock),
        "bonus_stock_caption": bool((not row.bonus_target_pct) or lvl < 6),
        "work": row.responsibilities, "decisions": row.decisions_owned,
        "cost_mid": fmt(row.band_mid),
        "cost_bonus_pct": (f"{row.bonus_target_pct}" if row.bonus_target_pct else ""),
        "cost_bonus": (fmt(bonus_amt) if row.bonus_target_pct else ""),
        "cost_load": fmt(load_amt),
        "cost_total": fmt(pay_total * EFF_LOAD),
        "load_cents": LOAD_TXT,
        "skills": row.skills, "success": row.success_looks_like,
        "next": None,
    }
    if step != "8":
        nxt_step = LADDER_ORDER[LADDER_ORDER.index(step) + 1]
        nxt = rows.loc[nxt_step]
        d["next"] = {
            "step": nxt_step,
            "this_resp": row.responsibilities, "next_resp": nxt.responsibilities,
            "exp_this": row.experience_guide, "exp_next": nxt.experience_guide,
            "criteria": [c for c in row.readiness_checklist.split("; ") if c],
            "development": row.development_actions,
        }
    return d

def _ladder_card_height(steps):
    """The fixed height (px) of the description-card region inside the
    ladder frame: a wrap-model estimate of the LONGEST step's card, so
    the scene plus the longest description fit without a scrollbar at
    ordinary widths. The region scrolls internally if a narrow window
    wraps the words further — the bars stay put either way. The
    constants mirror the card CSS in LADDER_HTML (14px body text on a
    20px line, the app's stat-card boxes, 15.5px block headings)."""
    import math as _math
    CPL = 132  # characters per line at the card's body size and width
    def wl(text, cpl=CPL):
        return max(1, _math.ceil(len(text) / cpl))
    TOTAL_LINE = ("Total cost for this job: $0 a year. This is an estimate, worked out "
                  "the same way as the Money View for Finance page: pay (plus the bonus "
                  f"aim, where this level can get one) with about another {LOAD_TXT} cents per "
                  "$1 added for benefits, payroll taxes and other employer costs.")
    worst = 0
    for d in steps:
        h = 28 + 26                                    # card padding + title
        h += wl(d["summary"]) * 20 + 6
        if d["same_band"]:
            h += 24
        h += 28                                        # years-of-experience line
        h += 76 + 8                                    # pay-range stat row
        h += (104 if d["stock_note"] else 76)          # bonus / stock stat row
        if d["bonus_stock_caption"]:
            h += 24
        h += wl(f"The work: {d['work']}  |  Decisions this person makes on their own: "
                f"{d['decisions']}") * 20 + 10
        h += 36 + 20                                   # cost heading + middle-pay line
        if d["cost_bonus"]:
            h += 20
        h += wl(f"Benefits, payroll taxes and other employer costs: about another {LOAD_TXT} "
                f"cents for every $1 of pay — {d['cost_load']} on this job.") * 20
        h += wl(TOTAL_LINE) * 20 + 8
        h += wl(f"Skills needed: {d['skills']}") * 20
        h += wl(f"Doing this job well looks like: {d['success']}") * 20 + 4
        if d["next"]:
            n = d["next"]
            h += 36                                    # next-level heading
            h += wl(f"Level {d['code']}: {n['this_resp']} Level {n['step']}: "
                    f"{n['next_resp']}") * 20
            h += 40                                    # years line + 'to move up' line
            for c in n["criteria"]:
                h += wl(c, CPL - 4) * 20
            h += wl(f"Ways to build those skills and close the gap: "
                    f"{n['development']}") * 20
        worst = max(worst, h)
    return int(worst * 1.08) + 20

LADDER_HTML = r"""
<style>
  html, body { margin:0; padding:0; background:transparent;
               font-family:Arial, sans-serif; color:#1f2a37; }
  #ladder3d-scene { position:relative; width:100%; height:380px; cursor:pointer; }
  #ladder3d-scene canvas { display:block; }
  #ladder3d-fallback { position:absolute; top:0; left:0; right:0; z-index:2;
    padding:18px 6px; color:#5a6b7d; font-size:15px; line-height:1.5; }
  #ladder3d-card-region { margin-top:12px; }
  .ld-card { border:1px solid #b9d2ec; border-radius:10px; padding:14px 16px;
             background:#ffffff; height:__CARDH__px; box-sizing:border-box;
             overflow-y:auto; display:flex; flex-direction:column;
             justify-content:space-between; }
  .ld-card > * { flex:0 0 auto; }
  .ld-title { font-size:17px; font-weight:700; color:#14497e; line-height:22px;
              margin:0 0 4px 0; }
  .ld-line { font-size:14px; line-height:20px; margin:0 0 6px 0; }
  .ld-years { margin-bottom:8px; }
  .ld-stats { display:flex; gap:8px; margin:0 0 8px 0; }
  .ld-stat { flex:1; border:1px solid #b9d2ec; border-radius:8px;
             padding:10px 12px; height:76px; box-sizing:border-box; overflow:hidden;
             background:#ffffff; }
  .ld-stat.tall { height:104px; }
  .ld-stat .lab { font-size:12.5px; line-height:16px; }
  .ld-stat .val { font-size:19px; font-weight:600; line-height:25px; white-space:nowrap; }
  .ld-stat .sub { font-size:12.5px; line-height:16px; color:#33475e; }
  .ld-caption { font-size:12.5px; line-height:18px; color:#33475e; margin:0 0 6px 0; }
  .ld-h { font-size:15.5px; font-weight:700; color:#14497e; line-height:22px;
          margin:10px 0 4px 0; }
  .ld-card ul { margin:0 0 6px 0; padding-left:20px; }
  .ld-card li { font-size:14px; line-height:20px; }
</style>
<div id="ladder3d-scene" role="img" aria-label="Picture of the career ladder: one rising bar per level, and the height of each bar is the middle pay for that level in this kind of job. Level 5 has two bars at the same height, 5A Director and 5B Senior Director, because they share one pay range. Click a bar to light it up and read that level's job summary in the card under the picture.">
  <div id="ladder3d-fallback">The picture of the career ladder could not load on this device. In words: the levels rise one by one from Level 1 to Level 8, and the height of each level is the middle pay for that level. Level 5 has two levels — 5A Director and 5B Senior Director — and they stand at the same height because they share one pay range. The table just below shows every level's pay range in numbers.</div>
</div>
<div id="ladder3d-card-region"><div id="ladder3d-card"></div></div>
<script>
  window.LADDER_DATA = __DATA__;
</script>
<script>
  // The description card: rendered by this plain script the moment the
  // frame loads, from the same payload the scene reads — so the step
  // on screen always has its description under the picture, whether
  // or not the 3D scene itself can start on this device.
  (function () {
    var DATA = window.LADDER_DATA;
    var byCode = {};
    DATA.steps.forEach(function (s) { byCode[s.code] = s; });
    var current = DATA.selected;
    function esc(t) {
      return String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }
    function line(label, text) {
      return '<p class="ld-line"><b>' + esc(label) + '</b> ' + esc(text) + '</p>';
    }
    function stat(label, value, sub, tall) {
      return '<div class="ld-stat' + (tall ? ' tall' : '') + '"><div class="lab">'
        + esc(label) + '</div><div class="val">' + esc(value) + '</div>'
        + (sub ? '<div class="sub">' + esc(sub) + '</div>' : '') + '</div>';
    }
    function cardHTML(s) {
      var h = '<div class="ld-card">';
      h += '<div class="ld-title">' + esc(s.title) + '</div>';
      h += '<p class="ld-line">' + esc(s.summary) + '</p>';
      if (s.same_band) {
        h += '<p class="ld-line"><b>Director and Senior Director sit in the same pay range.</b> Senior Directors usually sit in the top half of the range.</p>';
      }
      h += '<p class="ld-line ld-years"><b>Years of experience (a guide, not a rule):</b> ' + esc(s.experience) + '</p>';
      h += '<div class="ld-stats">'
        + stat('Low end of the pay range:', s.band_min)
        + stat('Middle of the pay range:', s.band_mid)
        + stat('Top end of the pay range:', s.band_max) + '</div>';
      h += '<div class="ld-stats">'
        + stat('Yearly bonus aim (% of base pay):', s.bonus)
        + stat('Typical stock / ownership award for this level:', s.stock, s.stock_note, !!s.stock_note)
        + '</div>';
      if (s.bonus_stock_caption) {
        h += '<p class="ld-caption">' + (s.no_stock
          ? 'Bonuses start at Level 5.'
          : 'Bonuses start at Level 5. Stock awards start at Level 6, and are not guaranteed.') + '</p>';
      }
      h += '<p class="ld-line"><b>The work:</b> ' + esc(s.work) + ' &nbsp;|&nbsp; <b>Decisions this person makes on their own:</b> ' + esc(s.decisions) + '</p>';
      h += '<div class="ld-h">What this job really costs the company</div>';
      h += line('Pay at the middle of the range:', s.cost_mid);
      if (s.cost_bonus) {
        h += line('Bonus aim (' + esc(s.cost_bonus_pct) + '% of pay):', s.cost_bonus);
      }
      h += '<p class="ld-line"><b>Benefits, payroll taxes and other employer costs:</b> about another ' + esc(s.load_cents) + ' cents for every $1 of pay — ' + esc(s.cost_load) + ' on this job.</p>';
      h += '<p class="ld-line"><b>Total cost for this job: ' + esc(s.cost_total) + ' a year.</b> This is an estimate, worked out the same way as the Money View for Finance page: pay (plus the bonus aim, where this level can get one) with about another ' + esc(s.load_cents) + ' cents per $1 added for benefits, payroll taxes and other employer costs.</p>';
      h += line('Skills needed:', s.skills);
      h += line('Doing this job well looks like:', s.success);
      if (s.next) {
        var n = s.next;
        h += '<div class="ld-h">What changes at the next level</div>';
        h += '<p class="ld-line"><b>Level ' + esc(s.code) + ':</b> ' + esc(n.this_resp) + ' <b>Level ' + esc(n.step) + ':</b> ' + esc(n.next_resp) + '</p>';
        h += '<p class="ld-line"><b>Years of experience (a guide, not a rule):</b> Level ' + esc(s.code) + ' is ' + esc(n.exp_this) + '; Level ' + esc(n.step) + ' is ' + esc(n.exp_next) + '.</p>';
        h += '<p class="ld-line"><b>To move up to Level ' + esc(n.step) + ', a person needs to show:</b></p>';
        h += '<ul>' + n.criteria.map(function (c) { return '<li>' + esc(c) + '</li>'; }).join('') + '</ul>';
        h += line('Ways to build those skills and close the gap:', n.development);
      }
      return h + '</div>';
    }
    // The frame NEVER resizes: the card carries a fixed height in
    // its CSS (the longest level's card, worked out on the Python
    // side), the same for every level, so the component's content
    // always fills its declared frame exactly — scene, the 12px
    // gap, the card — and the page's next line follows at the normal
    // spacing. Inside the card, the fixed height's slack is spread
    // BETWEEN the card's blocks (flex column, space-between), so a
    // shorter level's card never pools its spare room as one blank
    // stretch above its bottom border.
    function showStep(code) {
      if (!byCode[code]) return;
      current = code;
      document.getElementById('ladder3d-card').innerHTML = cardHTML(byCode[code]);
      if (window.__ladderHighlight) window.__ladderHighlight(code);
    }
    window.__ladderShowStep = showStep;
    window.__ladderCurrent = function () { return current; };
    showStep(current);
  })();
</script>
<script type="importmap">
{"imports": {"three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"}}
</script>
<script type="module">
  import * as THREE from 'three';
  // The 3D scene: one rising bar per level, heights proportional to
  // the step's middle pay, the Level 5 pair side by side at the same
  // height in teal. The discipline is the one the app's proven 3D
  // scenes follow: pixelRatio capped at 2, one directional + ambient
  // light, no shadow maps, a delta-time loop from a clamped clock,
  // nothing fitted or drawn until the container has a real size, and
  // the fallback words stay visible until a first frame has drawn at
  // a real size with the bars inside the camera's view. Clicking a
  // bar (a drag is not a click: under 6px of pointer travel) lights
  // it up — emissive glow and its label redrawn navy — and opens its
  // description card via the plain script above.
  var DATA = window.LADDER_DATA;
  var BOX = document.getElementById('ladder3d-scene');
  var FALLBACK = document.getElementById('ladder3d-fallback');
  var REDUCED = !!(window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  try { if (!DATA) throw new Error('no ladder data'); init(); }
  catch (e) { /* the fallback words stay visible */ }

  function init() {
    var renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    BOX.appendChild(renderer.domElement);
    var scene = new THREE.Scene();
    scene.add(new THREE.AmbientLight(0xffffff, 0.8));
    var sun = new THREE.DirectionalLight(0xffffff, 0.85);
    sun.position.set(6, 12, 9);
    scene.add(sun);
    var group = new THREE.Group();
    scene.add(group);
    var ground = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 3.0),
      new THREE.MeshLambertMaterial({ color: 0xdfe9f4 }));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.02;
    group.add(ground);

    var TOP = 4.0, SPACING = 1.95, FRONT = -0.18, SWAY_AMP = 0.04, SWAY_SPEED = 0.25;
    // Label pills can never overlap, by construction — and now by
    // projection as well. A label is a billboard at its full world
    // width, LABEL_W = SPACING * 0.80 (scaled with the fitted
    // spacing, so the construction holds at every frame width).
    // The old camera sat close with a wide 38-degree lens and a
    // -0.30 yaw: the row's near end loomed and its far end shrank,
    // so neighbouring pills at the far (left) end projected wider
    // than the gap between their centres and touched live, whatever
    // the flat-world arithmetic said. The fitted camera below is a
    // flatter one — 20-degree lens, farther back, FRONT yaw -0.18,
    // sway +-0.04 — and ladderFit projects every bar corner and
    // label box at both sway extremes, so the no-overlap geometry
    // is the projected geometry, asserted in tests_ladder_smoke.mjs
    // at desktop and narrower widths.
    var LABEL_W = SPACING * 0.80, LABEL_H = LABEL_W / 2;

    /* LADDER_FIT_BEGIN — pure projection math, no THREE: the smoke
       test extracts and runs exactly this code. */
    var LADDER_FOV = 20;
    function _vnorm(v) { var l = Math.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
      return [v[0]/l, v[1]/l, v[2]/l]; }
    function _vcross(a, b) { return [a[1]*b[2]-a[2]*b[1],
      a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
    function _vdot(a, b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
    var LADDER_DIR = _vnorm([0.08, 0.28, 0.96]);
    var _L_FWD = [-LADDER_DIR[0], -LADDER_DIR[1], -LADDER_DIR[2]];
    var _L_RIGHT = _vnorm(_vcross(_L_FWD, [0, 1, 0]));
    var _L_UP = _vcross(_L_RIGHT, _L_FWD);
    var _L_HALFTAN = Math.tan(LADDER_FOV * Math.PI / 360);
    // Every point that must stay in frame, in world space, at one
    // sway position: each bar's 8 corners, each label billboard's
    // 4 corners, and the ground's 4 corners.
    function ladderPoints(top, ss, ratios, lifts, sway) {
      var lw = SPACING * ss * 0.80, lh = lw / 2, pts = [];
      var th = FRONT + sway, c = Math.cos(th), sn = Math.sin(th);
      function rot(p) { return [p[0]*c + p[2]*sn, p[1], -p[0]*sn + p[2]*c]; }
      ratios.forEach(function (r, i) {
        var x = (i - (ratios.length - 1) / 2) * SPACING * ss;
        var h = Math.max(r, 0.02) * top;
        [-0.525, 0.525].forEach(function (dx) {
          [0, h].forEach(function (y) {
            [-0.75, 0.75].forEach(function (dz) { pts.push(rot([x+dx, y, dz])); });
          });
        });
        var cen = rot([x, h + 0.72 + lifts[i], 0]);
        [-1, 1].forEach(function (a) { [-1, 1].forEach(function (b) {
          pts.push([cen[0] + a*_L_RIGHT[0]*lw/2 + b*_L_UP[0]*lh/2,
                    cen[1] + a*_L_RIGHT[1]*lw/2 + b*_L_UP[1]*lh/2,
                    cen[2] + a*_L_RIGHT[2]*lw/2 + b*_L_UP[2]*lh/2]);
        }); });
      });
      var gw = (ratios.length - 1) / 2 * SPACING * ss + 1.0;
      [-gw, gw].forEach(function (dx) {
        [-1.5, 1.5].forEach(function (dz) { pts.push(rot([dx, 0, dz])); });
      });
      return pts;
    }
    function _ladderProjectPoint(p, cam, aspect) {
      var v = [p[0]-cam[0], p[1]-cam[1], p[2]-cam[2]];
      var dep = _vdot(v, _L_FWD);
      return [_vdot(v, _L_RIGHT) / (dep * _L_HALFTAN * aspect),
              _vdot(v, _L_UP) / (dep * _L_HALFTAN)];
    }
    function ladderBounds(top, ss, dist, target, aspect, ratios, lifts) {
      var cam = [target[0] + LADDER_DIR[0]*dist,
                 target[1] + LADDER_DIR[1]*dist,
                 target[2] + LADDER_DIR[2]*dist];
      var x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      [-SWAY_AMP, 0, SWAY_AMP].forEach(function (sway) {
        ladderPoints(top, ss, ratios, lifts, sway).forEach(function (p) {
          var q = _ladderProjectPoint(p, cam, aspect);
          if (q[0] < x0) x0 = q[0]; if (q[0] > x1) x1 = q[0];
          if (q[1] < y0) y0 = q[1]; if (q[1] > y1) y1 = q[1];
        });
      });
      return [x0, x1, y0, y1];
    }
    // Deterministic fit: iterate the projected bounding box (bars +
    // labels + ground, both sway extremes) until it fills the frame
    // with a small even margin on all sides. Bar height (top) and
    // spacing scale trade against each other so the scene's shape
    // matches the frame's shape at any width — no pooled blank
    // above at desktop width, nothing clipped at narrower widths.
    function ladderFit(aspect, ratios, lifts) {
      var top = 4.0, ss = 1.0, dist = 26.0, target = [0, 2.0, 0];
      function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
      for (var it = 0; it < 40; it++) {
        var b = ladderBounds(top, ss, dist, target, aspect, ratios, lifts);
        var w = b[1] - b[0], h = b[3] - b[2];
        var r = clamp(Math.sqrt(h / w), 0.9, 1.11);
        ss = clamp(ss * r, 0.8, 1.5);
        top = clamp(top / r, 3.0, 6.5);
        dist *= Math.max(w, h) / 1.88;
        var sx = (b[0] + b[1]) / 2 * dist * _L_HALFTAN * aspect;
        var sy = (b[2] + b[3]) / 2 * dist * _L_HALFTAN;
        target = [target[0] + _L_RIGHT[0]*sx + _L_UP[0]*sy,
                  target[1] + _L_RIGHT[1]*sx + _L_UP[1]*sy,
                  target[2] + _L_RIGHT[2]*sx + _L_UP[2]*sy];
      }
      return { top: top, spacingScale: ss, dist: dist, target: target,
               dir: LADDER_DIR, fov: LADDER_FOV,
               bounds: ladderBounds(top, ss, dist, target, aspect, ratios, lifts) };
    }
    // Projected bar and label boxes at one sway position — what the
    // smoke test asserts (inside frame, labels never overlapping).
    function ladderBoxes(fit, aspect, ratios, lifts, sway) {
      var cam = [fit.target[0] + LADDER_DIR[0]*fit.dist,
                 fit.target[1] + LADDER_DIR[1]*fit.dist,
                 fit.target[2] + LADDER_DIR[2]*fit.dist];
      var lw = SPACING * fit.spacingScale * 0.80, lh = lw / 2;
      var th = FRONT + sway, c = Math.cos(th), sn = Math.sin(th);
      function rot(p) { return [p[0]*c + p[2]*sn, p[1], -p[0]*sn + p[2]*c]; }
      function boxOf(pts) {
        var xs = [], ys = [];
        pts.forEach(function (p) {
          var q = _ladderProjectPoint(p, cam, aspect);
          xs.push(q[0]); ys.push(q[1]);
        });
        return { x0: Math.min.apply(null, xs), x1: Math.max.apply(null, xs),
                 y0: Math.min.apply(null, ys), y1: Math.max.apply(null, ys) };
      }
      var bars = [], labels = [];
      ratios.forEach(function (r, i) {
        var x = (i - (ratios.length - 1) / 2) * SPACING * fit.spacingScale;
        var h = Math.max(r, 0.02) * fit.top, corners = [];
        [-0.525, 0.525].forEach(function (dx) {
          [0, h].forEach(function (y) {
            [-0.75, 0.75].forEach(function (dz) { corners.push(rot([x+dx, y, dz])); });
          });
        });
        bars.push(boxOf(corners));
        var cen = rot([x, h + 0.72 + lifts[i], 0]), lc = [];
        [-1, 1].forEach(function (a) { [-1, 1].forEach(function (bb) {
          lc.push([cen[0] + a*_L_RIGHT[0]*lw/2 + bb*_L_UP[0]*lh/2,
                   cen[1] + a*_L_RIGHT[1]*lw/2 + bb*_L_UP[1]*lh/2,
                   cen[2] + a*_L_RIGHT[2]*lw/2 + bb*_L_UP[2]*lh/2]);
        }); });
        labels.push(boxOf(lc));
      });
      return { bars: bars, labels: labels };
    }
    /* LADDER_FIT_END */
    var maxMid = Math.max.apply(null, DATA.steps.map(function (s) { return s.mid; }));
    var LIGHT = new THREE.Color(0x8fc1ee), DARK = new THREE.Color(0x14497e),
        TEAL = new THREE.Color(0x14b8a6);
    function baseColor(i, s) {
      if (s.label === 'L5A' || s.label === 'L5B') return TEAL.clone();
      return LIGHT.clone().lerp(DARK, DATA.steps.length > 1 ? i / (DATA.steps.length - 1) : 0);
    }
    function makeLabel(s, selected) {
      var cv = document.createElement('canvas');
      cv.width = 512; cv.height = 256;
      var ctx = cv.getContext('2d');
      if (selected) { ctx.fillStyle = '#14497e'; ctx.strokeStyle = '#0b3d6b'; }
      else { ctx.fillStyle = 'rgba(255,255,255,0.94)'; ctx.strokeStyle = '#9db8d2'; }
      ctx.lineWidth = selected ? 10 : 6;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(10, 14, 492, 228, 34); else ctx.rect(10, 14, 492, 228);
      ctx.fill(); ctx.stroke();
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillStyle = selected ? '#ffffff' : '#12395e';
      ctx.font = '700 108px Arial, sans-serif';
      ctx.fillText(s.label, 256, 92);
      ctx.font = (selected ? '700 ' : '400 ') + '74px Arial, sans-serif';
      ctx.fillText(s.pay, 256, 182);
      var tex = new THREE.CanvasTexture(cv);
      tex.anisotropy = 4;
      return tex;
    }
    var geo = new THREE.BoxGeometry(1.05, 1, 1.5);
    geo.translate(0, 0.5, 0);
    var bars = [], meshes = [];
    DATA.steps.forEach(function (s, i) {
      var mat = new THREE.MeshLambertMaterial({ color: baseColor(i, s) });
      var mesh = new THREE.Mesh(geo, mat);
      mesh.position.x = (i - (DATA.steps.length - 1) / 2) * SPACING;
      mesh.userData.code = s.code;
      group.add(mesh); meshes.push(mesh);
      var smat = new THREE.SpriteMaterial({ map: makeLabel(s, s.code === DATA.selected),
                                            transparent: true, depthTest: false });
      var spr = new THREE.Sprite(smat);
      spr.scale.set(LABEL_W, LABEL_H, 1);
      spr.renderOrder = 10;
      spr.userData.code = s.code;
      group.add(spr); meshes.push(spr);
      bars.push({ step: s, mesh: mesh, mat: mat, spr: spr, smat: smat,
                  x: mesh.position.x, h: Math.max(s.mid / maxMid, 0.02) * TOP,
                  lift: s.label === 'L5B' ? 0.38 : 0 });
    });
    function setSelected(code) {
      bars.forEach(function (b) {
        var on = b.step.code === code;
        b.mat.emissive.copy(b.mat.color);
        b.mat.emissive.multiplyScalar(on ? 0.5 : 0.0);
        var old = b.smat.map;
        b.smat.map = makeLabel(b.step, on);
        b.smat.needsUpdate = true;
        if (old) old.dispose();
      });
      if (REDUCED) drawStatic();
    }
    window.__ladderHighlight = setSelected;

    // The camera is fitted deterministically from the projected
    // bounding box of bars + labels + ground at both sway extremes
    // (ladderFit above): bar height and spacing scale trade so the
    // scene fills the frame's shape at any width, the distance and
    // look point centre the box with a small even margin — no
    // hand-tuned elevation or pull-back, no blank pooled above, no
    // bar or label clipped at any edge.
    var camera = new THREE.PerspectiveCamera(LADDER_FOV, 1, 0.1, 400);
    var lastFit = null;
    function fitCamera() {
      var w = BOX.clientWidth, h = BOX.clientHeight;
      if (!w || !h) return false;
      camera.aspect = w / h;
      var ratios = bars.map(function (b) { return b.step.mid / maxMid; });
      var lifts = bars.map(function (b) { return b.lift; });
      var fit = ladderFit(camera.aspect, ratios, lifts);
      lastFit = fit;
      TOP = fit.top;
      var effSpacing = SPACING * fit.spacingScale;
      LABEL_W = effSpacing * 0.80; LABEL_H = LABEL_W / 2;
      bars.forEach(function (b, i) {
        b.x = (i - (bars.length - 1) / 2) * effSpacing;
        b.mesh.position.x = b.x;
        b.h = Math.max(ratios[i], 0.02) * TOP;
        b.spr.scale.set(LABEL_W, LABEL_H, 1);
      });
      ground.scale.x = 2 * ((bars.length - 1) / 2 * effSpacing + 1.0);
      camera.position.set(fit.target[0] + fit.dir[0] * fit.dist,
                          fit.target[1] + fit.dir[1] * fit.dist,
                          fit.target[2] + fit.dir[2] * fit.dist);
      camera.lookAt(fit.target[0], fit.target[1], fit.target[2]);
      camera.updateProjectionMatrix();
      return true;
    }
    var lastW = 0, lastH = 0;
    function ensureSize() {
      var w = BOX.clientWidth, h = BOX.clientHeight;
      if (!w || !h) return false;
      if (w !== lastW || h !== lastH) {
        renderer.setSize(w, h);
        fitCamera();
        lastW = w; lastH = h;
      }
      return true;
    }
    if ('ResizeObserver' in window) {
      new ResizeObserver(function () { ensureSize(); if (REDUCED) drawStatic(); }).observe(BOX);
    }
    window.addEventListener('resize', function () { ensureSize(); if (REDUCED) drawStatic(); });

    function onScreen() {
      var r = BOX.getBoundingClientRect();
      return r.width > 0 && r.bottom > 0 && r.top < (window.innerHeight || 0);
    }
    function barsVisible() {
      if (!lastFit) return false;
      var b = lastFit.bounds;
      return b[0] > -1 && b[1] < 1 && b[2] > -1 && b[3] < 1;
    }
    function place(t) {
      bars.forEach(function (b, i) {
        var p = REDUCED ? 1 : Math.min(Math.max((t - i * 0.13) / 0.9, 0), 1);
        var e = 1 - Math.pow(1 - p, 3);
        b.mesh.scale.y = Math.max(b.h * e, 0.001);
        b.spr.position.set(b.x, b.h * e + 0.72 + b.lift, 0);
        b.smat.opacity = e;
      });
      group.rotation.y = REDUCED ? FRONT
        : FRONT + Math.sin(t * SWAY_SPEED) * SWAY_AMP;
    }
    var firstFrame = false;
    function draw(t) {
      if (!ensureSize()) return false;
      place(t);
      renderer.render(scene, camera);
      if (!firstFrame) {
        firstFrame = true;
        if (barsVisible()) {
          FALLBACK.style.display = 'none';
          window.__ladderSceneOK = true;
        }
      }
      return true;
    }
    function drawStatic() { draw(99); }
    setSelected(DATA.selected);
    if (REDUCED) {
      drawStatic();
    } else {
      var clock = new THREE.Clock();
      var elapsed = 0;
      (function tick() {
        requestAnimationFrame(tick);
        var dt = Math.min(clock.getDelta(), 0.05);
        if (!onScreen()) return;
        elapsed += dt;
        draw(elapsed);
      })();
    }

    // Clicking a bar: a drag is not a click (under 6px of travel).
    var raycaster = new THREE.Raycaster();
    function pick(ev) {
      var rect = renderer.domElement.getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      var nd = new THREE.Vector2(
        ((ev.clientX - rect.left) / rect.width) * 2 - 1,
        -((ev.clientY - rect.top) / rect.height) * 2 + 1);
      raycaster.setFromCamera(nd, camera);
      var hits = raycaster.intersectObjects(meshes);
      return hits.length ? hits[0].object.userData.code : null;
    }
    var downX = null, downY = null;
    renderer.domElement.addEventListener('pointerdown', function (ev) {
      downX = ev.clientX; downY = ev.clientY;
    });
    renderer.domElement.addEventListener('pointerup', function (ev) {
      if (downX !== null && Math.hypot(ev.clientX - downX, ev.clientY - downY) > 6) return;
      var code = pick(ev);
      if (!code) return;
      if (window.__ladderShowStep) window.__ladderShowStep(code);
      else setSelected(code);
    });
    renderer.domElement.addEventListener('pointermove', function (ev) {
      renderer.domElement.style.cursor = pick(ev) ? 'pointer' : '';
    });
  }
</script>
"""

def career_ladder_3d(fam, selected="3"):
    """The Jobs page's career ladder, as ONE inline component (see the
    note above LADDER_HTML): nine bars for the selected job family,
    heights proportional to each step's band middle pay from the same
    architecture table the page's titles table displays, the Level 5
    pair side by side at the same height in teal. The component opens
    on the selected step (Level 3 unless the caller says otherwise):
    that bar is lit and its full job summary — the description the
    page used to draw as a Streamlit block — sits in the card directly
    under the bars. Clicking another bar lights it up and swaps the
    card to that step. If the 3D scene cannot start on a device, the
    reader gets plain fallback words in the picture's place and the
    card still shows the selected step — never a black box."""
    rows = arch[arch.family == fam].set_index("step")
    # A file with no stock awards at all (every person's stock value
    # is 0, or the column is absent) must not be described as if the
    # company gives stock from Level 6: the cards' stock line and the
    # caption follow the ACTIVE dataset, not the built-in policy.
    _stock_col = df["equity_grant_value"] if "equity_grant_value" in df.columns else None
    no_stock = _stock_col is None or not bool((_stock_col.fillna(0) != 0).any())
    steps = [_ladder_step_payload(rows, s, no_stock) for s in LADDER_ORDER]
    payload = {"family": fam, "selected": selected, "steps": steps}
    st.session_state.setdefault("_viz_data", {})["careerLadder"] = payload
    card_h = _ladder_card_height(steps)
    html = (LADDER_HTML
            .replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
            .replace("__CARDH__", str(card_h)))
    components.html(html, height=LADDER_SCENE_H + 12 + card_h)


def stat_card(col, label, value, sub=""):
    """A headline number card: every number sits whole on one line — it is
    never cut off with '...' the way st.metric does, and never broken in the
    middle of a number. A range value (e.g. '$57,581 – $77,903') may wrap
    only between the two amounts, never inside either amount."""
    # Keep each amount unbreakable; allow a break only at the ' – ' between amounts.
    value_html = " – ".join(
        f'<span style="white-space:nowrap;">{part}</span>' for part in str(value).split(" – "))
    sub_html = f'<div style="font-size:0.9rem; line-height:1.3;">{sub}</div>' if sub else ""
    col.markdown(
        f'''<div style="border:1px solid #b9d2ec; border-radius:8px; padding:10px 12px; margin-bottom:8px; background:#ffffff;">
        <div style="font-size:0.95rem; line-height:1.3; overflow-wrap:break-word;">{label}</div>
        <div style="font-size:clamp(1.1rem, 4.5vw, 1.35rem); font-weight:600; line-height:1.25; white-space:normal;">{value_html}</div>
        {sub_html}</div>''', unsafe_allow_html=True)

def click_line(text):
    """One click-direction line, in the app-wide style: bold + italic,
    the same size on every page (Dec 10 sweep)."""
    st.markdown(f'<div class="click-line">{text}</div>', unsafe_allow_html=True)

def recost_line():
    """The re-cost line, italic with tightened space around it,
    wherever it appears (Leader and Money View pages)."""
    st.markdown('<div class="recost-line">The system re-costs the whole company '
                '\u2014 every person, every piece \u2014 the moment a slider moves. '
                'A costing like this by hand takes days and is out of date before '
                'it is finished.</div>', unsafe_allow_html=True)

def hero(sentence, kpis):
    """THE ANSWER, first — the top of every page in the design hierarchy.
    One navy strip carries the page's bottom line in a single sentence
    (written by the system from that page's own numbers), and the page's
    key numbers follow as KPI cards in the app's one card style. Below
    this come the evidence (the main chart) and then the detail (tables
    and workings), visually quieter. No page gets a second hero."""
    st.markdown(f'<div class="hero-strip">{sentence}</div>', unsafe_allow_html=True)
    cols = st.columns(len(kpis))
    for col, kpi in zip(cols, kpis):
        stat_card(col, kpi[0], kpi[1], kpi[2] if len(kpi) > 2 else "")

st.title("Pay Equity & Compensation Intelligence")

def _snap(name, m):
    """One dataset's headline figures, kept so the next dataset loaded
    can be lined up against it (the 'What changed' block)."""
    return {"name": name, "raw": float(m["raw_gap_pct"]), "adjusted": float(m["adjusted_gap_pct"]),
            "flagged": int(len(m["triage"])), "fix": float(m["cost_to_fix"])}

def _five_things():
    """The executive pre-read: five lines, ranked by stated rules, each
    carrying its figure — (1) the biggest flagged group and what closing
    that group's gap would cost, (2) where the fix money mostly lands, (3) pay
    compression priced the doing-nothing way, (4) the budget code
    furthest over its plan, (5) the senior-representation gap. Worked
    out from the CURRENT dataset (the example, or the visitor's file)
    every time it is shown, so it can never quote another dataset."""
    lines = []
    tri = M["triage"]
    if len(tri):
        w = tri.sort_values("gap_pct", ascending=False).iloc[0]
        sub = df[(df.family == w.family) & (df.level == int(w.level)) & (df.gender == "Female")]
        lift = np.minimum(sub.base_salary * (float(w.gap_pct) / 100), sub.band_max - sub.base_salary).clip(lower=0)
        word = {"Adjust": "Fix the pay", "Justify": "Write down the reason", "Explained": "Explained"}[w.action]
        lines.append(f"**The biggest flagged group: {w.family} at Level {int(w.level)} — a {float(w.gap_pct):.1f}% pay gap**, labeled '{word}'. Closing that group's gap — paying the raises that bring those women up — would cost about {fmt(float(lift.sum()))} across the {len(sub)} women in the group.")
    else:
        lines.append("**No group is flagged at a pay gap of 5% or bigger** in this check — the group-by-group check comes back clean.")
    if len(FIXLIST):
        fam_fix = FIXLIST.groupby("family").raise_needed.sum().sort_values(ascending=False)
        lines.append(f"**The fix money lands mostly in {fam_fix.index[0]} — {fmt(float(fam_fix.iloc[0]))}** of the {fmt(M['cost_to_fix'])} total fix, across {int((FIXLIST.family == fam_fix.index[0]).sum())} people.")
    else:
        lines.append(f"**The fix costs {fmt(M['cost_to_fix'])} in all** — {fmt(M['cost_below_min'])} of it brings people up to the low end of their range.")
    lines.append(f"**{M['compression_risk_n']} long-serving people are paid less than new starters in the same job** (pay compression) — priced the way the doing-nothing working prices it, about {fmt(DO_NOTHING_COST)} is at risk if 1 in 5 of them leaves over pay.")
    fc = df.groupby("cost_center").fully_loaded.sum()
    bd = fc * np.linspace(0.94, 1.06, len(fc))
    var = ((fc - bd) / bd * 100).fillna(0)
    if len(var):
        lines.append(f"**Budget code {var.idxmax()} is furthest over its plan — {float(var.max()):.1f}% over**, about {fmt(float((fc - bd).loc[var.idxmax()]))} more than planned (planned budgets, worked out from the forecast).")
    else:
        lines.append("**Team budgets:** no budget code stands out in this check — there are no team cost figures to line up against a plan.")
    lines.append(f"**Women hold {M['promo_female']:.1f}% of level 6 and above jobs, against {M['promo_male']:.1f}% for men** — who gets promoted is the gap underneath the pay gap, and no pay fix on its own closes it.")
    return lines

def _five_things_block():
    st.markdown("#### Five things to look at first")
    st.write("The system's own ranking of where a leader looks first in this check — the biggest problems first, each with its figure. A starting point for the conversation, not an answer.")
    for i, line in enumerate(_five_things(), 1):
        st.markdown(f"{i}. {line}")

def _doing_nothing_split():
    """The doing-nothing risk split three ways over the SAME people the
    single total is priced on (the compression-risk group), so the
    lines add up to the total: each line is priced the same way — 1 in
    5 of the group leaving within a year, half a year's pay to replace
    each person — and the three groups partition that population:
    first the people who also sit in the biggest flagged group, then
    the people also paid below their range, then everyone else.
    Returns (buckets, total) with buckets ranked biggest price first;
    each bucket is (label, people, dollars at risk)."""
    comp = compression_group(df)
    if not len(comp):
        return [], 0.0
    worst = M["triage"].sort_values("gap_pct", ascending=False).iloc[0] if len(M["triage"]) else None
    if worst is not None:
        mask_flag = (comp.family == worst.family) & (comp.level == int(worst.level))
    else:
        mask_flag = pd.Series(False, index=comp.index)
    mask_below = comp.below_min & ~mask_flag
    mask_rest = ~mask_flag & ~mask_below
    def _price(mask):
        sub = comp[mask]
        return len(sub), float(LEAVE_SHARE * REPLACE_SHARE * sub.base_salary.sum())
    buckets = []
    if worst is not None:
        n, c = _price(mask_flag)
        if n:
            buckets.append((f"People in the biggest flagged group ({worst.family} at Level {int(worst.level)}) who are also at risk of pay compression", n, c))
    n, c = _price(mask_below)
    if n:
        buckets.append(("People paid below the low end of their range who are also at risk of pay compression", n, c))
    n, c = _price(mask_rest)
    if n:
        buckets.append(("Other long-serving people at risk of pay compression", n, c))
    buckets.sort(key=lambda b: -b[2])
    return buckets, float(LEAVE_SHARE * REPLACE_SHARE * comp.base_salary.sum())

def _doing_nothing_block(intro):
    buckets, _total = _doing_nothing_split()
    if not buckets:
        return
    st.write(intro)
    for label, n, c in buckets:
        st.markdown(f"- **{label}: {n} people — about {fmt(c)} at risk.**")
    st.caption(f"The lines are priced exactly the way the total is: 1 in 5 of each group leaving within a year over pay, and half a year's pay to replace each person. They split the same {M['compression_risk_n']} people three ways, so they add up to that total.")

def _put_your_numbers_in():
    """Page 1's input section — the demonstration loop, up front: minimal
    input in, everything else calculated automatically. One file in (a
    staff list, one row per person); the app does the maths. Before any
    upload the section shows ONLY the instructions, the what-goes-in
    column list, the example-sheet sample table and the upload box —
    there are no downloads here: visitors only upload. No result lines,
    no placeholder numbers. The Your-numbers panel (the results: people,
    middle pays, gaps, flagged groups, fix cost) is an OUTPUT of an
    upload and renders only while a visitor's file is active."""
    st.markdown("#### Put your numbers in")
    st.write("**Drop in a staff list — or look at the numbers below first.**")
    st.write("One file in — everything else is worked out for you. You don't fill in the answers. You drop in one staff list and the app does the maths: the starting gap, the gap left after fair reasons, the flagged groups and the label each one gets, who is paid below their range, and what a fix would cost — all of it, from that one file, with nothing else to type in.")
    st.write("Drop your staff list in the box below — every page of the app works itself out from the file. All you did was upload a spreadsheet.")
    st.markdown("**Upload your staff report with the following information in it:**\n\n"
                "One row per person, with these columns:\n\n"
                "- Person id\n"
                "- Name\n"
                "- Kind of job (family)\n"
                "- Level\n"
                "- Location\n"
                "- Base pay\n"
                "- Bonus\n"
                "- Stock award value\n"
                "- Overtime\n"
                "- Gender\n"
                "- Race/ethnicity\n"
                "- Time in the job\n"
                "- Performance (if you have it)\n"
                "- Quarter (if you have it)\n"
                "- Pay range low end, middle and top end (if you have them)\n"
                "- Team (department)\n"
                "- Budget code (cost center)\n\n"
                "The file can be an Excel sheet (.xlsx) or a CSV — either one works the same.")
    st.write("Your sheet needs these columns — here are the first four people from the staff list the app opens with, shown as rows:")
    _sample = example_staff_list(EXAMPLE_DF).head(4)
    _sample_show = pd.DataFrame({
        "Person id": _sample.employee_id, "Name": _sample.name, "Job family": _sample.family,
        "Level": _sample.level, "Location": _sample.location,
        "Base pay": _sample.base_salary.map(fmt), "Bonus": _sample.bonus.map(fmt),
        "Stock (4-year award)": _sample.equity_grant_value.map(fmt), "Overtime": _sample.overtime.map(fmt),
        "Gender": _sample.gender, "Race": _sample.race_ethnicity,
        "Time in job (years)": _sample.tenure_years, "Performance (1\u20135)": _sample.performance,
        "Range low end": _sample.band_min.map(fmt), "Range middle": _sample.band_mid.map(fmt),
        "Range top end": _sample.band_max.map(fmt),
        "Team": _sample.department, "Budget code": _sample.cost_center,
        "Quarter": ["Q1", "Q2", "Q3", "Q4"][:len(_sample)]})
    st.dataframe(_sample_show, use_container_width=True, hide_index=True)
    st.file_uploader("Drop your staff list here (same columns)", type=["csv", "xlsx"],
                     key="staff_upload", on_change=_activate_upload)
    # The save control sits right here, directly below the upload
    # box — where the file was just dropped in (Melissa, Dec 12) —
    # before the employer-costs percentage input.
    _save_file_control()
    # The employer-cost setting: ONE percentage for the whole company,
    # applied on top of pay wherever a loaded cost is worked out. It
    # sits here, with the file input, because it is the one other
    # number the workings need — and it is here whether the numbers on
    # screen are the built-in company's or an uploaded file's.
    if st.session_state.get("load_pct") is None and st.session_state.get("load_pct_setting") is not None:
        # Back on Page 1 after pages where the widget was not rendered
        # (its state does not survive those runs): restore it from the
        # mirrored setting so the box shows the rate actually in use.
        st.session_state["load_pct"] = st.session_state["load_pct_setting"]
    _load_cols = st.columns([12, 1])
    _load_cols[0].number_input("Estimate of employer costs on top of pay — benefits, payroll taxes and other employer costs, as one percentage of pay",
                    min_value=0, max_value=80, value=32, step=1, key="load_pct")
    _load_cols[1].markdown('<div style="font-size:1.3rem; font-weight:600; padding-top:34px;">%</div>',
                           unsafe_allow_html=True)
    st.session_state["load_pct_setting"] = int(st.session_state.get("load_pct") or 32)
    st.caption("One figure for the whole company. If you don't set your own, the app uses 32%.")
    # The same activation, driven from the page as well as the widget's
    # on-change, so a dropped file takes over on the very run it lands:
    # a file this session has not processed yet is loaded here, and the
    # page reruns once so the banner, this panel and every figure come
    # back showing the file's numbers. Two files are NOT activated here:
    # the one already processed (its identity is _upload_seen), and the
    # one the visitor deactivated with 'Back to the built-in example' —
    # that file may still be sitting in the box, and the example stays
    # in charge until a genuinely different file lands, or the box is
    # emptied and a file is dropped in again.
    _up_now = st.session_state.get("staff_upload")
    _ident_now = _file_identity(_up_now) if _up_now is not None else None
    if _up_now is None:
        # The box is empty: forget the deactivated file, so dropping
        # that same file back in counts as the fresh upload it is.
        st.session_state.pop("deactivated_upload_id", None)
    elif (_ident_now != st.session_state.get("_upload_seen")
            and _ident_now != st.session_state.get("deactivated_upload_id")):
        _load_staff_file(_up_now)
        st.rerun()
    if st.session_state.get("upload_error"):
        st.write(st.session_state["upload_error"])
    if (not DATA_SOURCE_NAME and _ident_now is not None
            and _ident_now == st.session_state.get("deactivated_upload_id")):
        st.caption("Showing the built-in company. To work from a file again, drop in a different one, or take that file out of the box and drop it back in.")
    _years_quarters_section()
    _quarter_picker()
    # The panel is an OUTPUT of the uploaded dataset being ACTIVE, so
    # its gate is the active-dataset state itself (_upload_is_active),
    # read fresh here — not the run's opening snapshot. After 'Back to
    # the built-in example' the panel must not linger on the page just
    # because the deactivated file is still sitting in the box.
    if _upload_is_active():
        _your_numbers_panel()

def _your_numbers_panel():
    """The proof that the numbers are fill-in-able, not baked in: the
    headline results of the fairness check, calculated live from the
    uploaded rows — people, the two middle pays and the starting gap,
    the leftover gap from the same fair-reasons check, the groups
    flagged at 5% or bigger with their labels (as a chart, click a bar
    for its detail), who is below their range, and the fix cost."""
    if not _upload_is_active():
        # Defence in depth: the panel renders only while the uploaded
        # dataset is the active one — never on the built-in example.
        return
    _b = st.session_state["upload_bundle"]
    st.markdown("#### Your numbers — worked out from your file")
    st.write("Nothing here was typed in. Every figure below is calculated from the file you dropped in — and so is every other page of the app while this file is loaded.")
    _qv = st.session_state.get("quarter_view")
    if _qv:
        st.write(f"**Showing Q{_qv} only** — the people in your file whose Quarter column says Q{_qv}. Pick Whole year above to see everyone.")
    elif _quarters_in(_b["full_df"]):
        st.write("**Showing the whole year** — every person in your file. Pick a quarter above to look at one quarter on its own.")
    _yc = st.columns(4)
    stat_card(_yc[0], "People in your file:", f"{M['headcount']:,}")
    stat_card(_yc[1], "Men's middle pay:", fmt(M["median_base_male"]))
    stat_card(_yc[2], "Women's middle pay:", fmt(M["median_base_female"]))
    stat_card(_yc[3], "Starting gap:", f"{M['raw_gap_pct']:.1f}%")
    _yc2 = st.columns(4)
    stat_card(_yc2[0], "Gap left after fair reasons:", f"{M['adjusted_gap_pct']:.1f}%", "the leftover gap, women versus men — still there after fair reasons")
    stat_card(_yc2[1], "Groups where the leftover pay gap (women versus men) is 5% or bigger:", f"{len(M['triage'])}")
    stat_card(_yc2[2], "People below the low end of their range:", f"{M['below_min_n']:,}")
    stat_card(_yc2[3], "Cost to fix:", fmt(M["cost_to_fix"]))
    if not _b["bands_from_file"]:
        st.caption("Your file had no pay-range columns, so the ranges were built by the app's formula, anchored on your file's own Level 1 middle pay for each kind of job: the middle grows \u00d71.27 a level, is adjusted for the location, and the range runs from 15% under the middle to 15% over it.")
    if len(M["triage"]):
        st.markdown("**Your flagged groups, in one picture.**")
        _tri = M["triage"].sort_values("gap_pct", ascending=False)
        _word = {"Adjust": "Fix the pay", "Justify": "Write down the reason", "Explained": "Explained"}
        _col = {"Fix the pay": "#b1611a", "Write down the reason": "#96702a", "Explained": "#66788d"}
        _rows = [{"label": f"{r.family} \u2014 Level {int(r.level)}", "gap": float(r.gap_pct),
                  "family": r.family, "level": int(r.level), "everyone": True,
                  "action": _word[r.action], "color": _col[_word[r.action]],
                  "people": int(r.n_female) + int(r.n_male)} for r in _tri.head(30).itertuples()]
        _cells = gender_flag_cells()
        _counts = {line: int((_cells.gap_pct >= line).sum()) for line in (4, 5, 6)}
        _aria = ("Bar chart of the groups flagged in your file, biggest gap first. Each bar is labeled with its gap and "
                 "the label the check's rule gives it: fix the pay, write down the reason, or explained. Clicking a bar shows that group's detail.")
        d3_component("yourFlagBars", {"rows": _rows, "aria": _aria, "counts": _counts, "panel": "side",
                                      "clickLine": "Click a bar to see the group's figures beside that line.",
                                      "total": int(len(_cells))}, FLAG_BARS_JS,
                     height=len(_rows) * 46 + 66, aria_label=_aria)
    else:
        st.write("No group in your file is flagged at a pay gap of 5% or bigger.")
    _what_changed_block()
    _five_things_block()

def _what_changed_block():
    """Continuous monitoring, in one block: this file lined up against
    the dataset the visitor was looking at before it — the starting
    gap, the leftover gap, the flagged-group count and the fix cost,
    then vs now, with the direction in plain words. On the first upload
    there is nothing before it, so the block says where the changes
    will show up instead."""
    _active_q = st.session_state.get("active_quarter")
    _prev = st.session_state.get("prev_snapshot")
    _qv = st.session_state.get("quarter_view")
    _parts = _saved_name_parts(_active_q) if _active_q else None
    if _qv:
        _year = _quarter_view_year()
        _here = f"{_year}-Q{_qv}"
        st.markdown(f"#### What changed since the quarter before — {_here} lined up against {_prev['name']}" if _prev else "#### What changed since the quarter before")
        if not _prev:
            st.write(f"Q{_qv} is the first quarter in this file, so there is no earlier quarter in it to line up against. The quarters in the file are compared here: the starting gap, the leftover gap, the flagged groups and the fix cost.")
            return
    elif _active_q and _parts and _parts[1] is None:
        st.markdown(f"#### What changed since the year before — {_active_q} lined up against the saved year before it" if _prev else "#### What changed since the year before")
        if not _prev:
            st.write(f"{_active_q} is the earliest saved year, so there is no earlier year to line it up against yet. When the next year is saved, this is where the two are compared: the starting gap, the leftover gap, the flagged groups and the fix cost.")
            return
    elif _active_q:
        st.markdown(f"#### What changed since the quarter before — {_active_q} lined up against the saved quarter before it" if _prev else "#### What changed since the quarter before")
        if not _prev:
            st.write(f"{_active_q} is the earliest saved quarter, so there is no earlier quarter to line it up against yet. When the next quarter is in the file, this is where the two are compared: the starting gap, the leftover gap, the flagged groups and the fix cost.")
            return
    else:
        st.markdown("#### What changed since the last file")
        if not _prev:
            st.write("Load another file later and this is where the changes show up — this file lined up against the last one: the starting gap, the leftover gap, the flagged groups and the fix cost. That turns a one-off check into a standing one.")
            return
    def _move(a, b, unit=""):
        d = b - a
        if abs(d) < 0.05:
            return "unchanged"
        return f"{'down' if d < 0 else 'up'} {abs(d):.1f}{unit}"
    def _lines(p):
        st.markdown(f"- **Starting gap:** {p['raw']:.1f}% → **{M['raw_gap_pct']:.1f}%** ({_move(p['raw'], M['raw_gap_pct'], ' points')}).")
        st.markdown(f"- **Gap left after fair reasons:** {p['adjusted']:.1f}% → **{M['adjusted_gap_pct']:.1f}%** ({_move(p['adjusted'], M['adjusted_gap_pct'], ' points')}) — the leftover gap moved from {p['adjusted']:.1f}% to {M['adjusted_gap_pct']:.1f}%.")
        st.markdown(f"- **Groups where the leftover pay gap (women versus men) is 5% or bigger:** {p['flagged']} → **{len(M['triage'])}**.")
        st.markdown(f"- **Cost to fix:** {fmt(p['fix'])} → **{fmt(M['cost_to_fix'])}**.")
    if _qv:
        st.write(f"**{_here}** lined up against **{_prev['name']}**, the quarter before it in the same file:")
    elif _active_q and _parts and _parts[1] is None:
        st.write(f"**{_active_q}** lined up against **{_prev['name']}**, the saved year before it:")
    elif _active_q:
        st.write(f"**{_active_q}** lined up against **{_prev['name']}**, the saved quarter before it:")
    else:
        st.write(f"Compared with **{_prev['name']}**, the dataset on screen before this one:")
    _lines(_prev)
    _yoy = st.session_state.get("yoy_snapshot") if _active_q else None
    if _yoy:
        st.write(f"**Same quarter last year — {_active_q} lined up against {_yoy['name']}:**")
        _lines(_yoy)

def page_overview():
    # PAGE 1 FLOW (the holistic reframe + the input amendments): this
    # page is the overview of the APP, not a findings report, and it is
    # a demonstration, not a filled-in report. It opens with what this
    # app is, then the ONE how-it-works section right at the top
    # (what it uses and never uses, the fact sheet, who decides,
    # and the method steps), then PUT YOUR NUMBERS IN — the input
    # section: one staff list in, everything else calculated
    # automatically, and the Your-numbers panel when a file is
    # loaded. Then what the check
    # produces: the cards, the five-things pre-read, Findings, the
    # gap picture (Page 1 only), the trend and doing-nothing
    # sections and the pay-openness table last. While a visitor's
    # file is loaded, the same
    # sections run on the file's numbers under a 'Your file' divider,
    # and the banner at the top of every page says so.
    # Page 1 opens WITHOUT a hero strip or stat cards (Melissa's
    # direction): the visitor arrives with nothing, so the page starts
    # from what the app is and how it works. The result lines — people in the file, kinds of
    # job, locations, the file's figures — are OUTPUTS: they are
    # filled in and shown only in the Your-numbers panel, once an
    # upload has actually happened, never at the top of the page and
    # never before an upload.
    st.markdown("#### What this app is")
    st.markdown("What the app does, in minutes where the work used to take a pay team weeks: it sets job levels and pay ranges, checks pay for fairness, checks job offers before they go out, looks ahead to how market pay is moving, and turns it all into a plan that company leaders can act on, viewed quarter by quarter or year by year.")
    # ONE how-it-works place, right at the top under "What this
    # app is" (Melissa, Dec 11): what the system uses and never
    # uses, the fact sheet, who is in charge, and the method
    # steps. The upload section follows it. There is no second
    # how-we-work section and no second method box further down
    # the page.
    st.markdown('<a id="fair-reasons-explained"></a>', unsafe_allow_html=True)
    if st.session_state.get("_explain_origin"):
        st.button("← Back to where you were", key="explain_back_btn",
                  on_click=_back_from_explanation)
    st.markdown("#### How it works — what it uses, and what a person decides")
    st.write("**The system never sets anyone's pay, and it is never given sex, race, or age when it guesses pay — it flags, drafts, and records, and a person approves every decision.**")
    st.markdown(
     "**How information comes in:** one staff list, dropped in below — each person's job, level, location, pay, time in the job, and performance. Everything else in the app is worked out from that one file; nothing else has to be filled in. (The Jobs page also takes a file of its own: a job summary, for a title that isn't in its list.)\n\n"
     "**Fact sheet about the pay-guessing tool (called a model card — a short fact sheet about a tool: what it uses, what it never uses, and how it was checked):** the facts it is allowed to use are the kind of job, the level, the location, time in the job, and work performance. "
     "**What it never uses to set pay:** sex, race, and age — those are used only to *check* whether outcomes are fair. "
     "Fairness checks run on this data: the like-for-like pay-gap check (a regression — a math check that compares people in the same job, level, and location), sorting groups with a gap of 5% or bigger into 'Fix the pay / Write down the reason / Explained,' comparing who gets promoted, and comparing overtime and stock awards. The results are the worked-out numbers on the Fair Pay page.\n\n"
     "**How a check runs:** the system tidies up and levels jobs, prices a fix person by person, and writes the first draft of the words — always from numbers it actually worked out. "
     "A flagged group gets a label, not a final answer: the label says where to look.\n\n"
     "**Two phrases used all through this app:** <u><strong>fair reasons</strong></u> are the things that can fairly explain a pay difference — same kind of job, same level, same location, similar time in the job, and performance. The <u><strong>leftover gap</strong></u> (the pay difference still there after those fair reasons are held equal) is what is left once they are accounted for — in plain words, the part nobody has explained yet.", unsafe_allow_html=True)
    st.write("**A person is always in charge:** the system flags problems, drafts words, and keeps the record. A person decides every job offer, every pay fix, and every promotion. The system never changes anyone's pay, never sends a pay summary on its own, and every item the check points to is written down in the 'What we could do' list further down this page (the audit trail — a written record of what the check pointed to, and what was decided, so it can be checked later). Every offer checked on the Check a Job Offer page and every promotion checked on the Yearly Pay Raises & the Budget page during this visit is also noted, as the check happens, in the working record on the Money View for Finance page — the job, the location, the pay, the label it got, and the safer figure where there was one. It starts empty each visit and holds only this visit's checks.")
    st.markdown("#### The check reads — how these numbers were worked out")
    st.markdown("The steps below are the method — what the check does at each step, for any company. The figures in them are the ones from this check, shown so the method is easy to follow. No new numbers are worked out in this section: the fairness results are the same shared workings as the Fair Pay page, not worked out a second time here.")
    st.markdown(
     f"**Step 1 — First, the check makes the simple comparison**\n"
     f"- It compares everybody to everybody, and takes nothing else into account.\n"
     f"- It lines up all men's base pay from lowest to highest; the pay in the exact middle for men is the men's middle pay.\n"
     f"- It lines up all women's base pay the same way.\n"
     f"- The difference between the two middle amounts is the starting gap.\n"
     f"- It uses the middle, not the average, because a few very high earners pull an average up.\n"
     f"- On this check: men's middle pay is {fmt(M['median_base_male'])}, women's is {fmt(M['median_base_female'])}, and the starting gap is {M['raw_gap_pct']:.1f}%.")
    st.markdown(
     f"**Step 2 — Then the check accounts for fair reasons**\n"
     f"- It compares like with like: the same kind of job, the same level, the same location, and similar time in the job and performance.\n"
     f"- Whatever part of the starting gap that mix explains is set aside as explained.\n"
     f"- On this check: {M['explained_pct']:.1f} of the {M['raw_gap_pct']:.1f} points are explained that way — more men are in higher-paying kinds of jobs, levels, and places.")
    st.markdown(
     f"**Step 3 — What is left is the gap the check cannot explain**\n"
     f"- People in the same job, at the same level, in the same location, with similar time and performance are still paid differently, and no fair reason the check used explains it.\n"
     f"- That leftover gap (still there after fair reasons) is the part a fix is priced on.\n"
     f"- On this check: a gap of {M['adjusted_gap_pct']:.1f}% is left, and the fix priced on it is {fmt(M['cost_to_fix'])}.")
    st.markdown(
     f"**Step 4 — Then the check goes group by group, and over the rest of pay the same way**\n"
     f"- Every group in the same kind of job at the same level is measured; a gap of 5% or bigger gets flagged and labeled 'Fix the pay', 'Write down the reason', or 'Explained'. The 5% line is borrowed from the European joint-review rule, because US law sets no percentage. If the line moved, the count would move with it — at 4% more groups flag, at 6% fewer — and the Fair Pay page lets you try both; the cost to fix is priced on the 5% line.\n"
     f"- Promotion into level 6 and above, overtime, bonuses, and stock awards are each compared like with like, the same way.\n"
     f"- On this check: {len(M['triage'])} groups are flagged, listed on the Fair Pay page.")
    st.markdown("The 'What we could do' list further down this page uses these same shared numbers — the cost to fix, the count of flagged groups, and the promotion shares — and every item on it starts as 'Waiting for a person to decide', because a person decides before anything changes.")
    st.markdown("**Reference each page:** every page of this app shows how its own numbers were worked out. Look for the 'The check reads' box at the foot of each page.")
    _put_your_numbers_in()
    st.markdown("---")
    if DATA_SOURCE_NAME:
        st.markdown("#### Your file")
        st.write(f"Everything below is worked out from **{DATA_SOURCE_NAME}** — your file's own figures.")
    else:
        st.markdown("#### What the check produces")
    _xc = st.columns(3)
    stat_card(_xc[0], "People:", f"{M['headcount']:,}")
    stat_card(_xc[1], "True total cost of all pay and benefits:", fmt(M["total_labor_cost"]))
    stat_card(_xc[2], "People paid inside their range:", f"{M['pct_in_band']:.1f}%")
    st.caption("“Total cost” means the fully-loaded cost — pay plus benefits plus the taxes and other costs the company pays on top of pay.")
    st.caption(LOAD_DISCLOSURE)
    _xc2 = st.columns(3)
    stat_card(_xc2[0], "Starting gap:", f"{M['raw_gap_pct']:.1f}%")
    stat_card(_xc2[1], "Gap left after fair reasons:", f"{M['adjusted_gap_pct']:.1f}%", "the leftover gap, women versus men — still there after fair reasons")
    stat_card(_xc2[2], "Cost to fix:", fmt(M["cost_to_fix"]))
    if not _upload_is_active():
        # While a visitor's file is active, the Your-numbers panel
        # above has already shown this block — showing it here too
        # would state the same five things twice in one view.
        _five_things_block()
    st.markdown("#### Findings")
    st.write("Here are the findings. Each one is a label to look into, not a final answer.")
    _found_left = [
        f"If you just compare men's middle pay with women's middle pay (the starting gap, with nothing accounted for), the gap is {M['raw_gap_pct']:.1f}%.",
        f"'Middle pay' means: line up all the men's pay from lowest to highest — the pay in the exact middle for men is {fmt(M['median_base_male'])}. Line up all the women's pay the same way — the pay in the exact middle for women is {fmt(M['median_base_female'])}.",
        "We use the middle, not the average, because a few very high earners pull an average up.",
    ]
    _found_right = [
        (f"Once we account for kind of job, level, location, time in the job, and performance, {M['explained_pct']:.1f} points of that gap are explained by people doing different jobs at different levels — leaving a <u><strong>leftover gap</strong></u> of {M['adjusted_gap_pct']:.1f}% (still there after <u><strong>fair reasons</strong></u>) that those fair reasons do not explain."
         if M['adjusted_gap_pct'] >= 0 else
         f"Once we account for kind of job, level, location, time in the job, and performance, {M['explained_pct']:.1f} points of that gap are explained by people doing different jobs at different levels. The {M['adjusted_gap_pct']:.1f}% left over runs the other way — after the fair reasons, women are paid more than men on this measure, by {abs(M['adjusted_gap_pct']):.1f}%."),
        f"Women hold senior jobs (level 6 and above) at {M['promo_female']:.1f}% vs {M['promo_male']:.1f}% for men — so who gets promoted, not just what people are paid, needs a close look.",
        f"{M['below_min_n']} people are paid below the low end of their pay range, and {M['compression_risk_n']} long-serving staff are at risk of being caught up or passed by newer hires paid almost the same (pay compression).",
    ]
    _fc1, _fc2 = st.columns(2)
    _fc1.markdown("\n".join(f"- {b}" for b in _found_left))
    for _fb in _found_right:
        if "paid below the low end of their pay range" in _fb:
            # The bullet the pointer sentence below means — the one
            # reporting how many people are paid below the low end of
            # their range — is picked out by content and highlighted,
            # so 'that last bullet' can be found at a glance. The words
            # are the bullet's own, unchanged; the wash and the left
            # border only point at it.
            _fc2.markdown(
                f'<div style="background:#eef4fb; border-left:4px solid #14497e; '
                f'padding:8px 12px; border-radius:0 8px 8px 0; color:#1f2a37; '
                f'margin-bottom:8px;">- {_fb}</div>', unsafe_allow_html=True)
        else:
            _fc2.markdown(f"- {_fb}", unsafe_allow_html=True)
    st.markdown("**The pay ranges behind that last bullet live on the Jobs, Levels & Career Paths page — the button below takes you straight to them. ↓**")
    st.button("See the pay bands \u2192", key="bands_link_btn", on_click=_go_to,
              args=("2. Jobs, Levels & Career Paths",))
    trail=pd.DataFrame([{"What we could do":"Put aside the money to fix pay","Numbers behind it":f"Cost to fix {fmt(M['cost_to_fix'])}","Where it stands":"Waiting for a person to decide"},
                        {"What we could do":"Look again at the groups labeled 'Fix the pay'","Numbers behind it":f"{len(M['triage'])} groups with a gap of 5% or bigger","Where it stands":"Waiting for a person to decide"},
                        {"What we could do":"Look at how promotion into level 6 and above is decided","Numbers behind it":f"Women {M['promo_female']:.1f}% vs men {M['promo_male']:.1f}% in level 6+ jobs","Where it stands":"Waiting for a person to decide"}])
    st.dataframe(trail, use_container_width=True)
    st.markdown("#### The gap in one picture")
    click_line("Click on each bar to find the exact amount — the answer shows in the box at the top of the chart.")
    st.caption("In words: the picture shows the gap in three parts — where it starts, the part fair reasons explain, and the part left over.")
    if float(M['adjusted_gap_pct']) < 0:
        st.caption(f"In words: the {float(M['adjusted_gap_pct']):.1f}% left over runs the other way — after the fair reasons, women are paid more than men on this measure, by {abs(float(M['adjusted_gap_pct'])):.1f}%. There is nothing to fix on this measure.")
    # Bar geometry uses the engine's unrounded figures so the steps sum
    # exactly; the labels show the same figures rounded to one decimal.
    _gap_start = float(M['raw_gap_pct'])
    _gap_explained = float(M['explained_pct'])
    _gap_left = float(M['adjusted_gap_pct'])
    _wf_steps = [
        {"label": "Starting gap", "kind": "total", "start": 0.0, "end": _gap_start,
         "color": "#2563eb", "vlabel": f"{_gap_start:.1f}%",
         "meaning": f"Starting gap: men's middle pay {fmt(M['median_base_male'])} against women's {fmt(M['median_base_female'])} — {_gap_start:.1f}%, before anything is accounted for."},
        {"label": "Explained by fair reasons", "kind": "float", "start": _gap_left, "end": _gap_start,
         "color": "#6b95c3", "vlabel": f"\u2212{_gap_explained:.1f} points",
         "meaning": f"Explained by fair reasons: kind of job, level, location, time in the job and performance account for {_gap_explained:.1f} points."},
        {"label": "Left over", "kind": "total", "start": 0.0, "end": _gap_left,
         "color": "#b1611a", "vlabel": f"{_gap_left:.1f}%",
         "note": (["Nothing to fix", "on this measure"] if _gap_left < 0
                  else ["Fixing this part costs", fmt(M["cost_to_fix"])]),
         "meaning": (f"Left over: {_gap_left:.1f}% — it runs the other way: after fair reasons, women are paid more than men by {abs(_gap_left):.1f}%. Nothing to fix here."
                     if _gap_left < 0 else
                     f"Left over: {_gap_left:.1f}% that no fair reason we checked explains. Fixing this part costs {fmt(M['cost_to_fix'])}.")},
    ]
    if _gap_left < 0:
        _wf_aria = (f"Waterfall chart. The starting pay gap is {_gap_start:.1f}%. Fair reasons explain {_gap_explained:.1f} points of it. "
                    f"The {_gap_left:.1f}% left over runs the other way — after the fair reasons, women are paid more than men on this measure, by {abs(_gap_left):.1f}%. There is nothing to fix on this measure.")
    else:
        _wf_aria = (f"Waterfall chart. The starting pay gap is {_gap_start:.1f}%. Fair reasons explain {_gap_explained:.1f} points of it. "
                    f"A gap of {_gap_left:.1f}% is left over, and fixing that part costs {fmt(M['cost_to_fix'])}.")
    # Frame sized to the content exactly: 62px answer box + 10px gap
    # + 250px chart = 322 — no pooled blank under the picture.
    d3_component("gapWaterfall", {"steps": _wf_steps, "aria": _wf_aria}, WATERFALL_JS, height=322, aria_label=_wf_aria)
    st.markdown("#### How we check whether it's getting better")
    if PRIOR is None:
        st.write("One of the checks is to run this same fairness check on last cycle's staff list and line the two cycles up side by side. Your file is a single staff list, so there is no last cycle in it to line up against — drop in last cycle's list the same way, and the app would put the two side by side in the same way. Lining the cycles up, cycle after cycle, is how we check whether it's getting better.")
    else:
        st.write(f"One of the checks is to run this same fairness check on last cycle's staff and line the two cycles up side by side. Last cycle's check gave a starting gap of {PRIOR['raw_gap_pct']:.1f}% and a gap left after fair reasons of **{PRIOR['adjusted_gap_pct']:.1f}%**; this cycle's check gives a starting gap of {M['raw_gap_pct']:.1f}% and a gap left of **{M['adjusted_gap_pct']:.1f}%** — a difference of {PRIOR['adjusted_gap_pct']-M['adjusted_gap_pct']:.1f} points between the two cycles. Lining the cycles up the same way, cycle after cycle, is how we check whether it's getting better; what to make of the difference is a judgement for the people reading it.")
        st.caption("The system keeps each cycle's result and lines the cycles up side by side in seconds — by hand, rebuilding last cycle's check from old files takes days.")
    st.write(f"**If we do nothing, money walks out of the door.** {M['compression_risk_n']} long-serving people are at risk of pay compression. If about 1 in 5 of them ({LEAVE_SHARE:.0%}) leaves within a year over pay, and replacing each person costs about half a year's pay ({REPLACE_SHARE:.0%} of their average pay of {fmt(M['compression_mean_base'])}), then **about {fmt(DO_NOTHING_COST)} would be at risk from people leaving over pay**. Those two shares (1 in 5 leaving; half a year's pay to replace) are stated assumptions, shown so you can judge them — the headcount and the pay are this check's worked-out numbers.")
    _doing_nothing_block("**Pay now or pay more later — where that risk sits, group by group:**")
    _pay_openness_section()
    nav_buttons("1. Overview")

def _pay_openness_section():
    """The pay-openness summary near the foot of the Overview: the
    laws in one line and the US readiness table, place by place,
    at the foot of the page. (The how-we-work detail
    that used to sit here is folded into the 'How it works' section
    near the top of the page — one how-it-works place. The
    European-rule trigger list is NOT here — it comes from the
    flagged groups, so it lives on the Fair Pay page.)"""
    st.markdown("---")
    st.markdown("**Pay-openness laws in one line:** several US states require pay ranges in job adverts, and the European rule adds gap reporting plus a joint pay review where a gap of 5% or bigger cannot be explained by fair reasons. The table below has the US places one by one. General information, not legal advice.")
    st.markdown("#### Ready for the pay-openness rules, place by place")
    st.caption("The system matches every place we employ people to the rules that apply there in seconds — working that out place by place by hand is a research project.")
    _law_show = pd.DataFrame(LOCATION_LAWS, columns=["Place","Pay range in job adverts?","Pay data reporting?","What it means for us"])
    st.dataframe(_law_show, use_container_width=True, hide_index=True)
    st.write("This is a general summary, not legal advice — ask a lawyer to check the current law for every place you employ people.")
def page_jobs():
    # No hero strip on this page (Melissa, second review): the stat
    # cards that used to sit here ("Steps in every ladder: 9",
    # "Kinds of job: 10", "Bonuses start at: Level 5", "Stock awards
    # start at: Level 6") are removed — the page opens with the bands
    # box and its explanation lines.
    bands_box()
    st.write("Job summaries are a guide built into this app. Your staff list does not need summaries in it — if your file has job titles only, the app matches each title to a level and the summary shown is the standard one for that level. Adding your own job summary is optional, and only needed for a title that isn't in the list.")
    st.markdown("**★ The pay range columns are optional: if your file leaves them out, the app builds the ranges itself — and tells you it did.**")
    st.write("Pick a kind of job. Then click a level in the ladder to see what it pays, what the work looks like, and what it takes to reach the next level.")
    fam=st.selectbox("Kind of job (job family)", list(FAMILIES) + ["Whole company"])
    _steps=["1","2","3","4","5A","5B","6","7","8"]
    st.markdown("#### The career ladder")
    if fam == "Whole company":
        st.write("Pick a kind of job above to see its ladder.")
    else:
        click_line("Click a bar in the picture — that bar lights up and its job summary opens right under the ladder.")
        career_ladder_3d(fam)
    _step_order_tbl = {s: i for i, s in enumerate(_steps)}
    if fam == "Whole company":
        st.markdown("#### Job titles in the whole company")
        st.write("Every level in every kind of job, with the years of experience that usually go with it and the pay range for the level. These ranges use one standard location (Remote US) so the levels can be compared fairly; each person's own range uses the location where they work.")
        _all_table = arch.assign(_so=arch["step"].map(_step_order_tbl)).sort_values(["family", "_so"])
        titles_table = pd.DataFrame({
            "Kind of job": [r.family for r in _all_table.itertuples()],
            "Level": [f"Level {r.step}" for r in _all_table.itertuples()],
            "Job title": [r.title_example for r in _all_table.itertuples()],
            "Years of experience (a guide, not a rule)": [r.experience_guide for r in _all_table.itertuples()],
            "Pay range (low \u2013 top)": [f"{fmt(r.band_min)} \u2013 {fmt(r.band_max)}" for r in _all_table.itertuples()]})
    else:
        st.markdown(f"#### Job titles in {fam}")
        st.write("Every level in this department, with the years of experience that usually go with it and the pay range for the level. These ranges use one standard location (Remote US) so the levels can be compared fairly; each person's own range uses the location where they work.")
        _fam_table = arch[arch.family==fam].sort_values("step", key=lambda col: col.map(_step_order_tbl))
        titles_table = pd.DataFrame({
            "Level": [f"Level {r.step}" for r in _fam_table.itertuples()],
            "Job title": [r.title_example for r in _fam_table.itertuples()],
            "Years of experience (a guide, not a rule)": [r.experience_guide for r in _fam_table.itertuples()],
            "Pay range (low \u2013 top)": [f"{fmt(r.band_min)} \u2013 {fmt(r.band_max)}" for r in _fam_table.itertuples()]})
    st.dataframe(titles_table, use_container_width=True, hide_index=True)
    st.markdown("#### Job Leveler — pick a job title to see its level and pay range; for a title that isn't listed, our check points to a level, with the reasons why")
    st.caption("Time saved: a fast first pass at leveling job titles and summaries. How it works, in plain words: picking a listed title shows the level and pay range the architecture gives it, with nothing to upload. For a title that isn't listed, the check looks for words that point to the size of the job (like 'manages a team' or 'sets strategy') and shows you which words drove the answer. A person always confirms the level.")
    _opts = _all_title_options()
    _labels = [o[0] for o in _opts] + ["Add your own title"]
    _pick = st.selectbox("Job title", _labels, key="lvl_title_pick")
    if _pick != "Add your own title":
        _label, _pfam, _plvl, _pstep = _opts[_labels.index(_pick)]
        _prow = arch[(arch.family == _pfam) & (arch.step == _pstep)].iloc[0]
        st.write(f"**{_label.split(' \u2014 ')[0]}** is a **Level {_pstep}** job in {_pfam}. Pay range for this title (Remote US): **{fmt(_prow.band_min)} \u2013 {fmt(_prow.band_max)}** (middle {fmt(_prow.band_mid)}).")
    else:
        st.caption("Only needed for a title that isn't in the list.")
        custom_title = st.text_input("Your job title", key="lvl_title_custom")
        uploaded = st.file_uploader("Upload a job summary instead of typing", type=["txt","md"], key="lvl_upload")
        st.caption("How information comes in: load a job summary file here, or paste the text below — the check reads only what you give it. Works with plain text files (.txt or .md)")
        pasted = st.text_area("or paste it here", "Senior specialist who owns a process independently, solves complex problems and coaches junior team members.", key="lvl_paste")
        desc_text = pasted
        if uploaded is not None:
            desc_text = uploaded.getvalue().decode("utf-8", errors="ignore")
            st.write(f"**Job summary loaded from your file** (the first part of it): {desc_text[:400]}")
        if st.button("Check the level for this job"):
            lv,reasons=leveler_suggest(f"{custom_title.strip()}. {desc_text}"); st.success(f"Our check points to Level {lv} for \u201c{custom_title.strip()}\u201d — because: {'; '.join(reasons)}.")
    st.markdown("#### Same job, written many different ways")
    st.write("Start with one job gets typed in many ways. If the names do not match, the same job looks like different jobs and pay cannot be compared fairly. This system matches them up:")
    _samples = ["SR OPS SPECIALIST","Sr. Ops Spec.","OPERATIONS SPECIALST III","ops specialist (senior)","Snr Specialist - Operations"]
    _cleaned = [clean_title(x) for x in _samples]
    messy=pd.DataFrame({"How it was typed in the file":_samples,
                        "Clean job title":[c[0] for c in _cleaned],
                        "Level":[f"Level {c[2]}" for c in _cleaned]})
    st.dataframe(messy, use_container_width=True)
    with st.expander("The check reads — how we got here in the jobs and pay bands"):
        st.markdown(
         "The steps below are the method — what the check does for any company. The figures in them are the ones from this check.\n"
         "1. **Start with the middle pay for a level.** Level 1 starts from a set amount, and the middle pay grows by the same rise (times 1.27) for each level up to Level 8.\n"
         "2. **Adjust for the kind of job and the location.** Some kinds of work pay more in the outside market, and some places cost more to live in, so the middle pay is raised or lowered by a set percentage for the kind of job and for the location. The ranges on this page use one standard location (Remote US) so levels can be compared fairly; each person's own range uses the location where they work.\n"
         "3. **Build the range around the middle.** The low end is 85% of the middle and the top end is 115% of the middle — the same rule for every job, so no range is set on its own.\n"
         "4. **Add the level's bonus and stock, where the level is eligible.** Bonuses start at Level 5 — levels 1–4 are not eligible for a bonus. Stock awards start at Level 6, and they are not guaranteed: some people at Level 6 and above get one and some do not. The bonus aim (as a % of base pay) and the stock award range are set by level in one table — higher levels get a bigger share of their pay from bonus and stock.\n"
         "5. **Write the job down.** The summary, the decisions the person owns, the skills needed, and what a person needs to show to be ready for the next level is written for each level, so what a promotion takes is the same standard for everyone.\n"
        )
    nav_buttons("2. Jobs, Levels & Career Paths")

def page_fairpay():
    _line = _flag_line()
    _tri_line = _triage_at_line(_line)
    _cost_line = _cost_at_line(_line)
    hero(f"This page shows how the fairness check works: pay compared like with like, every group with a gap of {_line}% or bigger flagged and given a label, and a fix priced person by person. The check would leave a gap of {M['adjusted_gap_pct']:.1f}% after fair reasons — the problems sit in specific kinds of jobs at specific levels, not everywhere, and fixing them would cost {fmt(_cost_line)} on the {_line}% line.",
         [("Pay gap left after fair reasons:", f"{M['adjusted_gap_pct']:.1f}%",
           "the leftover gap, women versus men — still there after fair reasons"),
          (f"Groups where the leftover pay gap (women versus men) is {_line}% or bigger:", f"{len(_tri_line)}"),
          (f"Cost to fix (on the {_line}% line):", fmt(_cost_line)),
          ("People paid inside their range:", f"{M['pct_in_band']:.1f}%")])
    # One order for the whole gender check, each number stated once:
    # what the check is, then the range position as figures with the
    # split, and overtime and stock as paired comparisons — and the
    # method after them, with no number repeated in prose. (The gap
    # waterfall lives on Page 1 only — Melissa, Dec 10: once, not on
    # both pages.) All figures are from the active dataset, so an
    # uploaded file moves every one.
    st.write("What this check is: it compares the pay of women and men doing the same work, and the pay of each race group — White included — with the company as a whole \u2014 holding the <u><strong>fair reasons</strong></u> equal (same kind of job, same level, same location, same time in the job, same performance). What is still there after that is the <u><strong>leftover gap</strong></u> (the pay difference still there after fair reasons are held equal — the part nobody has explained yet). It answers one question: is anyone paid less because of who they are, rather than because of the work they do? Sex and race are only ever used to check \u2014 never to set anyone's pay. The sex check is women versus men throughout this page.", unsafe_allow_html=True)
    _explanation_link("3. Fair Pay & Open Pay Ranges", "explain_link_fairpay")
    st.markdown("#### Where people sit in their pay range")
    _rg_total = len(df)
    _rg_below = int(M['below_min_n']); _rg_above = int(M['above_max_n'])
    _rg_inside = _rg_total - _rg_below - _rg_above
    _rg_below_pct = (_rg_below / _rg_total * 100) if _rg_total else 0.0
    _rg_above_pct = (_rg_above / _rg_total * 100) if _rg_total else 0.0
    _rg_cols = st.columns(3)
    stat_card(_rg_cols[0], "Below the low end of their range:", f"{_rg_below:,} people — {_rg_below_pct:.1f}%")
    stat_card(_rg_cols[1], "Inside their range:", f"{_rg_inside:,} people — {M['pct_in_band']:.1f}%")
    stat_card(_rg_cols[2], "Above the top end of their range:", f"{_rg_above:,} people — {_rg_above_pct:.1f}%")
    _rg_inside_pct = max(0.0, 100.0 - _rg_below_pct - _rg_above_pct)
    st.markdown(
        f'<div style="display:flex; width:100%; height:26px; border-radius:6px; overflow:hidden; margin:4px 0 8px 0;">'
        f'<div style="width:{_rg_below_pct:.2f}%; background:#b1611a;"></div>'
        f'<div style="width:{_rg_inside_pct:.2f}%; background:#14497e;"></div>'
        f'<div style="width:{_rg_above_pct:.2f}%; background:#66788d;"></div></div>'
        f'<div style="font-size:13.5px; line-height:1.6; color:#33475e; margin:0 0 6px 0;">Below the low end: {_rg_below:,} people ({_rg_below_pct:.1f}%) · '
        f'Inside their range: {_rg_inside:,} people ({M["pct_in_band"]:.1f}%) · '
        f'Above the top end: {_rg_above:,} people ({_rg_above_pct:.1f}%)</div>',
        unsafe_allow_html=True)
    st.caption("This bar moves with the numbers: its three parts are sized by the percentages in the file on screen, so a different file — or a different quarter — redraws the bar.")
    st.caption("The pay ranges themselves live on the Jobs, Levels & Career Paths page.")
    st.markdown("#### The rest of pay: overtime, bonuses and stock awards")
    st.write("Base pay is not the whole paycheck. This part checks the rest the same way — men and women side by side. Overtime is shown as a share of base pay for levels 1–4: if men earn more of their pay as overtime, they take home more even at the same base pay. Bonuses start at level 5, so the bonus figures are the middle bonus at level 5 and above. Stock awards start at level 6 and are not guaranteed, so the stock figures are the middle award at level 6 and above. A gap in any of the three means one group is getting more of that piece of pay than the other.")
    def _fp_pair(title, men_val, men_txt, women_val, women_txt):
        def _fv(x):
            try:
                x = float(x)
            except (TypeError, ValueError):
                return 0.0
            return 0.0 if x != x else x
        _top = max(_fv(men_val), _fv(women_val)) or 1.0
        _row = ('<div style="display:flex; align-items:center; gap:8px; margin:0 0 6px 0;">'
                '<div style="width:52px; font-size:13.5px; color:#33475e;">{lab}</div>'
                '<div style="flex:1; background:#eef4fb; border-radius:5px; height:20px;">'
                '<div style="width:{w:.1f}%; background:{c}; height:20px; border-radius:5px;"></div></div>'
                '<div style="width:86px; font-size:14px; font-weight:600;">{t}</div></div>')
        return (f'<div style="font-size:14.5px; font-weight:600; color:#14497e; margin:0 0 6px 0;">{title}</div>'
                + _row.format(lab="Men", w=_fv(men_val) / _top * 100, c="#14497e", t=men_txt)
                + _row.format(lab="Women", w=_fv(women_val) / _top * 100, c="#6b95c3", t=women_txt))
    _fp_pair_cols = st.columns(3)
    _fp_pair_cols[0].markdown(_fp_pair(
        "Overtime in levels 1\u20134, as a share of base pay",
        M['overtime_pct_male'], f"{M['overtime_pct_male']:.1f}%",
        M['overtime_pct_female'], f"{M['overtime_pct_female']:.1f}%"), unsafe_allow_html=True)
    _bonus_pool = df[df.level >= 5] if "bonus" in df.columns else df.iloc[0:0]
    _bonus_men = _bonus_pool[_bonus_pool.gender == "Male"].bonus
    _bonus_women = _bonus_pool[_bonus_pool.gender == "Female"].bonus
    if len(_bonus_men) and len(_bonus_women) and float(_bonus_pool.bonus.sum()) > 0:
        _fp_pair_cols[1].markdown(_fp_pair(
            "Middle bonus, level 5 and above",
            float(_bonus_men.median()), fmt(float(_bonus_men.median())),
            float(_bonus_women.median()), fmt(float(_bonus_women.median()))), unsafe_allow_html=True)
    else:
        _fp_pair_cols[1].markdown(
            '<div style="font-size:14.5px; font-weight:600; color:#14497e; margin:0 0 6px 0;">'
            'Middle bonus, level 5 and above</div>'
            '<div style="font-size:13.5px; color:#33475e;">No bonus figures in this file at level 5 and above, so there is no bonus comparison to show.</div>',
            unsafe_allow_html=True)
    _fp_pair_cols[2].markdown(_fp_pair(
        "Middle stock award, level 6 and above",
        M['equity_median_male'], fmt(M['equity_median_male']),
        M['equity_median_female'], fmt(M['equity_median_female'])), unsafe_allow_html=True)
    # The check reads — method only. Every number it used to restate
    # in prose (the gap walkthrough, the range counts, the overtime
    # and stock figures) is stated once, in the pictures and figures
    # above; this box says how the check works and nothing else. The
    # one figure that stays is the non-binary leftover: it appears in
    # no picture, so it is not a repeat.
    st.write("How the check works: a standard math check (called regression) that compares people in the same kind of job, at the same level, in the same location. Sex is used only to check for fairness here \u2014 never to set anyone's pay.")
    st.write(f"For staff who are neither women nor men in the file (recorded as non-binary), the leftover gap is {M['adjusted_gap_nb_pct']:.1f}% \u2014 that group is small, so this number is less certain.")
    if not df.attrs.get("performance_in_file", True):
        st.write("This file had no performance figures, so performance wasn't held equal in this check \u2014 the other fair reasons were. If your file carries performance ratings, those ratings are what's held equal; the check never needs old ratings and never compares old ones with new ones.")
    with st.expander("The check reads — how we got here in the fair pay check"):
        st.markdown(
         "The steps below are the method — what the check does for any company. The figures in them are the ones from this check.\n"
         "1. **Compare like with like.** A statistical check (called regression) compares people in the same kind of job, at the same level, in the same location, and accounts for time in the job and work performance. Sex is used only for this fairness check — never to set pay.\n"
         "2. **Split the starting gap.** The starting (raw) gap minus the gap left over after step 1 is the part explained by fair reasons; what is left is the part those reasons do not explain.\n"
         "3. **Check group by group.** Every group with at least 8 women and 8 men in the same kind of job at the same level is measured. A gap of 5% or bigger is flagged. It is labeled 'Explained' if the men in the group have been in the job much longer (2.5 years or more), 'Write down the reason' for a smaller gap with some time difference, and 'Fix the pay' otherwise.\n"
         "4. **Price the fix person by person.** People below the low end of their range are costed up to that low end. Women in 'Fix the pay' groups are costed a raise equal to their group's gap, never above the top of their range. The two costs are added together.\n"
         "5. **Check the rest of pay the same way.** Overtime (levels 1–4), bonuses (level 5 and above — the only levels that can get a bonus), and stock awards (level 6 and above) are each compared between men and women using the middle amount for each group.\n"
         "6. **Run the same check with race as the lens.** The race check on this page uses the identical steps and the identical fair reasons, with every group — White included — measured compared with the company as a whole. A company-wide leftover gap is only shown for a group with at least 30 people in it, and a job-and-level group is only flagged where the group and the rest of that same job and level each have at least 8 people — smaller than that, one person's pay can swing the number, so we do not show a shaky figure.\n"
         "7. **One method for the combined race picture.** The blocks use this identical check inside each group of staff \u2014 all staff, women, and men \u2014 each group compared with that whole, White included, and women versus men in the first block.\n"
        )
    st.markdown(f"#### Groups where the leftover pay gap (women versus men) is {_line}% or bigger")
    _flag_line_control()
    _cells_456 = gender_flag_cells()
    _n4 = int((_cells_456.gap_pct >= 4).sum()); _n6 = int((_cells_456.gap_pct >= 6).sum())
    st.caption(f"Groups are flagged at {_line}% or bigger — the leftover gap for the group (women versus men) is {_line}% or bigger. In each group below, the women's middle pay sits at least {_line}% below the men's middle pay in the same kind of job at the same level. The labels are how we sort the groups — they are not orders. How we got 5%: the standard line is borrowed from the European joint-review rule, which treats a gap of 5% or bigger as the point where a group gets flagged and looked at jointly — US law sets no percentage. Move the line above and everything moves with it: at 4%, {_n4} of these groups flag; at 5%, {len(M['triage'])}; at 6%, {_n6} — and the cost to fix is repriced on whichever line is on screen.")
    st.markdown(
     '<div class="flag-key">'
     '<span><span class="sw" style="background:#b1611a"></span><b>Fix the pay</b> \u2014 the label where the check points to raising pay to close the gap</span>'
     '<span><span class="sw" style="background:#96702a"></span><b>Write down the reason</b> \u2014 a fair reason may exist; the label means the reason gets written down and checked</span>'
     '<span><span class="sw" style="background:#66788d"></span><b>Explained</b> \u2014 a fair reason we can already see explains the gap</span>'
     '</div>', unsafe_allow_html=True)
    if len(_tri_line):
        tri_show=_tri_line.assign(action=_tri_line.action.map({"Adjust":"Fix the pay","Justify":"Write down the reason","Explained":"Explained"})).rename(columns={"family":"Kind of job","level":"Level","n_female":"Women in the group","n_male":"Men in the group","gap_pct":"Pay gap (%)","tenure_diff":"Difference in years in the job (men minus women)","action":"Label"})
        # The years-difference column reads as words, not as a number
        # to line up against the pay columns: as text it sits to the
        # left with the words of the table, not far right with the
        # figures.
        tri_show["Difference in years in the job (men minus women)"] = tri_show["Difference in years in the job (men minus women)"].map(lambda v: f"{float(v):.1f}")
        st.dataframe(tri_show, use_container_width=True)
    elif not len(gender_flag_cells()):
        # No cell in this file meets the minimum sizes, so there is no
        # table to show — one plain line instead of a bare empty table.
        st.write("No groups in this file are big enough to check — a group needs at least 8 women and 8 men in the same kind of job and level before the check can read it.")
    else:
        st.write(f"No group in this check reaches the {_line}% flag line — every group the check could measure sits under it.")
    st.write(f"Groups flagged on the {_line}% line: **{len(_tri_line)}** · Groups labeled 'Fix the pay': **{int((_tri_line.action=='Adjust').sum()) if len(_tri_line) else 0}**")
    st.markdown("#### The same check, with race and gender as the lens")
    st.write("Race and gender are **lenses**, never fair reasons and never inputs that set pay. The gender check compares women versus men; the race check works the same way, with the same fair reasons held equal — kind of job, level, location, time in the job, performance. For race, each group's figure is how its pay compares with the company as a whole once those fair reasons are held equal — White is one of the groups in the list, with its own figure, not the yardstick the others are measured from. A gap is only shown for a group with at least 30 people in it. The picture below carries both checks together: women versus men, and by race.")
    st.markdown("#### The flagged groups in one picture")
    # The chart is fed EVERY group cell the check measured (see
    # gender_flag_cells), biggest gap first, showing the 30 biggest —
    # so its 4/5/6 choice recounts honestly at 4% and 6%, not just
    # at the standard 5%. The counts over the full set go over with the
    # rows. The chart itself draws ONLY the groups at or above the
    # picked line (see FLAG_BARS_JS): a below-line bar carrying a
    # 'Fix the pay' label would contradict the flag rule, so below-
    # line groups are not drawn at all.
    _flag_cells = gender_flag_cells()
    _flag_counts = {line: int((_flag_cells.gap_pct >= line).sum()) for line in (4, 5, 6)}
    _flag_chart = _flag_cells.head(30).copy()
    _flag_chart["display_action"] = _flag_chart.action.map(
        {"Adjust": "Fix the pay", "Justify": "Write down the reason", "Explained": "Explained"})
    _flag_colors = {"Fix the pay": "#b1611a", "Write down the reason": "#96702a", "Explained": "#66788d"}
    _flag_rows = [{"label": f"{r.family} \u2014 Level {int(r.level)}", "gap": float(r.gap_pct),
                   "family": r.family, "level": int(r.level), "everyone": True,
                   "action": r.display_action, "color": _flag_colors[r.display_action],
                   "people": int(r.n_female) + int(r.n_male)}
                  for r in _flag_chart.itertuples()]
    # The race cells join the same picture (eighth review): ONE
    # chart, two labeled blocks \u2014 women versus men, and by race
    # (each group compared with everyone in its job and level as a
    # whole) \u2014 under the one 4/5/6 choice, with the one click
    # panel beside it serving both blocks. The count line adds the
    # two measured sets together; each block also carries its own
    # counts.
    _race_cells_all = race_flag_cells()
    _race_flag_counts = {line: int((_race_cells_all.gap_pct >= line).sum()) for line in (4, 5, 6)}
    _race_flag_rows = [{"label": f"{r.family} \u2014 Level {int(r.level)} \u2014 {r.group}", "gap": float(r.gap_pct),
                        "action": "Needs a look" if float(r.gap_pct) >= 5 else "Under the 5% line",
                        "color": "#b1611a" if float(r.gap_pct) >= 5 else "#66788d",
                        "people": int(r.n_group)} for r in _race_cells_all.head(30).itertuples()]
    _merged_counts = {line: _flag_counts[line] + _race_flag_counts[line] for line in (4, 5, 6)}
    _flag_blocks = [
        {"title": "Women versus men",
         "subtitle": ["Each bar is one kind of job at one level — how much less the women in it",
                      "are paid than the men, once fair reasons are held equal."],
         "rows": _flag_rows,
         "counts": _flag_counts, "total": int(len(_flag_cells))},
        {"title": "By race",
         "subtitle": ["Each bar is one kind of job at one level — how much less that race group",
                      "is paid than everyone in it as a whole, once fair reasons are held equal."],
         "rows": _race_flag_rows,
         "counts": _race_flag_counts, "total": int(len(_race_cells_all))},
    ]
    _flag_aria = ("Bar chart of the flagged groups, in two blocks: women versus men, and by race. "
                  "Only the groups with a leftover gap at or above the percentage picked above the chart are drawn, and each drawn bar is labeled with its gap and the label the check's rule gives it. "
                  "Clicking a bar shows that group's figures in a box beside that line.")
    # The percentage for the picture is picked HERE, on the page —
    # not inside the chart's frame — so the app itself holds the
    # pick on every rerun and sizes the frame from the number of
    # groups that pick actually draws (see the height below). Three
    # plain choice buttons, no dragging: the red slider it replaces
    # did not move for Melissa in Safari and did not say what it did.
    _pic_line = _line
    st.write(f"**The picture is drawn on the {_pic_line}% line** — move it with the 4% / 5% / 6% buttons above the flagged table.")
    # The rows the picked percentage draws, and the block title bands
    # (title plus its two-line explanation) it leaves standing — a
    # block with nothing at or above the pick drops its title too
    # (see applyLine in FLAG_BARS_JS) — the frame is exactly those
    # rows and title bands tall, at every pick.
    _n_draw = sum(1 for r in _flag_rows + _race_flag_rows if r["gap"] >= _pic_line)
    _n_titles = sum(1 for _rows in (_flag_rows, _race_flag_rows)
                    if any(r["gap"] >= _pic_line for r in _rows))
    d3_component("flaggedGroupsAll", {"blocks": _flag_blocks, "aria": _flag_aria, "panel": "side",
                                      "counts": _merged_counts, "line": _pic_line,
                                      "splitCounts": {"sex": _flag_counts,
                                                      "race": _race_flag_counts},
                                      "clickLine": "Click a bar to see the group's figures beside that line.",
                                      "total": int(len(_flag_cells)) + int(len(_race_cells_all))}, FLAG_BARS_JS,
                 # +76 (not +58): the count line now states the
                 # sex/race split and can wrap to a second line at
                 # narrower widths; the frame carries that line so
                 # the last row is never clipped.
                 height=_n_draw * 46 + _n_titles * 62 + 76, aria_label=_flag_aria)
    _race_overall = RACE["by_group"][RACE["by_group"].shown]
    if len(_race_overall):
        _ro_bits = " · ".join(
            f"{_r.group} " + ("0.0%" if round(float(_r.leftover_gap_pct), 1) == 0
                               else f"{float(_r.leftover_gap_pct):+.1f}%".replace("-", "−"))
            for _r in _race_overall.itertuples())
        st.write(f"**The leftover gap by race, company-wide** (each group compared with the company as a whole, White included): {_ro_bits}.")
        st.write("What needs fixing, in plain words: company-wide, the race gaps above are small. The by-race bars in the picture are different — each one is a specific kind of job at a specific level where that race group is paid less than everyone in that group as a whole. Each of those needs a person to look at it: write down the reason, or fix the pay.")
    st.write(f"**Cost to fix the problem: {fmt(_cost_line)}** — priced on the {_line}% line on screen. On the standard 5% line it is {fmt(M['cost_to_fix'])}.")
    st.write("Two phrases, two things: the cost to fix (the fix money) is the dollars — the raises that bring people below their range up to the low end and close the gaps in the 'Fix the pay' groups. Closing the gap is what spending that money does to the leftover gap itself.")
    st.write("The budget for fixing pay sits on the Money View page, with Finance.")
    st.write("The fix list — one row per person, with the raise each person would get — is on the Export page.")
    st.caption(f"The system builds the fix list person by person — all {len(FIXLIST):,} people who get a raise, with the exact amount for each — in seconds. Putting that list together by hand from the tables above would take days. The groups flagged on this page are the same groups the fix list is priced from.")
    st.markdown("#### The leftover gap, by group — women versus men, and by race")
    st.write("Every company-wide comparison in one picture, in blocks: women versus men, then by race \u2014 for everyone, for women, and for men, with White in the list like every other group. Orange means paid less than the whole, blue means paid more, once the fair reasons are held equal. Zero means level with the company as a whole (in the women and men blocks, level with women as a whole and men as a whole). A group with fewer than 30 people is hatched and worded instead of given a number \u2014 too few people to judge.")
    def _race_block_rows(_view_name, _sub, _suffix, _against, _rename=None):
        _pop = RACEPOP[RACEPOP.view == _view_name]
        _rows = []
        for _r in _pop.itertuples():
            _g = _sub[_sub.race_ethnicity == _r.group]
            _rows.append({"group": (_rename or {}).get(_r.group, _r.group) + _suffix,
                          "gap": float(_r.leftover_gap_pct), "n": int(_r.n),
                          "median": fmt(float(_g.base_salary.median())) if len(_g) else "",
                          "shown": bool(_r.shown), "against": _against})
        return _rows
    _rb_women = df[df.gender == "Female"]
    _rb_men = df[df.gender == "Male"]
    _race_blocks = [
        {"title": "Women versus men", "rows": [
            {"group": "Women", "gap": float(M["adjusted_gap_pct"]), "n": int(len(_rb_women)),
             "median": fmt(M["median_base_female"]), "shown": True, "against": "men"}]},
        {"title": "By race — everyone",
         "rows": _race_block_rows("All staff", df, "", "the company as a whole")},
        {"title": "By race — women",
         "rows": _race_block_rows("Women", _rb_women, " women", "women as a whole",
                                  {"Hispanic/Latino": "Hispanic/Latina", "White": "White"})},
        {"title": "By race — men",
         "rows": _race_block_rows("Men", _rb_men, " men", "men as a whole")},
    ]
    _race_aria = ("Bar chart of the pay gap left after fair reasons, by group, in four blocks: women versus men; "
                  "by race for everyone, for women, and for men, with White in the list like every other group. "
                  "Zero means level with the company as a whole. Clicking a bar shows that group's figures beside the chart.")
    click_line("Click a bar to see the group's figures beside the chart.")
    d3_component("raceCombined", {"blocks": _race_blocks, "aria": _race_aria, "panel": "side"},
                 RACE_COMBINED_JS, height=30 + sum(34 + 36 * len(_b["rows"]) for _b in _race_blocks),
                 aria_label=_race_aria)
    _rg = RACE["by_group"][RACE["by_group"].shown]
    if len(_rg):
        def _signed_pct(v):
            return "0.0%" if round(float(v), 1) == 0 else f"{float(v):+.1f}%".replace("-", "−")
        # Starting gaps are worked out here, from the staff list on
        # screen: each group's middle pay compared with everyone's
        # middle pay, White included like every other group. (They
        # used to ride in from the cached engine bundle, which is
        # how the old versus-White figures survived a redeploy live
        # under the new heading.)
        _all_med = float(df.base_salary.median())
        _start_gap = {g: (1 - float(df[df.race_ethnicity == g].base_salary.median()) / _all_med) * 100
                      if _all_med else 0.0 for g in _rg.group}
        _rg_show = pd.DataFrame({
            "Group": _rg.group,
            "People": _rg.n,
            "Middle pay": _rg.median_base.map(fmt),
            "Starting gap compared with everyone (%)": _rg.group.map(
                lambda g: _signed_pct(round(_start_gap[g], 1))),
            "Gap left after fair reasons, compared with everyone (%)": _rg.leftover_gap_pct.map(_signed_pct)})
        st.dataframe(_rg_show, use_container_width=True, hide_index=True)
        if len(_rg) > 1:
            _worst = _rg.leftover_gap_pct.abs().max()
            st.write(f"**What this shows:** in plain words, once fair reasons are held equal, the race gaps compared with the company as a whole are near zero — the biggest one in the table is {_worst:.1f} points either way, next to {M['adjusted_gap_pct']:.1f}% for women versus men. The starting differences are explained by the mix of jobs, levels and locations people are in — so who gets hired and promoted into which jobs still matters, even when pay for the same work is fair.")
        else:
            st.write("**What this shows:** everyone in this file is in one race group, so each figure is that group compared with itself as the whole company.")
    else:
        # No group reaches the 30 people the check needs before it shows
        # a company-wide figure — a plain line, never a bare empty table.
        st.write("No group in this file has the 30 people the check needs before it shows a company-wide figure, so this part of the check has nothing to show for this file.")
    _trigger = M["triage"][M["triage"].action.isin(["Adjust","Justify"])] if len(M["triage"]) else M["triage"]
    st.markdown("#### Joint pay reviews — Europe and other countries")
    st.write("A joint pay review means the company and worker representatives go through a group's pay together and agree what to fix.")
    if len(_trigger) == 1:
        _trig_line = "In this check, 1 group is in that position."
    elif len(_trigger):
        _trig_line = f"In this check, {len(_trigger)} groups are in that position."
    else:
        _trig_line = "In this check, no groups are in that position."
    st.write(f"This app is for US companies. The 5% line it uses is borrowed from the European rule, because US law sets no percentage and the European line is the clearest standard there is. The European duty itself — a joint pay review where a group's leftover gap is 5% or bigger and fair reasons can't explain it, with pay-gap reporting starting June 2027 for larger employers — applies only if the company employs people in Europe. {_trig_line}")
    st.write("Other countries have their own versions of this closer look at pay gaps: Australia and Japan, for example, require large employers to report gender pay gaps, each in their own way — and this app doesn't check those rules. This is general information, not legal advice.")
    nav_buttons("3. Fair Pay & Open Pay Ranges")

def _log_session_check(kind, inputs, row):
    """Write one check into the session's working record — once. The
    same dedupe discipline as the chat: a check is logged only when its
    full input set differs from the last entry logged FOR THAT KIND in
    this session. The input set is hashed (kind, kind of job, level,
    place, pay, and the person for a promotion). Re-running the page,
    switching pages and coming back, or changing an unrelated widget
    leaves the inputs untouched, so nothing is added; changing the pay
    or the person changes the inputs, so the new check is added. The
    two kinds are tracked apart: comparing a fresh offer check against
    the record's last row overall — which may be a promotion — is what
    used to re-log BOTH checks on every rerun."""
    _key = hashlib.sha256(repr((kind,) + tuple(inputs)).encode("utf-8")).hexdigest()
    _last = st.session_state.setdefault("_last_check_keys", {})
    if _last.get(kind) == _key:
        return False
    _last[kind] = _key
    _row = dict(row)
    _row["_key"] = _key
    _row["_kind"] = kind
    st.session_state.setdefault("offer_checks", []).append(_row)
    return True

def page_offer():
    # The hero is filled at the END of this page's run (see the bottom
    # of page_offer): its locations line names the locations in the
    # active dataset. Three cards — job families, levels, locations.
    # There is no 'offers checked so far' card (Dec 10 review): on a
    # fresh visit nobody has checked anything, and the working record
    # below starts empty.
    _hero_ph = st.empty()
    st.markdown("**The whole pay package means everything together: base salary, yearly bonus, stock / ownership awards, and benefits such as health cover and retirement saving.**")
    st.markdown("#### Price a job \u2014 the best guess at fair pay")
    st.caption("Comparing our pay with the outside market is called benchmarking. Here the system learns the pattern in our own pay (machine learning \u2014 it finds what drives pay in our data) and uses it to guess a fair salary for a job.")
    st.write(f"**Our pay-guessing tool (its technical name is a Ridge model \u2014 a simple, steady kind of pattern-finder), taught on this staff list's data just now, and never given sex, race, or age to learn from:** on jobs it had not seen before (a held-back test set), its guess was off by about {fmt(M['model_mae'])} either way (technical name: MAE). It explains the pattern in pay well \u2014 a goodness score of {M['model_r2']:.3f} out of 1.000 (technical name: R-squared; 1.000 would be perfect) \u2014 compared with the usual rough guess (just using the middle pay of people in the same job and level), which was off by about {fmt(M['baseline_mae'])} either way. {M['top_drivers']}")
    # ONE job pick for the whole page (tenth review): a title picker
    # and a location picker, opening on a real title. The price, the
    # two offers and the offer checker all run on this one job \u2014
    # no section on the page asks for the job a second time.
    st.markdown("#### The job")
    _job_opts = _all_title_options()
    _job_labels = [o[0] for o in _job_opts]
    _job_default = next((i for i, o in enumerate(_job_opts)
                         if o[1] == "Operations" and o[2] == 4), 0)
    # The pick is also kept in a plain session key: widget state for
    # a page not on screen can be dropped on navigation, and the job
    # must not silently reset \u2014 or re-log its offer check \u2014 when
    # the reader leaves this page and comes back.
    _stored_title = st.session_state.get("_job_title_stored")
    if _stored_title in _job_labels:
        _job_default = _job_labels.index(_stored_title)
    _loc_labels = list(LOCATIONS)
    _stored_loc = st.session_state.get("_job_loc_stored")
    _loc_default = _loc_labels.index(_stored_loc) if _stored_loc in _loc_labels else 0
    _jc1, _jc2 = st.columns(2)
    _job_sel = _jc1.selectbox("Job title", _job_labels, index=_job_default, key="job_title")
    _job_loc = _jc2.selectbox("Location", _loc_labels, index=_loc_default, key="job_loc")
    st.session_state["_job_title_stored"] = _job_sel
    st.session_state["_job_loc_stored"] = _job_loc
    _job_o = _job_opts[_job_labels.index(_job_sel)]
    _job_fam, _job_level = _job_o[1], int(_job_o[2])
    st.caption("Pick the job once \u2014 everything on this page uses this job.")
    _xin_row = {"family":_job_fam,"level_label":f"L{_job_level}","location":_job_loc,"tenure_years":5}
    if df.attrs.get("performance_in_file", True):
        _xin_row["performance"] = 3
    xin=pd.DataFrame([_xin_row])
    pred=float(M["ridge_model"].predict(xin)[0]); lo,hi=pred-1.28*M["model_resid_std"], pred+1.28*M["model_resid_std"]
    _pc=st.columns(1); stat_card(_pc[0], "Best guess at fair pay:", fmt(pred), f"(Fair pay means what someone in the same job, at the same level, in the same location, with the same experience and results should earn.) The likely range around it is {fmt(lo)}\u2013{fmt(hi)} \u2014 about 80 out of 100 people in jobs like this are paid inside a range like this. One exact number would pretend we know more than we do.")
    _tmn, _tmid, _tmx = band_for(_job_fam, _job_level, _job_loc)
    st.markdown(
        f'<div style="font-size:16px; font-weight:700; color:#1f2a37; margin:2px 0 10px 0;">'
        f'Pay range for this title in {_job_loc}: {fmt(_tmn)}\u2013{fmt(_tmx)} (middle {fmt(_tmid)}).</div>',
        unsafe_allow_html=True)
    st.markdown("#### Compare two offers")
    st.write("Pick the job above and both offers fill in from the app's own figures for that job \u2014 Offer A at the best guess at fair pay, Offer B at the middle of the pay range. Change any figure and both offers add themselves up again, the same way: salary, plus the bonus aim, plus the stock that pays out that year, plus benefits, year by year.")
    # The offers open filled in from the job picked above: Offer A
    # at the model's best guess, Offer B at the middle of the range,
    # both with the level's standard bonus aim, the level's middle
    # stock award (times 4, for the 4 years) where the level gets
    # stock, and the standard benefits figure. Picking a different
    # job re-fills both offers; a figure typed over one stays until
    # the job changes.
    _aim = {1:0,2:0,3:0,4:0,5:15,6:20,7:30,8:45}[_job_level]
    _stock4 = 0
    if _job_level >= 6:
        _grants = df[(df.level == _job_level) & (df.equity_grant_value > 0)].equity_grant_value
        if len(_grants):
            _stock4 = int(round(float(_grants.median()) * 4))
    # The eight comparison inputs are keyed BY THE JOB PICKED (title
    # + location): a new job means new widget keys, so the inputs are
    # created fresh from this job's figures — Offer A at the best
    # guess, Offer B at the range middle, the level's bonus aim and
    # stock figure. An earlier build wrote the new job's figures into
    # shared session-state keys (Ab, Ae, \u2026) before creating the
    # widgets, and the already-created widgets kept showing the OLD
    # job's figures (and $0 stock for a Level 6 job) even though the
    # state itself had moved. Job-scoped keys make the refill
    # structural: figures typed over a job's defaults stay with that
    # job's keys, and picking another job can never inherit them.
    _offer_ns = f"{_job_labels.index(_job_sel)}x{_loc_labels.index(_job_loc)}"
    def offer(prefix, base_default, bonus_default, stock_default):
        st.markdown(f"**{prefix}**")
        b=st.number_input(f"{prefix} base salary (per year)", value=base_default, step=1000, key=f"{prefix}{_offer_ns}b")
        bo=st.number_input(f"{prefix} yearly bonus aim (% of base salary)", value=bonus_default, key=f"{prefix}{_offer_ns}bo")
        eq=st.number_input(f"{prefix} stock / ownership award \u2014 total over 4 years", value=stock_default, step=5000, key=f"{prefix}{_offer_ns}e")
        ben=st.number_input(f"{prefix} value of benefits per year", value=14000, step=1000, key=f"{prefix}{_offer_ns}ben")
        tot=b + b*bo/100 + eq/4 + ben
        return b, tot, eq
    col1,col2=st.columns(2)
    with col1: b1,t1,e1=offer("Offer A", int(round(pred)), _aim, _stock4)
    with col2: b2,t2,e2=offer("Offer B", int(round(_tmid)), _aim, _stock4)
    st.write(f"**Total pay package in year 1 \u2014 A: {fmt(t1)} vs B: {fmt(t2)}.** Stock awards are earned a piece at a time over 4 years (called vesting \u2014 here, 25% a year, and nothing in the first year, called a 1-year cliff): A's {fmt(e1)} stock award is worth about {fmt(e1/4)} a year once it starts paying out (after the first-year wait); B's {fmt(e2)} stock award is worth about {fmt(e2/4)} a year once it starts paying out (after the first-year wait).")
    scen=pd.DataFrame({"What happens to the stock value":["Falls by half (bad case)","Stays as expected (middle case)","Doubles (good case)"],
                       "Offer A \u2014 stock award over 4 years":[e1*.5,e1,e1*2],"Offer B \u2014 stock award over 4 years":[e2*.5,e2,e2*2]})
    st.dataframe(scen, use_container_width=True); st.caption("These are simple 'what if the stock is worth less or more' cases \u2014 including the effect of the company selling new shares, which makes each existing share worth a smaller slice of the company (called dilution). They are not predictions. Taxes differ from person to person and place to place, so get personal tax advice; this tool shows totals before tax only.")
    st.markdown("#### Offer Checker")
    st.write("Type the planned salary for the job picked above \u2014 the label below is the result.")
    of, ol, oloc = _job_fam, _job_level, _job_loc
    amt=st.number_input("Planned base salary", value=100000, step=1000)
    mn,mid,mx=band_for(of,ol,oloc)
    # The pay range for the job being checked sits in a box directly
    # under the salary box, so it is seen before the label below.
    st.markdown(
        f'<div style="border:2px solid #14497e; border-radius:8px; background:#eef4fb; '
        f'padding:10px 14px; font-size:16px; margin:2px 0 12px 0;">'
        f'Pay range for this title in {oloc}: <b>{fmt(mn)}–{fmt(mx)}</b> (middle {fmt(mid)}).</div>',
        unsafe_allow_html=True)
    # Peers are the people in the same kind of job, at the same level, IN THE
    # SAME PLACE — the same location the range above is for. Too few people in
    # that place (fewer than 5) and the comparison falls back to all places,
    # and says so.
    local_peers=df[(df.family==of)&(df.level==ol)&(df.location==oloc)]
    if len(local_peers)>=5:
        peers=local_peers; peer_place_note=f"in {oloc}"
    else:
        peers=df[(df.family==of)&(df.level==ol)]; peer_place_note="across all locations (too few people in this location to compare — comparing across all locations instead)"
    pct=float((peers.base_salary<amt).mean()*100) if len(peers) else 0
    verdict="INSIDE THE PAY RANGE" if mn<=amt<=mx else "BELOW THE PAY RANGE — a fairness and legal risk" if amt<mn else "ABOVE THE PAY RANGE — needs a senior sign-off and could create a fairness problem"
    # Closing verdict: the check always ends with a clear answer, a safer
    # number when the planned offer is not simply safe, and the next step.
    # Thresholds: outside the range is the hard stop; inside the range,
    # sitting above 75% of current staff or in the top quarter of the
    # range (75% or bigger of the way from the low end to the top end)
    # is the "near the very top" the flag text warns about. Worked out
    # before the verdict paragraph: the why-flagged sentence renders
    # only when the label is not "Safe to offer" (Dec 10 review).
    range_position = (amt-mn)/(mx-mn) if mx>mn else 0
    if not (mn<=amt<=mx):
        closing_verdict = "Do not offer as it stands"
    elif pct>75 or range_position>=0.75:
        closing_verdict = "Offer with care — a person must approve this and write down why"
    else:
        closing_verdict = "Safe to offer"
    # The pay range is stated ONCE, in the bordered line above; this
    # paragraph goes straight to the comparison (Dec 10 review).
    _verdict_para = f"**{verdict}.** This offer is higher than {pct:.0f}% of the people who already do that job at that level {peer_place_note} — in other words, {pct:.0f} out of every 100 of them are paid less than this."
    if closing_verdict != "Safe to offer":
        _verdict_para += " Why this system flagged it: where the offer sits in the range, and how it compares with current staff, are what drive this check. An offer outside the range, or near the very top, can create a brand-new fairness problem, so it needs a person's approval before it goes out."
    st.warning(_verdict_para)
    # The label itself gets a big box of its own, directly under the
    # checker inputs — the one thing on this page nobody should miss.
    _label_color = {"Safe to offer": "#1d7a3a",
                    "Do not offer as it stands": "#b3261e"}.get(
                        closing_verdict, "#b1611a")
    st.markdown(
        f'<div style="border:3px solid {_label_color}; border-radius:10px; '
        f'background:#eef4fb; padding:14px 18px; font-size:24px; font-weight:700; '
        f'color:#1f2a37; margin:10px 0;">Label for this offer: {closing_verdict}</div>',
        unsafe_allow_html=True)
    verdict_lines = []
    if closing_verdict != "Safe to offer":
        # A safer number from the real data for this job and place: the
        # middle pay of current staff in the same job, level AND place when
        # there are enough of them (5 or more) and that middle sits inside
        # the range; otherwise the middle of the pay range.
        local_peers = peers[peers.location==oloc]
        safer = None; safer_basis = ""
        if len(local_peers)>=5:
            local_mid = float(local_peers.base_salary.median())
            if mn<=local_mid<=mx and ((amt>mx and local_mid<amt) or (amt<mn and local_mid>amt) or (mn<=amt<=mx and local_mid<amt)):
                safer = local_mid; safer_basis = "what the middle current person in this job and location is paid"
        if safer is None:
            safer = float(mid); safer_basis = "the middle of the range"
        verdict_lines.append(f"**A safer offer: about {fmt(safer)}** ({safer_basis}).")
    verdict_lines.append("**Next step:** Finance, Human Resources, and the Department Head approve it in writing before the offer goes out, with the reason saved to the working record on the Money View for Finance page.")
    _verdict_text = "\n\n".join(verdict_lines)
    if closing_verdict == "Safe to offer":
        st.success(_verdict_text)
    elif closing_verdict == "Do not offer as it stands":
        st.error(_verdict_text)
    else:
        st.warning(_verdict_text)
    # Offer-checker memory: if an earlier check THIS SESSION was for the
    # same kind of job at the same level and did not come back simply
    # 'Safe to offer', say so under the label. The record itself sits
    # at the bottom of this page.
    _earlier = [r for r in st.session_state.get("offer_checks", [])
                if r["Kind of job"] == of and r["Level"] == ol and r["Label"] != "Safe to offer"]
    if _earlier:
        _prev = _earlier[-1]
        st.info(f"**You checked a similar offer this session** \u2014 {_prev['Planned offer']} in {_prev['Location']}: {_prev['Label']}. Its record is in the working record on the Money View for Finance page.")
    # The working record is real, and the bottom of this page shows it.
    # A check is logged when the planned salary is ENTERED OR CHANGED
    # for the job picked — not merely because the job pick changed.
    # The baseline (the job picked + the salary last logged for it)
    # is kept in the session: picking a different job re-baselines
    # without logging, so flipping between jobs never piles up rows
    # for checks nobody ran. The first time this page runs in a visit
    # there is no baseline: the record starts EMPTY (Dec 10 review —
    # nobody checked anything yet) and the baseline is simply set, so
    # the default salary showing on screen is not recorded until it
    # is touched. _log_session_check's own dedupe still guards
    # repeats of the identical check.
    _offer_row = {
        "When": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Kind of job": of, "Level": ol, "Location": oloc,
        "Planned offer": fmt(amt), "Pay range": f"{fmt(mn)}–{fmt(mx)}",
        "Label": closing_verdict,
        "Safer offer": (fmt(safer) if closing_verdict != "Safe to offer" else "—")}
    _offer_sig_now = (of, ol, oloc)
    _offer_base = st.session_state.get("_offer_log_baseline")
    _offer_logged = False
    if _offer_base is None:
        st.session_state["_offer_log_baseline"] = (_offer_sig_now, amt)
    elif tuple(_offer_base[0]) != _offer_sig_now:
        st.session_state["_offer_log_baseline"] = (_offer_sig_now, amt)
    elif _offer_base[1] != amt:
        _offer_logged = _log_session_check("offer", (of, ol, oloc, amt), _offer_row)
        st.session_state["_offer_log_baseline"] = (_offer_sig_now, amt)
    if _offer_logged:
        st.caption("This check has been noted in the working record on the Money View for Finance page.")
    with st.expander("The check reads — the offer check"):
        st.markdown(
         "The steps below are the method — what the check does for any company. The figures in them are the ones from this check.\n"
         "1. **Add up the whole package.** For each offer: base salary, plus the yearly bonus aim (% of base salary), plus one quarter of the 4-year stock award, plus the yearly value of benefits. That one total is what the two offers are compared on.\n"
         "2. **Spread the stock over 4 years.** Stock is earned a piece at a time (called vesting): 25% a year, with nothing in the first year (a 1-year cliff). The table then shows the award at half value, at the expected value, and at double, so a bad, middle, and good case can be seen side by side.\n"
         "3. **Look up the pay range.** For that kind of job, level, and location — built the same way as on the Jobs page — and say where the planned salary sits in it.\n"
         "4. **Compare with the people already here.** It works out what share of current staff in the same kind of job, at the same level, **in the same location** are paid less than the planned offer, so an offer near the very top stands out. If fewer than 5 people do that job at that level in that location, there are too few to compare fairly, so it says so and compares across all locations instead.\n"
         "5. **Flag it in plain words.** Inside the range, below it (a fairness and legal risk), or above it (needs a senior sign-off). Any offer outside the range needs a person's approval before it goes out — the system only flags it.\n"
        )
    st.write("Checks are recorded on the Money View for Finance page.")
    # The locations are NAMED with the cards, from the active dataset
    # (Dec 10 review): the built-in seven, or the locations in the
    # uploaded file. Known locations keep their usual order; any
    # others in a file follow in name order.
    _locs_in_data = [str(x) for x in df.location.dropna().unique()]
    _loc_names = [l for l in LOCATIONS if l in _locs_in_data] + \
        sorted(l for l in _locs_in_data if l not in LOCATIONS)
    with _hero_ph.container():
        hero("Check any offer against its pay range and the people already doing the job — before it goes out, not after.",
             [("Job families (kinds of job):", f"{len(FAMILIES)}"),
              ("Levels:", "1\u20138"),
              ("Locations:", f"{len(_loc_names)}")])
        if len(_loc_names) == 1:
            st.caption(f"The 1 location: {_loc_names[0]}.")
        elif _loc_names:
            st.caption(f"The {len(_loc_names)} locations: {', '.join(_loc_names)}.")
    nav_buttons("4. Check a Job Offer")

def page_compare():
    # No pricing story at the top of this page (twelfth review): the
    # pricing explanation and the model's accuracy figures live on
    # the Check a Job Offer page only. This page opens with what it
    # itself does, and the fall-behind figure sits in the market-rise
    # section below, where the rise is chosen.
    st.markdown('<div class="hero-strip">This page shows where everyone\'s pay sits against their pay range, how our pay compares with the market, and what happens to people\'s pay when market pay rises.</div>', unsafe_allow_html=True)
    st.markdown("#### Where people's pay sits")
    st.write("Where each person's pay sits compared with the middle of their pay range — called a **compa-ratio** (1.00 means exactly at the middle, 0.90 means 10% below the middle, 1.10 means 10% above it). The numbers along the bottom are those positions, written horizontally. Hover over a bar to see how many people sit there and what it means.")
    _compa_counts = df.compa_ratio.round(1).value_counts().sort_index()
    _compa_labels = [f"{v:.1f}" for v in _compa_counts.index]
    _compa_meanings = [("below the low end of their pay range — owed a raise to at least the low end" if v < 0.85 else
                        "inside their pay range" if v <= 1.15 else
                        "above the top end of their pay range") for v in _compa_counts.index]
    _compa_config = {
        "type": "bar",
        "data": {
            "labels": _compa_labels,
            "datasets": [{
                "label": "People",
                "data": [int(c) for c in _compa_counts.values],
                "meanings": _compa_meanings,
                "backgroundColor": ["#b1611a" if v < 0.85 else "#2563eb" if v <= 1.15 else "#6b95c3" for v in _compa_counts.index],
                "borderColor": "#33475e", "borderWidth": 0.5,
            }],
        },
        "options": {
            "onClick": "__COMPA_CLICK__",
            "plugins": {
                "legend": {"display": False},
                "tooltip": {"callbacks": {"label": "__COMPA_TOOLTIP__"}},
            },
            "scales": {
                "x": {"ticks": {"maxRotation": 0, "minRotation": 0, "autoSkip": False},
                      "title": {"display": True, "text": "Pay position (1.0 = exactly at the middle of the range)"}},
                "y": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6},
                      "title": {"display": True, "text": "People"}},
            },
        },
        "plugins": ["__PIN_PLUGIN__"],
    }
    click_line("Click on each bar to find the exact amount — it shows on the bar.")
    chartjs_chart("compaChart", _compa_config, height=260, js_replacements={
        "__COMPA_TOOLTIP__": """function(context) {
          var m = context.dataset.meanings[context.dataIndex];
          return Number(context.parsed.y).toLocaleString('en-US') + ' people are paid at about ' +
            context.label + ' times the middle of their pay range — ' + m + '.';
        }""",
        "__COMPA_CLICK__": """function(evt, elements, chart) {
          if (!elements || !elements.length) return;
          var el = elements[0];
          var m = chart.data.datasets[el.datasetIndex].meanings[el.index];
          chart.$pinText = Number(chart.data.datasets[el.datasetIndex].data[el.index]).toLocaleString('en-US') +
            ' people are paid at about ' + chart.data.labels[el.index] +
            ' times the middle of their pay range — ' + m + '.';
          chart.update();
        }""",
        "__PIN_PLUGIN__": PIN_PLUGIN_JS,
    }, aria_label="Bar chart of where people's pay sits against the middle of their pay range. Hovering or clicking a bar says how many people sit there and what that position means; the words on this page carry the same figures.")
    st.caption("Market drift means how fast pay in the outside job market is rising — if it rises and our pay does not, our pay falls behind.")
    drift=st.select_slider("How much outside market pay rises (market drift)", ["+3%","+5%","+8%"])
    dmult=float(drift.strip("+%"))/100
    fall=int(((df.band_min*(1+dmult))>df.base_salary).sum())
    st.write(f"If pay ranges rise by **{drift}** to keep up with the market and people's pay does not move, **{fall} employees** would drop below the low end of their new range. At risk of being caught up by new hires today: **{M['compression_risk_n']}** long-serving employees are paid below the middle pay position of new starters in the same kind of job at the same level (called pay compression — it is unfair and it pushes good people to leave). How the system worked this out: it moved every pay range up by the market rise, then checked every single employee again — everyone counted, not a sample.")
    st.markdown("#### How our pay compares with the market")
    st.caption("The system lines our middle up against the market middle for any job in seconds — with real survey data loaded, this is the check that used to take a pay team days of spreadsheet work.")
    mf=st.selectbox("Kind of job to compare with the market", list(FAMILIES), key="mf")
    ml=st.slider("Level to compare",1,8,4,key="ml"); mloc=st.selectbox("Location for the comparison", list(LOCATIONS), key="mloc")
    _our_mid = band_for(mf, ml, mloc)[1]; _mkt_mid = market_mid(mf, ml, mloc)
    _diff = (_our_mid-_mkt_mid)/_mkt_mid*100
    _mc=st.columns(2)
    stat_card(_mc[0], "Our middle pay for this job:", fmt(_our_mid))
    stat_card(_mc[1], "Market middle pay for this job:", fmt(_mkt_mid))
    if abs(_diff) < 1:
        st.write(f"**How this check reads: we pay about the same as the market for this job** — our middle is within 1% of the market middle.")
    elif _diff < 0:
        st.write(f"**How this check reads: we pay about {abs(_diff):.1f}% below the market for this job** — our middle of {fmt(_our_mid)} sits under the market middle of {fmt(_mkt_mid)}. Pay below the market is where good people start looking elsewhere.")
    else:
        st.write(f"**How this check reads: we pay about {_diff:.1f}% above the market for this job** — our middle of {fmt(_our_mid)} sits over the market middle of {fmt(_mkt_mid)}.")
    st.write("If a job shows below the market here, the Leader What-If Planner page shows what keeping up would cost — the two pages use the same market-rise idea.")
    with st.expander("The check reads — how we got here in the pay comparison"):
        st.markdown(
         "The steps below are the method — what the check does for any company. The figures in them are the ones from this check.\n"
         "1. **Teach the pay-guessing tool on most of the company's staff.** The tool (a Ridge model — a simple, steady pattern-finder) learns from 80 out of every 100 employees, then is tested on the 20 it has never seen, so the score is honest.\n"
         "2. **Only fair facts are used.** It may use the kind of job, the level, the location, time in the job, and work performance. It is never given sex, race, or age — those are used only to check outcomes for fairness.\n"
         "3. **Score the guesses.** We measure how far off the test guesses were, and compare that with the usual rough guess: the middle pay of people in the same kind of job at the same level. The figures themselves sit on the Check a Job Offer page, with the pricing tool.\n"
         "4. **Give a range, not one exact number.** The range around a guess is set from how far off the tool's past guesses were, wide enough that about 80 out of 100 people in jobs like this fall inside it.\n"
         "5. **Look ahead (called market drift).** To look ahead, every pay range is raised by the chosen market rise (+3%, +5%, or +8%) and every employee is checked again — the count shown is everyone who would then fall below the low end of their new range.\n"
         "6. **Compare with the market.** The market comparison on this page uses set market figures: the company's own range middle for the job, moved by a set percentage for that kind of job. Real market figures come from paid salary surveys, which this app does not have — so the market numbers here show how the comparison works, not what the real market pays.\n"
        )
    nav_buttons("5. Compare Pay & Look Ahead")

def page_merit():
    _pct_now = _current_merit_pct()
    _pic = _merit_picture(_pct_now)
    if _pic["fix_funded"] >= M["cost_to_fix"]:
        _budget_sentence = (f"At the budget you've set ({_pct_now:g}%), the pot is {fmt(_pic['pool'])}: "
                            f"the whole {fmt(M['cost_to_fix'])} fix funded first, {fmt(_pic['left'])} left for raises for strong work, "
                            f"and the leftover gap falling to about {_pic['gap_after']:.1f}%.")
    else:
        _budget_sentence = (f"At the budget you've set ({_pct_now:g}%), the pot is {fmt(_pic['pool'])}: "
                            f"it does not cover the whole {fmt(M['cost_to_fix'])} fix \u2014 {fmt(_pic['fix_funded'])} goes to the fix and "
                            f"{fmt(M['cost_to_fix'] - _pic['fix_funded'])} of it is still missing, {fmt(_pic['left'])} is left for raises for strong work, "
                            f"and the leftover gap falls to about {_pic['gap_after']:.1f}%.")
    hero(f"This page shows how one raise budget gets shared out in a written-down order \u2014 people below their range first, then the groups labeled 'Fix the pay', then raises for strong work \u2014 and how the fairness check is run again on the planned pay. {_budget_sentence}",
         [("Raise pot at the budget you've set:", fmt(_pic["pool"])),
          ("Fix funded first:", fmt(_pic["fix_funded"])),
          ("Left for raises for strong work:", fmt(_pic["left"])),
          ("Leftover gap after this budget:", f"about {_pic['gap_after']:.1f}%")])
    st.info(f"**The budget on this page:** the yearly raise pot — {_pct_now:g}% of pay = {fmt(_pic['pool'])}. This is the budget figure a leader approves.")
    st.caption("The yearly round of pay raises is called the merit cycle ('merit' means raises linked to how well someone works). The order the money is spent in is written down and approved by a person: 1) people paid below the low end of their range, 2) the 'Fix the pay' fairness groups, 3) raises for strong work, with whatever is left.")
    st.write("Move the slider and every figure on this page updates.")
    pct=st.slider("Raise budget (% of all base pay)",0.0,6.0,3.0,0.25, key="merit_pct")
    # Mirror the slider's value into a PLAIN session key the moment
    # it is set. The slider's own widget state is dropped once this
    # page is left, so anything reading the pot from another page —
    # the chat's person-raise answer, the Export raise list — fell
    # back to the 3% default and disagreed with this page. The plain
    # key survives, and _current_merit_pct reads it first.
    st.session_state["merit_pct_live"] = float(pct)
    if st.session_state.get("perf_edits_basis") is not None and \
            st.session_state.get("perf_edits_basis") != float(pct):
        # The slider moved: percentages re-base by rating at the new
        # pot, so hand-changed percentages are cleared.
        st.session_state.pop("perf_pct_edits", None)
        st.session_state.pop("perf_edits_basis", None)
    st.caption("The scale runs from 0% to 6%.")
    need1=M["cost_below_min"]; need2=M["cost_adjust_groups"]
    pool, used1, used2, left = raise_split(pct)
    # Raises in one look (item 19): the whole page in five lines,
    # every figure from the shared merit helper, following the slider.
    _pic_now = _merit_picture(pct)
    _b_s, _a_s = fix_components(df, M)
    _sc1 = (used1 / need1) if need1 else 0.0
    _sc2 = (used2 / need2) if need2 else 0.0
    _planned_now = (_b_s.reindex(df.employee_id).fillna(0).values * _sc1
                    + _a_s.reindex(df.employee_id).fillna(0).values * _sc2)
    _perf_now = _performance_assignment(pct)
    _perf_d_now = (_perf_now.dollars.reindex(df.employee_id).fillna(0).values
                   if len(_perf_now) else np.zeros(len(df)))
    _n_raises = int(((_planned_now + _perf_d_now) > 0).sum())
    _fam_now = pd.DataFrame({"family": df.family.values, "amt": _planned_now})
    _fam_now = _fam_now[_fam_now.amt > 0].groupby("family").amt.sum()
    st.markdown("#### Raises in one look")
    _summary_lines = [
        f"**The pot: {fmt(pool)}** \u2014 {pct:g}% of all base pay (the merit budget: all the raise money for the year).",
        f"**{_n_raises:,} people get a raise** from this pot.",
        f"**Where the pot goes:** {fmt(used1)} to below-range top-ups, {fmt(used2)} to fair-pay fixes, and {fmt(left)} for performance raises, shared out by rating person by person.",
        f"**The leftover gap after this pot:** from {M['adjusted_gap_pct']:.1f}% to about {_pic_now['gap_after']:.1f}%.",
    ]
    if len(_fam_now):
        _summary_lines.append(f"**Biggest share by kind of job:** {_fam_now.idxmax()}, with {fmt(float(_fam_now.max()))} of the fix money.")
    _summary_lines.append(
        f"The pot is shared out in the order above: below-range top-ups first (the full need is {fmt(need1)}), "
        f"then the 'Fix the pay' groups (the full need is {fmt(need2)}), then performance raises by rating. "
        f"Fix-it money still missing after this pot: {fmt(max(need1-used1,0)+max(need2-used2,0))}.")
    st.markdown('<div class="tight-block">' + "".join(f"<p>{_html_bold(_l)}</p>" for _l in _summary_lines) + "</div>",
                unsafe_allow_html=True)
    _split_config = {
        "type": "bar",
        "data": {
            "labels": [["People below the low end", "of their range"], "Fair-pay fixes", "Raises for strong work"],
            "datasets": [{
                "label": "Money spent",
                "data": [float(used1), float(used2), float(left)],
                "backgroundColor": ["#14497e", "#b1611a", "#2563eb"],
                "borderColor": "#33475e", "borderWidth": 0.5,
            }],
        },
        "options": {
            "indexAxis": "y",
            "onClick": "__PIN_CLICK__",
            "plugins": {
                "legend": {"display": False},
                "tooltip": {"callbacks": {"label": "__SPLIT_TOOLTIP__"}},
            },
            "scales": {
                "x": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6, "callback": "__MONEY_TICK__"}},
                "y": {"ticks": {"maxTicksLimit": 3}},
            },
        },
        "plugins": ["__PIN_PLUGIN__"],
    }
    click_line("Click on each bar to find the exact amount — it shows on the bar.")
    chartjs_chart("meritSplitChart", _split_config, height=210, js_replacements={
        "__SPLIT_TOOLTIP__": "function(context) { var l = context.label; if (Array.isArray(l)) l = l.join(' '); return l + ' get $' + Math.round(Number(context.parsed.x)).toLocaleString('en-US') + ' from this budget.'; }",
        "__MONEY_TICK__": "function(value) { return '$' + Math.round(Number(value)).toLocaleString('en-US'); }",
        "__PIN_CLICK__": PIN_CLICK_MONEY_JS,
        "__PIN_PLUGIN__": PIN_PLUGIN_JS,
    }, aria_label="Bar chart of how the raise budget is split three ways: people below the low end of their range, fair-pay fixes, and raises for strong work. The words above the chart carry the same figures.")
    _months = ["January","February","March","April","May","June","July","August","September","October","November","December"]
    start_month = st.selectbox("Month the raises start", _months, index=0, key="merit_start_month")
    _months_paid = 12 - _months.index(start_month)
    st.write(f"**Year-1 cost vs full-year cost:** raises starting in {start_month} are paid for {_months_paid} of the 12 months in the first year, so this pot costs **{fmt(pool*_months_paid/12)} in year 1** and **{fmt(pool)} in a full year**. The split above is the full-year picture.")
    st.caption("The system re-prices the whole pot for the start month in seconds — by hand, every line of the budget would have to be reworked.")
    # Person-by-person planned raises, in the same order the pot is spent:
    # below-range fixes scaled by the share of that need the pot covers, then
    # 'Fix the pay' group raises scaled the same way. The leftover for strong
    # work is not assigned to named people here — that is a person's choice.
    _below_s, _adjust_s = fix_components(df, M)
    _scale1 = (used1/need1) if need1 else 0.0
    _scale2 = (used2/need2) if need2 else 0.0
    _planned_fix = (_below_s.reindex(df.employee_id).fillna(0).values*_scale1
                    + _adjust_s.reindex(df.employee_id).fillna(0).values*_scale2)
    _planned = _planned_fix + _perf_d_now
    _df_after = df.assign(base_salary=df.base_salary.values + _planned)
    _gap_after = gap_summary(_df_after)["adjusted_gap_pct"]
    st.markdown("#### The 'after' picture — what this budget does to the pay gap")
    if len(_perf_now):
        st.write(f"If this budget is approved and the raises above are paid, the fairness check run again on the new pay gives: **the leftover pay gap moves from {M['adjusted_gap_pct']:.1f}% to about {_gap_after:.1f}%**. (The performance money is shared out by rating, person by person, in this picture — how it could be shared; a person approves every raise before it is final.)")
    else:
        st.write(f"If this budget is approved and the raises above are paid, the fairness check run again on the new pay gives: **the leftover pay gap moves from {M['adjusted_gap_pct']:.1f}% to about {_gap_after:.1f}%**. (This file carries no performance ratings, so the {fmt(left)} performance share is not assigned here; the real after-picture also depends on who gets those raises.)")
    st.caption("The system re-runs the full fairness check on the planned pay in seconds — the 'after' picture used to wait until the next cycle's check, months later.")
    _alloc = pd.DataFrame({"name":df.name.values, "employee_id":df.employee_id.values, "family":df.family.values,
                           "level":df.level.values, "current_pay":df.base_salary.values, "planned_raise":np.round(_planned_fix,2)})
    _alloc = _alloc[_alloc.planned_raise>0].sort_values("planned_raise", ascending=False)
    _fam_alloc = _alloc.groupby("family").planned_raise.sum().reset_index()
    _fam_alloc = _fam_alloc[_fam_alloc.planned_raise>0].sort_values("planned_raise", ascending=False)
    st.markdown("#### The fix money by kind of job")
    st.write("The fix money is the dollars: the raises that bring people below their range up to the low end and close the gaps in the 'Fix the pay' groups. Closing the gap is what spending it does — the leftover gap (still there after fair reasons) is the number that moves, as the 'after' picture above shows.")
    if len(_fam_alloc):
        _family_palette = ["#14497e", "#2563eb", "#3f83c8", "#11a393", "#6b95c3", "#6f96b9",
                           "#5b7ea6", "#2f6f9f", "#6397c6", "#7d93a8"]
        _family_money = [round(float(x), 2) for x in _fam_alloc.planned_raise]
        _family_config = {
            "type": "bar",
            "data": {
                "labels": list(_fam_alloc.family),
                "datasets": [{
                    "label": "Fix money",
                    "data": _family_money,
                    "backgroundColor": [_family_palette[i % len(_family_palette)] for i in range(len(_family_money))],
                    "borderColor": "#14497e", "borderWidth": 0.5,
                }],
            },
            "options": {
                "plugins": {
                    "legend": {"display": False},
                    "tooltip": {"callbacks": {"label": "__FAMILY_TOOLTIP__"}},
                },
                "indexAxis": "y",
                "scales": {
                    "x": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6, "callback": "__MONEY_TICK__"}},
                    "y": {"ticks": {"maxTicksLimit": 10}},
                },
            },
        }
        # ONE presentation at a time (Dec 10 review): the clickable
        # bars by default, the table one click away — same figures
        # either way, from the same _fam_alloc.
        _fam_view = st.session_state.get("fam_alloc_view", "chart")
        if _fam_view == "table":
            if st.button("If you want to see the chart, click here", key="fam_alloc_toggle"):
                st.session_state["fam_alloc_view"] = "chart"
                st.rerun()
            st.dataframe(pd.DataFrame({"Kind of job":_fam_alloc.family, "Fix money":_fam_alloc.planned_raise.map(fmt)}),
                         use_container_width=True, hide_index=True)
            st.write("Who gets what is worked out person by person in the fix list \u2014 this table adds those raises up by kind of job.")
        else:
            if st.button("If you want to see it as a table, click here", key="fam_alloc_toggle"):
                st.session_state["fam_alloc_view"] = "table"
                st.rerun()
            click_line("Click on each bar to find the exact amount — it shows on the bar.")
            chartjs_chart("familyMoneyChart", _family_config, height=330, js_replacements={
                "__FAMILY_TOOLTIP__": """function(context) {
              return context.label + ' gets $' + Math.round(Number(context.parsed.x)).toLocaleString('en-US') +
                ' of planned fix money from this budget.';
            }""",
                "__MONEY_TICK__": "function(value) { return '$' + Math.round(Number(value)).toLocaleString('en-US'); }",
            }, aria_label="Bar chart of the fix money by kind of job. The same figures are in the table view, one click above the chart.")
    else:
        # Nobody is owed a fix raise at this budget — a plain line,
        # never a bare empty table.
        st.write("No fix money is assigned at this budget — nobody in this file is owed a fix raise, so there is nothing to split by kind of job.")
    st.write("The raise list from this budget — a file your payroll system can read — is on the Export page.")
    st.markdown("#### Performance raises by team")
    if not len(_perf_now):
        st.write("This file carries no performance ratings, so the performance money stays unassigned — there is nothing to base it on, and a person decides who gets it in their own merit cycle.")
    else:
        st.write("How the performance share of the pot could be shared out: by rating, person by person — a stronger rating, a bigger percentage. Pick a team to see its people side by side, and change any percentage to play with the figures: that person's dollars, the team total, and the company line below update at once. A person still approves every raise before it is final.")
        st.caption("Moving the raise-budget slider re-bases the percentages by rating — any percentages changed by hand go back to the rating-based ones at the new pot.")
        _teams = sorted(df.department.dropna().unique())
        _team = st.selectbox("Team (department)", _teams, key="perf_team")
        _assigned = float(_perf_now.dollars.sum())
        _diff = left - _assigned
        if abs(_diff) < 1:
            _run_words = f"the whole performance share is assigned, nothing left over"
        elif _diff > 0:
            _run_words = f"{fmt(_diff)} of the performance share is still left to assign"
        else:
            _run_words = f"that is {fmt(-_diff)} over the performance share"
        st.write(f"**Performance money across the company: {fmt(_assigned)} assigned** of the {fmt(left)} performance share — {_run_words}.")
        _tdf = df[df.department == _team].copy()
        _tdf["rating"] = _perf_now.rating.reindex(_tdf.employee_id).values
        _tdf["perf_pct"] = _perf_now.pct.reindex(_tdf.employee_id).values
        _tdf["perf_d"] = _perf_now.dollars.reindex(_tdf.employee_id).values
        _tdf = _tdf.sort_values(["rating", "perf_pct", "name"], ascending=[False, False, True]).reset_index(drop=True)
        _editor_rows = pd.DataFrame({
            "Name": _tdf.name, "Level": _tdf.level, "Rating (1–5)": _tdf.rating.astype(int),
            "Current pay": _tdf.base_salary.map(fmt),
            "Performance raise (%)": _tdf.perf_pct.round(2),
            "Performance raise": _tdf.perf_d.map(fmt)})
        _editor_key = f"perf_editor_{_team}_{pct:g}_{st.session_state.get('perf_editor_version', 0)}"
        st.session_state["_perf_editor_rows"] = list(_tdf.employee_id)
        def _perf_edited(_key=_editor_key, _basis=float(pct)):
            _state = st.session_state.get(_key) or {}
            _rows = st.session_state.get("_perf_editor_rows") or []
            _edits = dict(st.session_state.get("perf_pct_edits") or {})
            for _idx, _chg in (_state.get("edited_rows") or {}).items():
                if "Performance raise (%)" in _chg and int(_idx) < len(_rows):
                    _edits[_rows[int(_idx)]] = min(15.0, max(0.0, float(_chg["Performance raise (%)"])))
            st.session_state["perf_pct_edits"] = _edits
            st.session_state["perf_edits_basis"] = _basis
        st.data_editor(_editor_rows, key=_editor_key, hide_index=True,
                       use_container_width=True, on_change=_perf_edited,
                       disabled=["Name", "Level", "Rating (1–5)", "Current pay", "Performance raise"],
                       column_config={"Performance raise (%)": st.column_config.NumberColumn(
                           "Performance raise (%)", min_value=0.0, max_value=15.0,
                           step=0.01, format="%.2f%%")})
        st.write(f"**{_team} total performance raises: {fmt(float(_tdf.perf_d.sum()))}** across {len(_tdf)} people.")
        def _perf_reset():
            st.session_state.pop("perf_pct_edits", None)
            st.session_state.pop("perf_edits_basis", None)
            st.session_state["perf_editor_version"] = st.session_state.get("perf_editor_version", 0) + 1
        st.button("Back to the rating-based percentages", key="perf_reset_btn", on_click=_perf_reset)
    st.markdown("#### How one person's raise is built — pick an employee")
    # The breakdown reads the pot back from session state (the value
    # the slider just set there), not from a figure captured earlier
    # in the run — so its words and figures always follow the slider,
    # and the shared helper behind it keeps this page and the chat's
    # person-raise answer in agreement.
    pct = _current_merit_pct()
    _raise_frame = _raise_list_frame(pct)
    _raise_ids = list(_raise_frame["Employee ID"])
    _ordered_ids = _raise_ids + [e for e in df.employee_id if e not in set(_raise_ids)]
    def _raise_label(eid):
        r = df[df.employee_id == eid].iloc[0]
        _core = arch[(arch.family == r.family) & (arch.level == int(r.level))].iloc[0].title_example.split(" — ")[0]
        return f"{r['name']} — {_core}, {r.family}, Level {int(r.level)} ({r.employee_id})"
    _picked = st.selectbox("Pick an employee", _ordered_ids, format_func=_raise_label, key="raise_example_person")
    _prow = df[df.employee_id == _picked].iloc[0]
    _T = _person_raise_texts(_prow, pct)
    _P = _T["parts"]
    st.write(f"**{_prow['name']}** — {_prow.family}, Level {int(_prow.level)}, {_prow.location}. {_T['position']}")
    st.write(f"At this page's {pct:g}% raise budget, their raise is built like this:")
    st.write(f"- Below-the-low-end {_T['top']}.")
    st.write(f"- {_T['fix'].replace('fair-pay fix', 'Fair-pay fix', 1)}.")
    st.write(f"- {_T['perf']}")
    st.write(f"- {_T['total']} Pay before: **{fmt(_P['pay'])}** — pay after: **{fmt(_P['pay'] + _P['total'])}**.")
    st.markdown("#### Compare two raise budgets")
    st.write("Set two raise budgets side by side. Each one is shared out in the same written-down order as the budget above \u2014 the fix funded first, then raises for strong work \u2014 so the two can be compared fairly.")
    _cmp_a, _cmp_b = st.columns(2)
    _ba = _cmp_a.number_input("Budget A (% of all base pay)", min_value=0.0, max_value=10.0, value=3.0, step=0.25, key="money_budget_a")
    _bb = _cmp_b.number_input("Budget B (% of all base pay)", min_value=0.0, max_value=10.0, value=5.0, step=0.25, key="money_budget_b")
    _pic_a = _merit_picture(float(_ba)); _pic_b = _merit_picture(float(_bb))
    _cmp_config = {
        "type": "bar",
        "data": {"labels": ["Money in the pot", "Fix funded", "Left for raises for strong work"],
                 "datasets": [
                     {"label": f"Budget A ({_ba:g}%)", "data": [float(_pic_a["pool"]), float(_pic_a["fix_funded"]), float(_pic_a["left"])],
                      "backgroundColor": "#14497e", "borderColor": "#33475e", "borderWidth": 0.5},
                     {"label": f"Budget B ({_bb:g}%)", "data": [float(_pic_b["pool"]), float(_pic_b["fix_funded"]), float(_pic_b["left"])],
                      "backgroundColor": "#6b95c3", "borderColor": "#33475e", "borderWidth": 0.5}]},
        "options": {"plugins": {"tooltip": {"callbacks": {"label": "__CMP_TOOLTIP__"}}},
                    "scales": {"y": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6, "callback": "__MONEY_TICK__"}}}},
    }
    click_line("Click on each bar to find the exact amount — it shows on the bar.")
    chartjs_chart("budgetCompareChart", _cmp_config, height=300, js_replacements={
        "__CMP_TOOLTIP__": "function(context) { return context.dataset.label + ': $' + Number(context.parsed.y).toLocaleString('en-US'); }",
        "__MONEY_TICK__": "function(value) { return '$' + Math.round(Number(value)).toLocaleString('en-US'); }",
    }, aria_label="Grouped bar chart comparing two raise budgets: money in the pot, fix funded, and left for raises for strong work, for each budget. The words under the chart carry the same figures.")
    st.write(f"**Budget A ({_ba:g}%):** pot {fmt(_pic_a['pool'])}, fix funded {fmt(_pic_a['fix_funded'])}, left for raises {fmt(_pic_a['left'])} \u2014 the leftover gap after this budget is about {_pic_a['gap_after']:.1f}%. **Budget B ({_bb:g}%):** pot {fmt(_pic_b['pool'])}, fix funded {fmt(_pic_b['fix_funded'])}, left for raises {fmt(_pic_b['left'])} \u2014 the leftover gap after this budget is about {_pic_b['gap_after']:.1f}%.")
    st.markdown("#### Check a promotion before it's final")
    st.write("The same check, run before a promotion is confirmed: pick the person, and the check looks at the pay proposed for the new level against that level's range and the people already at that level — and notes it in the working record on the Money View for Finance page, with its label.")
    def _promo_label(eid):
        r = df[df.employee_id == eid].iloc[0]
        _core = arch[(arch.family == r.family) & (arch.level == int(r.level))].iloc[0].title_example.split(" \u2014 ")[0]
        return f"{r['name']} \u2014 {_core}, {r.family}, Level {int(r.level)} ({r.employee_id})"
    _promo_emp = st.selectbox("Pick a person to promote", df.employee_id.head(50), format_func=_promo_label, key="promo_person")
    _pr = df[df.employee_id == _promo_emp].iloc[0]
    _to_level = min(int(_pr.level) + 1, 8)
    _pmn, _pmid, _pmx = band_for(_pr.family, _to_level, _pr.location)
    st.write(f"**{_pr['name']}** \u2014 {_pr.family} Level {int(_pr.level)} in {_pr.location}, paid {fmt(_pr.base_salary)} today. The promotion checked: **Level {_to_level}**, whose pay range in {_pr.location} is {fmt(_pmn)}\u2013{fmt(_pmx)}.")
    _promo_pay = st.number_input("Proposed pay at the new level", value=int(_pmid), step=1000, key=f"promo_pay_{_promo_emp}")
    _ppeers = df[(df.family == _pr.family) & (df.level == _to_level) & (df.location == _pr.location)]
    _pplace = f"in {_pr.location}"
    if len(_ppeers) < 5:
        _ppeers = df[(df.family == _pr.family) & (df.level == _to_level)]
        _pplace = "across all locations (too few people at that level in this location to compare)"
    _ppct = float((_ppeers.base_salary < _promo_pay).mean() * 100) if len(_ppeers) else 0
    _ppos = (_promo_pay - _pmn) / (_pmx - _pmn) if _pmx > _pmn else 0
    if not (_pmn <= _promo_pay <= _pmx):
        _plabel = "Do not offer as it stands"
    elif _ppct > 75 or _ppos >= 0.75:
        _plabel = "Offer with care \u2014 a person must approve this and write down why"
    else:
        _plabel = "Safe to offer"
    _flag_note = ""
    _cell = df[(df.family == _pr.family) & (df.level == _to_level)]
    _f_pay = _cell[_cell.gender == "Female"].base_salary.tolist()
    _m_pay = _cell[_cell.gender == "Male"].base_salary.tolist()
    if _f_pay and _m_pay:
        _gap_now = (1 - float(np.median(_f_pay)) / float(np.median(_m_pay))) * 100
        (_f_pay if _pr.gender == "Female" else _m_pay).append(float(_promo_pay))
        _gap_after = (1 - float(np.median(_f_pay)) / float(np.median(_m_pay))) * 100
        if _gap_after >= 5 and _gap_now < 5:
            _flag_note = f" It would also push the {_pr.family} Level {_to_level} group's pay gap over the 5% flag line (from {_gap_now:.1f}% to {_gap_after:.1f}%) \u2014 a new group for the flagged list."
    _plabel_color = {"Safe to offer": "#1d7a3a",
                     "Do not offer as it stands": "#b3261e"}.get(_plabel, "#b1611a")
    st.markdown(
        f'<div style="border:3px solid {_plabel_color}; border-radius:10px; '
        f'background:#eef4fb; padding:14px 18px; font-size:24px; font-weight:700; '
        f'color:#1f2a37; margin:10px 0;">Label for this promotion: {_plabel}</div>',
        unsafe_allow_html=True)
    _plines = [f"The proposed pay is higher than {_ppct:.0f}% of the people already at Level {_to_level} in this kind of job {_pplace}.{_flag_note}"]
    if _plabel != "Safe to offer":
        _plines.append("**Next step:** Finance, Human Resources, and the Department Head approve it in writing before the promotion is final, with the reason saved to the working record on the Money View for Finance page.")
    if _plabel == "Safe to offer":
        st.success("\n\n".join(_plines))
    elif _plabel == "Do not offer as it stands":
        st.error("\n\n".join(_plines))
    else:
        st.warning("\n\n".join(_plines))
    _log_session_check("promotion", (_promo_emp, _pr.family, _to_level, _pr.location, int(_promo_pay)), {
        "When": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Kind of job": f"{_pr.family} \u2014 promotion", "Level": _to_level, "Location": _pr.location,
        "Planned offer": fmt(_promo_pay), "Pay range": f"{fmt(_pmn)}\u2013{fmt(_pmx)}",
        "Label": _plabel, "Safer offer": (fmt(_pmid) if _plabel != "Safe to offer" else "\u2014")})
    st.caption("This promotion check has been noted in the working record on the Money View for Finance page.")
    with st.expander("The check reads — how we got here in the raise budget"):
        st.markdown(
         "The steps below are the method — what the check does for any company. The figures in them are the ones from this check.\n"
         "1. **Work out the size of the pot.** The budget % you choose is multiplied by all base pay added together — that is the total money available for this year's raises and fixes.\n"
         "2. **Price the must-fix problems first.** Bringing everyone up to the low end of their range is priced person by person, then the 'Fix the pay' fairness groups are priced the same way (both from the Fair Pay page).\n"
         "3. **Share the money out in a set order.** First: people below the low end of their range. Second: the 'Fix the pay' groups. Third: whatever is left goes to raises for strong work. The order is written down and approved by a person — the system does not choose it.\n"
         "4. **Show what is still missing.** If the pot runs out, the page shows exactly how much of the fix is left unfunded, so leaders can see the choice they are making.\n"
         "5. **Cost the first year honestly.** Raises only cost money from the month they start. If raises start in April, the first year pays 9 of the 12 months, so the year-1 cost is 9/12 of the full-year cost. Both figures are shown.\n"
         "6. **Show the 'after' picture.** The planned raises are added to everyone's pay on paper and the whole fairness check is run again, so the page can say what the leftover pay gap becomes if this budget is approved.\n"
        )
    nav_buttons("6. Yearly Pay Raises & the Budget")

def page_leader():
    # The page opens by saying what it is (Dec 10 review): the blue
    # banner first, then the revenue figure it asks for. Revenue is
    # settable before any scenario: every scenario on this page
    # measures people cost against it. The banner's closing share
    # sentence follows the revenue setting; there is no tied line
    # under the input any more — the banner and cards show it.
    st.session_state.setdefault("leader_revenue", 450_000_000)
    rev = int(st.session_state.get("leader_revenue") or 450_000_000)
    hero(f"This page shows how a what-if gets costed: move the sliders and the whole company is re-costed from its staff list, piece by piece, so the move from today's cost to the new cost can be followed dollar by dollar. People cost {fmt(M['total_labor_cost'])} today \u2014 {M['total_labor_cost'] / rev * 100:.1f}% of the money taken in (revenue).",
         [("Total people cost today:", fmt(M["total_labor_cost"])),
          ("Share of money taken in:", f"{M['total_labor_cost'] / rev * 100:.1f}%"),
          ("Average cost per person:", fmt(M["total_labor_cost"] / M["headcount"])),
          ("Cost of fixing the pay problems:", fmt(M["cost_to_fix"]))])
    st.number_input("Money the company takes in (revenue) \u2014 set it to your company's figure; every scenario measures people cost against it.",
                    min_value=0, step=10_000_000, key="leader_revenue")
    rev = int(st.session_state.get("leader_revenue") or 450_000_000)
    st.caption("Profit here is shown through one simple measure: people costs as a share of the money the company takes in (revenue). If that share rises, less is left over.")
    _presets = {
        "Do nothing at all": dict(merit_=0.0, hires_=0, freeze_=False, drift_=0.0, fixnow_=False),
        "3% raise for everyone, no new people": dict(merit_=3.0, hires_=0, freeze_=False, drift_=0.0, fixnow_=False),
        "Freeze at Level 6 and above, 3% raise below it": dict(merit_=3.0, hires_=0, freeze_=True, drift_=0.0, fixnow_=False),
        "Fix the fair-pay problems only": dict(merit_=0.0, hires_=0, freeze_=False, drift_=0.0, fixnow_=True),
        "Grow: 4% raise and 150 net new people": dict(merit_=4.0, hires_=150, freeze_=False, drift_=0.0, fixnow_=False)}
    def _apply_scenario():
        _choice = st.session_state.get("leader_scenario")
        if _choice in _presets:
            _p = _presets[_choice]
            st.session_state["sm"] = _p["merit_"]; st.session_state["shires"] = _p["hires_"]
            st.session_state["sfreeze"] = _p["freeze_"]; st.session_state["sd"] = _p["drift_"]
            st.session_state["sfix"] = _p["fixnow_"]
    st.write("A scenario is a ready-made set of choices \u2014 raises, new people, market rises. Picking one sets the sliders below, and the whole page is re-costed against the money taken in:")
    st.write("- **Your own numbers** \u2014 set the sliders yourself.\n"
             "- **Do nothing at all** \u2014 no raises, no new people; costs stay where they are and the pay gaps stay too.\n"
             "- **3% raise for everyone, no new people** \u2014 a 3% raise across the company, headcount unchanged.\n"
             "- **Freeze at Level 6 and above, 3% raise below it** \u2014 senior pay and hiring frozen; everyone below Level 6 gets 3%.\n"
             "- **Fix the fair-pay problems only** \u2014 the cost of fixing the flagged groups is added; nothing else changes.\n"
             "- **Grow: 4% raise and 150 net new people** \u2014 a 4% raise and 150 more people than today.")
    st.radio("Scenario", ["Your own numbers"] + list(_presets), key="leader_scenario", on_change=_apply_scenario)
    merit=st.slider("Average pay raise %",0.0,8.0,3.0,0.5,key="sm"); hires=st.slider("Net new people (hires minus leavers)",-100,300,50,10,key="shires"); freeze=st.checkbox("Freeze pay and hiring at level 6 and above",key="sfreeze"); drift2=st.slider("How much outside market pay rises %",0.0,8.0,3.0,0.5,key="sd")
    fixnow=st.checkbox("Fix the fair-pay problems now", value=True, key="sfix")
    st.write("The scales run from 0% to 8% for raises and market rises; the people scale runs from \u2212100 to +300.")
    avg_loaded=M["total_labor_cost"]/M["headcount"]
    def scenario(merit_, hires_, freeze_, drift_, fixnow_):
        """One scenario, costed piece by piece from the real staff list.
        The freeze does exactly what its label says: the raise is skipped
        only on the Level 6+ share of people costs, and new people are
        costed at the below-Level-6 average, because hiring above Level 5
        is frozen too. The market rise adds the person-by-person cost of
        keeping up — bringing everyone back to the low end of ranges that
        have moved up."""
        raises = M["total_labor_cost"]*(merit_/100)*(1-M["l6plus_cost_share"]) if freeze_ else M["total_labor_cost"]*(merit_/100)
        hire_cost = hires_*(M["avg_loaded_below6"] if freeze_ else avg_loaded)
        drift_cost = keep_up_cost(df, drift_)
        fix_cost = M["cost_to_fix"] if fixnow_ else 0.0
        total = M["total_labor_cost"] + raises + hire_cost + drift_cost + fix_cost
        return {"raises":raises, "hires":hire_cost, "drift":drift_cost, "fix":fix_cost, "total":total}
    sc = scenario(merit, hires, freeze, drift2, fixnow)
    new_cost = sc["total"]
    _fall = int(((df.band_min*(1+drift2/100))>df.base_salary).sum()) if drift2>0 else 0
    st.write(f"New number of people: **{M['headcount']+hires:,}**. New total people cost (pay plus benefits plus employer taxes): **{fmt(new_cost)}** = **{new_cost/rev*100:.1f}% of the money taken in**. Change from today: **{fmt(new_cost-M['total_labor_cost'])}**.")
    if freeze:
        st.write(f"**The freeze, exactly as labeled:** raises are skipped on the Level 6 and above share of people costs — {M['l6plus_cost_share']*100:.1f}% of the total, worked out from the staff list — and the {hires} net new people are costed at the below-Level-6 average cost per person ({fmt(M['avg_loaded_below6'])}), because hiring at Level 6 and above is frozen.")
    if drift2>0:
        st.write(f"**Keeping up with the market:** if outside market pay rises by {drift2}% and our ranges move up with it, bringing everyone back to at least the low end of their new range costs **{fmt(sc['drift'])}** — that money is in the total above. Without it, **{_fall} people** would fall below the low end of their range (see the Compare Pay page).")
    recost_line()
    st.markdown("#### How the cost moves — today's cost to this scenario, piece by piece")
    _bridge_labels = ["Today's total people cost","Pay raises","Net new people","Keeping up with market pay rises","Fixing the fair-pay problems","New total people cost"]
    # The chart's own labels are SHORT by construction — every line
    # at most 13 characters — because the two-line versions still
    # ran into each other live ("Keeping up with / market pay rises"
    # collided with "Fixing the / fair-pay problems"). The table
    # under the chart keeps the full one-line names, and the tooltip
    # and the click readout use the full names too (looked up by
    # position in _bridge_labels, never the short chart label).
    _bridge_chart_labels = [["Today's", "total"], "Pay raises", ["New", "people"],
                            ["Market", "rises"], ["Fair-pay", "fixes"],
                            ["New", "total"]]
    _bridge_values = [float(M["total_labor_cost"]), float(sc["raises"]), float(sc["hires"]), float(sc["drift"]), float(sc["fix"]), float(new_cost)]
    _bridge_config = {
        "type": "bar",
        "data": {"labels": _bridge_chart_labels,
                 "datasets": [{"label": "Money",
                               "data": _bridge_values,
                               "backgroundColor": ["#14497e", "#2563eb", "#3f83c8", "#6b95c3", "#b1611a", "#14497e"],
                               "borderColor": "#33475e", "borderWidth": 0.5}]},
        "options": {"onClick": "__PIN_CLICK__",
                    "plugins": {"legend": {"display": False},
                                "tooltip": {"callbacks": {"label": "__BRIDGE_TOOLTIP__"}}},
                    "scales": {"y": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6, "callback": "__MONEY_TICK__"}},
                               "x": {"ticks": {"maxRotation": 0, "minRotation": 0, "autoSkip": False}}}},
        "plugins": ["__PIN_PLUGIN__"],
    }
    _bridge_names_js = json.dumps(_bridge_labels)
    _bridge_pin_js = (
        "function(evt, elements, chart) {"
        " if (!elements || !elements.length) return;"
        " var el = elements[0];"
        " var v = chart.data.datasets[el.datasetIndex].data[el.index];"
        " var names = " + _bridge_names_js + ";"
        " chart.$pinText = names[el.index] + ': $' + Math.round(Number(v)).toLocaleString('en-US');"
        " chart.update(); }")
    _bridge_view = st.session_state.get("bridge_view", "chart")
    if _bridge_view == "table":
        if st.button("If you want to see the chart, click here", key="bridge_toggle"):
            st.session_state["bridge_view"] = "chart"
            st.rerun()
        _bridge = pd.DataFrame({
            "Piece of the cost": _bridge_labels,
            "Money": [fmt(v) for v in _bridge_values]})
        st.dataframe(_bridge, use_container_width=True, hide_index=True)
    else:
        if st.button("If you want to see it as a table, click here", key="bridge_toggle"):
            st.session_state["bridge_view"] = "table"
            st.rerun()
        click_line("Click on each bar to find the exact amount — it shows on the chart.")
        chartjs_chart("costBridgeChart", _bridge_config, height=300, js_replacements={
            "__BRIDGE_TOOLTIP__": "function(context) { var names = " + _bridge_names_js + "; return names[context.dataIndex] + ': $' + Math.round(Number(context.parsed.y)).toLocaleString('en-US'); }",
            "__MONEY_TICK__": "function(value) { return '$' + Math.round(Number(value)).toLocaleString('en-US'); }",
            "__PIN_CLICK__": _bridge_pin_js,
            "__PIN_PLUGIN__": PIN_PLUGIN_JS,
        }, aria_label="Bar chart of how the cost moves from today's total people cost to this scenario's new total, piece by piece: pay raises, net new people, keeping up with market pay rises, and fixing the fair-pay problems. The same figures are in the table view, one click above the chart.")
    st.write("The Money View for Finance page starts from the same today's-cost figure, so the two pages always agree.")
    st.markdown("#### Two scenarios side by side")
    other = st.selectbox("Compare your settings above with:", list(_presets), key="scen_compare")
    sc_b = scenario(**_presets[other])
    _side = pd.DataFrame({
        "Scenario": ["Your settings above", other],
        "New total people cost": [fmt(new_cost), fmt(sc_b["total"])],
        "Share of money taken in": [f"{new_cost/rev*100:.1f}%", f"{sc_b['total']/rev*100:.1f}%"],
        "Change from today": [fmt(new_cost-M["total_labor_cost"]), fmt(sc_b["total"]-M["total_labor_cost"])]})
    st.dataframe(_side, use_container_width=True, hide_index=True)
    if PRIOR is None:
        st.write(f"**Context from last cycle:** your file is a single staff list, so there is no last cycle to compare with here — and if the fair-pay problems are left alone, about {fmt(DO_NOTHING_COST)} is at risk from people leaving over pay (worked out on the Overview page).")
    else:
        st.write(f"**Context from last cycle:** the leftover pay gap was {PRIOR['adjusted_gap_pct']:.1f}% last cycle and is {M['adjusted_gap_pct']:.1f}% now — and if the fair-pay problems are left alone, about {fmt(DO_NOTHING_COST)} is at risk from people leaving over pay (worked out on the Overview page).")
    _doing_nothing_block("**Pay now or pay more later — that doing-nothing risk, split by group:**")
    with st.expander("The check reads — how we got here in the what-if costing"):
        st.markdown(
         "The steps below are the method — what the costing does for any company. The figures in them are the ones from this check.\n"
         "1. **Start from today's totals.** The starting point is the whole staff list on this app: today's headcount and today's total cost of all pay and benefits.\n"
         "2. **Apply your choices, piece by piece.** The average raise % is added to people costs; if the freeze box is ticked, the raise is skipped on the Level 6 and above share of people costs only (that share is worked out from the staff list — about 36% of people costs sit at Level 6 and above on this check), and new people are costed at the below-Level-6 average cost per person, because the freeze means no new hires at Level 6 and above. The market-rise % adds the cost of keeping up: every pay range is moved up by that rise and everyone who would fall below the new low end is costed a catch-up raise, person by person. The cost of fixing the pay problems is added if that box is ticked.\n"
         "3. **Re-add the whole company.** Every change re-adds the whole company's cost from that same staff list — nothing is estimated from a sample — and the pieces are shown separately in the cost breakdown under the result, so the move from today's cost to the new cost can be followed dollar by dollar.\n"
         "4. **Compare with the money coming in.** The new total is divided by the money the company takes in (revenue — the figure set at the top of this page) to show people costs as a share of money in, and the change from today is shown in dollars.\n"
        )
    nav_buttons("7. Leader What-If Planner")

def page_money():
    _fc_all = df.groupby("cost_center").fully_loaded.sum()
    _bd_all = _fc_all * np.linspace(0.94, 1.06, len(_fc_all))
    _var_all = ((_fc_all - _bd_all) / _bd_all * 100).fillna(0)
    _over_all = _fc_all - _bd_all
    _yrs_pool = _stock_years()
    hero(f"This page shows how the money view is built: what each person is paid, the costs that sit on top of pay, every team set against its budget, and the stock pool counted from the grants people actually hold. The true cost of employing everyone would be {fmt(M['total_labor_cost'])} \u2014 base pay is {fmt(float(df.base_salary.sum()))} of it; the rest is bonuses, overtime, stock, and the costs that sit on top of pay.",
         [("True total cost of all pay and benefits:", fmt(M["total_labor_cost"])),
          ("Base pay on its own:", fmt(float(df.base_salary.sum()))),
          ("Stock pool lasts, at today's pace:", f"about {_yrs_pool:.1f} years" if _yrs_pool is not None else "No stock awards in this file"),
          ("Budget code furthest over plan:", f"{_var_all.idxmax()} (+{float(_var_all.max()):.1f}%)")])
    st.caption("This is the view a chief financial officer (CFO) uses. P&L means the company's profit-and-loss account — the official record of money in and money out.")
    st.markdown("#### Finance in one look")
    # The summary follows the fix-pay budget set further down the
    # page (Dec 10 review): the slider's session value is read here,
    # and ONE helper works out the coverage so this summary and the
    # paragraph under the slider always agree.
    def _fix_coverage(_budget):
        _full = float(M["cost_to_fix"])
        _pct = min(100.0, (_budget / _full * 100) if _full else 100.0)
        _left = max(0.0, _full - _budget)
        if _left < 1:  # the slider starts at the full cost rounded to dollars
            _words = f"{fmt(_budget)} set aside of the {fmt(_full)} fix \u2014 fully covered"
        else:
            _words = (f"{fmt(_budget)} set aside of the {fmt(_full)} fix \u2014 "
                      f"{_pct:.0f}% covered, {fmt(_left)} still to find")
        return _pct, _left, _words
    _fix_budget_now = st.session_state.get("fix_budget_money", int(M["cost_to_fix"]))
    _fix_cov_words = _fix_coverage(_fix_budget_now)[2]
    _cash = float(df.total_cash.sum()); _stock1 = float(M["stock_yearly_dollars"])
    _employer = float(M["total_labor_cost"]) - _cash - _stock1
    _fund_sentence = {"Take it from next year's raise money": "it comes out of next year's raise money",
                      "Set it aside as its own pot": "it is set aside as its own pot, on top of everything else",
                      "Not funded yet": "it is not funded yet"}.get(
                          st.session_state.get("fund_choice", "Take it from next year's raise money"),
                          "it comes out of next year's raise money")
    st.write(f"**True total cost: {fmt(M['total_labor_cost'])}** \u2014 cash pay {fmt(_cash)}, stock {fmt(_stock1)} (one year's worth), and {fmt(_employer)} in benefits, payroll taxes and other employer costs on top of pay.")
    st.write(f"**Cost to fix the pay problems: {fmt(M['cost_to_fix'])}** \u2014 {M['cost_pct_payroll']:.2f}% of payroll. {_fix_cov_words}. How it is being paid for: {_fund_sentence}.")
    st.write(f"**Team furthest over its planned budget: {_var_all.idxmax()}** \u2014 {float(_var_all.max()):.1f}% over plan.")
    st.write(f"**{M['headcount']:,} people** \u2014 average cost per person {fmt(M['total_labor_cost'] / M['headcount'])}.")
    if _yrs_pool is not None:
        st.write(f"**Stock pool:** about {_yrs_pool:.1f} years of awards left at today's pace.")
    st.write(f"On top of every $1 of pay and benefits, the workings add another {LOAD_TXT} cents in benefits, payroll taxes, and other employer costs — worked out at {LOAD_TXT}% on top of pay (that extra-cost rate is called the load factor, and {EFF_LOAD:.2f} is the rate used here — the rate set on the first page, 32% when nobody has set their own). True total cost (the fully loaded cost — pay plus the benefits, payroll taxes and other employer costs on top of it): **{fmt(M['total_labor_cost'])}**, on base pay of {fmt(M['total_base'])}. {LOAD_DISCLOSURE} "
             f"Pay handed over in cash (base pay + bonuses + overtime): {fmt(float(df.total_cash.sum()))}. Pay that is not cash today: the stock awards, worth {fmt(float(df.equity_grant_value.sum()/4))} for each year of the 4 years they are earned over. "
             f"Costs that cannot easily come down: base pay is {float(df.base_salary.sum()/df.total_cash.sum()*100):.0f}% of all cash pay — the rest (bonuses and overtime) can go up or down with the year.")
    _cost_by_name = cost_parts_by_name()
    _dough_colors = {"Base pay": "#14497e", "Bonuses": "#2563eb", "Overtime": "#6b95c3",
                     "Stock awards — one year's worth": "#11a393",
                     "Benefits, payroll taxes and other employer costs": "#8394a5"}
    _dough_data = {"parts": [{"label": _lbl, "value": int(round(_v)), "color": _dough_colors[_lbl]}
                             for _lbl, _v in _cost_by_name.items()],
                   "total": fmt(M["total_labor_cost"]),
                   "totalValue": float(int(round(M["total_labor_cost"]))),
                   "aria": ("Doughnut chart of the true total people cost, " + fmt(M["total_labor_cost"]) + ", split into base pay, bonuses, "
                            "overtime, one year's worth of stock awards, and benefits, payroll taxes and other employer costs. "
                            "Every part is labeled outside the circle with its name and its dollars.")}
    st.markdown("#### Where the money goes, in one picture")
    st.write("The five parts add up to the true total cost in the words above: base pay, bonuses, overtime, one year's worth of stock awards, and the employer costs added on top. The ring turns slowly; the labels stay upright so they can always be read.")
    d3_component("costDoughnut", _dough_data, DOUGHNUT_JS, height=466, aria_label=_dough_data["aria"])
    st.markdown("#### Paying for the fix")
    _raise_pot3, _raise_used1, _raise_used2, _raise_left3 = raise_split(3.0)
    st.write(f"Fixing the pay problems costs **{fmt(M['cost_to_fix'])}**, and the company has **not** set a separate pot of money aside for it. There are three ways it could be paid for — pick one and see what it does:")
    _fund_choice = st.radio("How the fix gets paid for",
                            ["Take it from next year's raise money", "Set it aside as its own pot", "Not funded yet"],
                            key="fund_choice")
    if _fund_choice == "Take it from next year's raise money":
        st.write(f"Next year's raise money, at the standard 3% of base pay, is **{fmt(_raise_pot3)}**. Paying the {fmt(M['cost_to_fix'])} fix out of it leaves **{fmt(_raise_left3)}** for everyone's raises — the fix gets done this year, and the year's raises get smaller.")
    elif _fund_choice == "Set it aside as its own pot":
        st.write(f"The fix is paid on top of everything else: total people cost rises from {fmt(M['total_labor_cost'])} to **{fmt(M['total_labor_cost'] + M['cost_to_fix'])}**, and the raise money is untouched.")
    else:
        st.write("The gaps stay until it's funded — the leftover pay gap and the people paid below their range stay exactly as they are.")
    st.markdown("**Money set aside to fix pay (the fix-pay budget)**")
    st.markdown('<div class="slider-explain">Moving this line sets how much money is set aside for the fix. The paragraph below re-works what share of the full fix that covers and the order the money is spent in, and the Finance in one look summary at the top of the page follows it too. The team budgets further down are planned-versus-actual people cost and don\'t move with this line. This starts at the full cost of the fix — change it to match the budget Finance has set aside; if there is no budget yet, leave it at the full cost.</div>', unsafe_allow_html=True)
    _fix_budget = st.slider("Money set aside to fix pay (the fix-pay budget)", 0, int(M["cost_to_fix"] * 1.5) + 1000, int(M["cost_to_fix"]), step=5000, key="fix_budget_money", format="$%,d", label_visibility="collapsed")
    _fix_pct = _fix_coverage(_fix_budget)[0]
    st.write(f"The full fix is {fmt(M['cost_below_min'])} to bring people up to the low end of their range + {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups. A budget of {fmt(_fix_budget)} covers **{_fix_pct:.0f}%** of the full fix. The order we spend in: people below the low end of their range first ({fmt(M['cost_below_min'])}), then the 'Fix the pay' groups.")

    bud=df.groupby("cost_center").fully_loaded.sum().reset_index().rename(columns={"fully_loaded":"forecast"})
    bud["budget"]=bud.forecast*np.linspace(0.94,1.06,len(bud))
    bud["variance_pct"]=((bud.forecast-bud.budget)/bud.budget*100).round(1)
    bud_show=bud.rename(columns={"cost_center":"Team","forecast":"Actual cost","budget":"Planned budget","variance_pct":"Difference (%)"})[["Team","Planned budget","Actual cost","Difference (%)"]]
    st.write("Each team is set against its planned budget. The planned budgets are worked out from the forecast.")
    # Number columns stay numbers so all three align the same way
    # (right); Team stays left (Dec 10 review).
    st.dataframe(bud_show, use_container_width=True, hide_index=True,
                 column_config={"Planned budget": st.column_config.NumberColumn("Planned budget", format="$%,.0f"),
                                "Actual cost": st.column_config.NumberColumn("Actual cost", format="$%,.0f"),
                                "Difference (%)": st.column_config.NumberColumn("Difference (%)", format="%.1f%%")})
    st.caption("A cost center is the budget code a team's costs are charged to. 'Difference from plan' (called a variance) shows how far expected cost sits above or below the planned budget, as a percentage.")
    st.caption("The system checks every team's expected cost against its planned budget in seconds — hunting for the differences by hand across every team takes hours.")
    st.markdown("#### The year in quarters")
    _q = M["total_labor_cost"]/4
    st.dataframe(pd.DataFrame({"Quarter":["Quarter 1","Quarter 2","Quarter 3","Quarter 4"],
                               "People cost (even split of the year)":[fmt(_q)]*4}), use_container_width=True, hide_index=True)
    st.write("A simple, stated split: the yearly total divided evenly by four. Raises that start part-way through the year change the quarters they land in — the Yearly Pay Raises & the Budget page shows the year-1 effect of the start month you choose there.")
    annual_grant_shares = M["stock_yearly_dollars"]/SHARE_PRICE  # derived from the real grant data, at the stated share price
    if annual_grant_shares > 0:
        st.write(f"**Stock pool:** {POOL_SHARES:,} shares are set aside for employee stock awards (a stated figure). The burn rate is worked out from the grants people actually hold in this data: one year's worth of vesting across all current grants is {fmt(M['stock_yearly_dollars'])}, which at the stated share price of {fmt(SHARE_PRICE)} a share is about **{annual_grant_shares:,.0f} shares a year** → **about {POOL_SHARES/annual_grant_shares:.1f} years ({POOL_SHARES/annual_grant_shares*12:.0f} months)** of stock left at the current speed. The system adds up every grant in the company to get that burn rate, instead of someone hunting through grants by hand.")
    else:
        st.write("No stock awards in this file, so there is no stock pool to count.")
    st.markdown("#### Our working record — checks run this session")
    st.write("These are the checks the system recorded this session — every offer check from the Check a Job Offer page and every promotion check from the Yearly Pay Raises & the Budget page, together in one record, each with the label it got. You don't fill this in: a check lands here on its own when it is run. The record starts empty on each visit, and each check still needs a person to approve it in writing before it goes out — the record shows the label the check gave, not what was decided.")
    _checks = st.session_state.get("offer_checks", [])
    if not _checks:
        st.write("Nothing checked yet this session — offer and promotion checks you run appear here.")
    else:
        _rec_show = pd.DataFrame([{"Kind of check": ("Promotion" if r.get("_kind") == "promotion" else "Offer"),
                                   **{k: v for k, v in r.items() if k not in ("_key", "_kind")}} for r in _checks])
        st.dataframe(_rec_show, use_container_width=True, hide_index=True)
        st.write(f"{len(_checks)} check(s) recorded this session.")
    with st.expander("The check reads — how we got here in the money view"):
        st.markdown(
         "The steps below are the method — what the check does for any company. The figures in them are the ones from this check.\n"
         "1. **Start with what each person is paid.** Base pay, plus bonus, plus overtime is the cash pay. Each person's stock award is counted at one quarter of its 4-year value — one year's worth.\n"
         f"2. **Add the employer's extra costs.** That pay total is multiplied by {EFF_LOAD:.2f} — an extra {LOAD_TXT} cents per dollar for benefits, payroll taxes, and other employer costs (called the load factor). The rate is the one set on the first page — {LOAD_TXT}% on top of pay, 32% when nobody has set their own — and it is the same rate for everyone.\n"
         "3. **Split cash from stock.** Cash is what is paid out now; stock is not cash today — it is earned over 4 years. The page also shows how much of cash pay is base salary, which cannot easily come down, versus bonus and overtime, which can move with the year.\n"
         "4. **Compare with the plan, team by team.** Each team's expected true cost is added up from its own people's pay, set against that team's planned budget, and the difference is shown as a % (called a variance).\n"
         "5. **Split the year into quarters.** The yearly total is split evenly over the four quarters of the year — a simple, stated split.\n"
         "6. **Work out the stock pool from the real grants.** One year's worth of stock is added up from every current grant in the staff list (each grant is earned over 4 years, so a quarter of each grant counts for one year). That dollar figure is turned into shares at the stated share price of $25 a share. The shares set aside (2,000,000, a stated figure) are divided by the shares used in a year to show how many years of awards are left at the current speed. The planned budgets in the team table are worked out from the forecast.\n"
        )
    nav_buttons("8. Money View for Finance")

def page_ask():
    st.markdown("## If you have a question")
    hero("Ask anything about this app's numbers — every answer is taken only from those numbers and shows the figures it used.",
         [("Cost to fix the pay problems:", fmt(M["cost_to_fix"])),
          ("Pay gap left after fair reasons:", f"{M['adjusted_gap_pct']:.1f}%"),
          ("People paid below their range:", f"{M['below_min_n']}"),
          ("Stock pool lasts, at today's pace:", f"about {_stock_years():.1f} years" if _stock_years() is not None else "No stock awards in this file")])


    st.write("The chatbot explains any number in this app and how it was built — including how a person's raise was worked out, piece by piece.")
    # The full chat section lives HERE, in this page's own flow — the
    # one page that carries it as content. Every other page meets the
    # chat only through the floating button and its drawer (see
    # render_ask_chat), so no other page's flow ends with a chat
    # section after its own last block.
    _chat_contents("chat_form_page", in_page=True)
    with st.expander("The check reads — how we got here in the answers"):
        st.markdown(
         "The steps below are the method — what the answers do for any company. The figures in them are the ones from this check.\n"
         "1. **Type your own question** in the chat that opens from the 'Have a question? Ask' button — the button pinned to the bottom right of every page. Typed questions are matched to the numbers on this app's pages — no outside information is used, and a question the numbers cannot answer gets an honest 'I can't answer that' with a list of what can be answered.\n"
         "2. **Fill the answer only with numbers already worked out.** Every figure in an answer comes from the same shared workings used by the other pages, so an answer here can never disagree with the Fair Pay or Overview pages.\n"
         "3. **Show the numbers used.** Each answer ends by naming the numbers it used, so anyone can check it against the page it came from.\n"
         "4. **The raise build-up on the Yearly Pay Raises page works the same way.** It builds one person's raise from the same pieces the chat explains — the top-up, the fair-pay fix, the performance part — from the same shared workings, so the page and the chat always agree.\n"
        )
    nav_buttons("9. If you have a question")

def _final_results_lines():
    """The complete results of the check on the dataset currently in
    the app, as (label, value) lines in plain words \u2014 the ONE list
    behind both the Export page's Final results block and the
    downloadable final-results page, so the two always agree. Every
    figure comes from the shared engine (M and the module's shared
    workings); nothing is worked out a second time here. A measure
    the file is too small to support reads as a plain not-enough
    line instead of a zero dressed up as a result."""
    _men = df[df.gender == "Male"]; _women = df[df.gender == "Female"]
    _gaps_ok = len(_men) >= 8 and len(_women) >= 8
    lines = [("People", f"{M['headcount']:,}"),
             ("Fully loaded total cost of all pay and benefits", fmt(M["total_labor_cost"]))]
    lines.append(("Benefits, payroll taxes and other employer costs",
                  f"{fmt(cost_parts_by_name()['Benefits, payroll taxes and other employer costs'])} "
                  f"— worked out at {LOAD_TXT}% on top of pay. "
                  f"If no benefits cost is given, {LOAD_TXT}% is added on top of pay "
                  "to cover benefits, payroll taxes and other employer costs."))
    if _gaps_ok:
        lines.append(("Starting pay gap",
                      f"{M['raw_gap_pct']:.1f}% \u2014 men's middle pay is {fmt(M['median_base_male'])} "
                      f"and women's middle pay is {fmt(M['median_base_female'])}"))
        if M["adjusted_gap_pct"] >= 0:
            lines.append(("Gap left after fair reasons", f"{M['adjusted_gap_pct']:.1f}%"))
        else:
            lines.append(("Gap left after fair reasons",
                          f"{M['adjusted_gap_pct']:.1f}% \u2014 the leftover runs the other way: after the "
                          f"fair reasons, women are paid more than men on this measure, "
                          f"by {abs(M['adjusted_gap_pct']):.1f}%"))
    else:
        _gap_line = ("Not enough people to read this \u2014 the check needs at least "
                     "8 men and 8 women in the file.")
        lines.append(("Starting pay gap", _gap_line))
        lines.append(("Gap left after fair reasons", _gap_line))
    _measurable = any(len(g[g.gender == "Female"]) >= 8 and len(g[g.gender == "Male"]) >= 8
                      for _, g in df.groupby(["family", "level"]))
    if _measurable:
        _labels = M["triage"].action.map({"Adjust": "Fix the pay",
                                           "Justify": "Write down the reason",
                                           "Explained": "Explained"}).value_counts()
        _n_flag = len(M["triage"])
        _parts = [f"{int(_labels[k])} labeled '{k}'"
                  for k in ("Fix the pay", "Write down the reason", "Explained")
                  if int(_labels.get(k, 0))]
        lines.append(("Groups flagged, with a gap of 5% or bigger",
                      f"{_n_flag}" + (f" \u2014 {', '.join(_parts)}" if _parts else "")))
    else:
        lines.append(("Groups flagged, with a gap of 5% or bigger",
                      "Not enough people to read this \u2014 a group needs at least 8 women "
                      "and 8 men in the same kind of job and level."))
    lines.append(("Cost to fix", f"{fmt(M['cost_to_fix'])} \u2014 {M['cost_pct_payroll']:.2f}% of payroll"))
    lines.append(("People paid inside their pay range",
                  f"{M['pct_in_band']:.1f}% \u2014 {M['below_min_n']} people below the low end of their "
                  f"range, {M['above_max_n']} people above the top end"))
    if len(_men) and len(_women):
        lines.append(("Share in level 6 and above jobs",
                      f"Women {M['promo_female']:.1f}% \u2014 men {M['promo_male']:.1f}%"))
    else:
        lines.append(("Share in level 6 and above jobs",
                      "Not enough people to read this \u2014 the file needs both men and women."))
    _low_m = _men[_men.level <= 4]; _low_w = _women[_women.level <= 4]
    if len(_low_m) and len(_low_w):
        lines.append(("Overtime at levels 1\u20134",
                      f"Men earn overtime worth {M['overtime_pct_male']:.1f}% of their base pay "
                      f"\u2014 women earn {M['overtime_pct_female']:.1f}%"))
    else:
        lines.append(("Overtime at levels 1\u20134",
                      "Not enough people to read this \u2014 it needs men and women in "
                      "levels 1\u20134 jobs."))
    _sen_m = _men[_men.level >= 6]; _sen_w = _women[_women.level >= 6]
    if len(_sen_m) and len(_sen_w) and M["equity_median_male"]:
        if M["equity_gap_pct"] >= 0:
            _stock_gap = f"a gap of {M['equity_gap_pct']:.1f}%"
        else:
            _stock_gap = f"women's middle award is {abs(M['equity_gap_pct']):.1f}% higher"
        lines.append(("Stock awards at level 6 and above",
                      f"Men's middle award {fmt(M['equity_median_male'])} \u2014 women's middle "
                      f"award {fmt(M['equity_median_female'])} ({_stock_gap})"))
    else:
        lines.append(("Stock awards at level 6 and above",
                      "Not enough people to read this \u2014 it needs men and women in "
                      "level 6 and above jobs."))
    lines.append(("Cost of doing nothing",
                  f"About {fmt(DO_NOTHING_COST)} at risk from people leaving over pay"))
    return lines


def _final_results_html(lines):
    """The downloadable final-results page: ONE self-contained HTML
    file holding exactly the lines _final_results_lines produced \u2014
    no external assets, the app's layered blues, and a layout that
    prints cleanly, so it opens as a page in any browser."""
    import html as _html
    _rows = "".join(
        f'<tr><th scope="row">{_html.escape(label)}</th><td>{_html.escape(value)}</td></tr>'
        for label, value in lines)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Final results</title>
<style>
  body{{ font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
        color:#1f2a37; margin:40px auto; max-width:760px; padding:0 20px; line-height:1.5; }}
  h1{{ color:#14497e; font-size:1.9rem; margin:0 0 4px 0; }}
  .sub{{ color:#33475e; margin:0 0 24px 0; }}
  table{{ border-collapse:collapse; width:100%; }}
  th, td{{ text-align:left; vertical-align:top; padding:10px 12px;
          border-bottom:1px solid #b9d2ec; }}
  th{{ color:#14497e; font-weight:600; width:42%; background:#eef4fb; }}
  td{{ font-weight:500; }}
  @media print{{
    body{{ margin:0; max-width:none; }}
    th{{ background:#eef4fb !important; -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
  }}
</style>
</head>
<body>
<h1>Final results</h1>
<p class="sub">Worked out from the staff list currently in the app.</p>
<table>
{_rows}
</table>
</body>
</html>
"""


def page_export():
    """Page 10 \u2014 take the numbers out: every download on this page is
    worked out from the dataset currently in the app (the built-in
    company, or the visitor's uploaded file), so what leaves the app
    always matches what the pages show."""
    st.markdown("## Take the numbers out")
    st.write("Everything below is worked out from the file currently in the app \u2014 the built-in company, or the file you uploaded.")
    st.markdown("#### Final results")
    st.write("The whole check on one page \u2014 every figure worked out from the file currently in the app.")
    _fr_lines = _final_results_lines()
    for _label, _value in _fr_lines:
        st.markdown(f"**{_label}:** {_value}")
    st.download_button("Download the final results page",
                       _final_results_html(_fr_lines), file_name="final-results.html", mime="text/html")
    st.markdown("---")
    _fx = FIXLIST.rename(columns={"name": "Name", "employee_id": "Employee ID", "family": "Kind of job", "level": "Level",
                                  "current_pay": "Current pay", "target_pay": "Target pay", "raise_needed": "Raise needed"})
    st.download_button("Download the fix list \u2014 one row per person, with the raise each person would get",
                       _fx.to_csv(index=False), file_name="pay-fix-list.csv", mime="text/csv")
    if len(M["triage"]):
        _tg = M["triage"].assign(action=M["triage"].action.map({"Adjust": "Fix the pay", "Justify": "Write down the reason", "Explained": "Explained"})).rename(
            columns={"family": "Kind of job", "level": "Level", "n_female": "Women in the group", "n_male": "Men in the group", "gap_pct": "Pay gap (%)", "action": "Label"})
        _tg_csv = _tg[["Kind of job", "Level", "Women in the group", "Men in the group", "Pay gap (%)", "Label"]].to_csv(index=False)
    else:
        _tg_csv = "Kind of job,Level,Women in the group,Men in the group,Pay gap (%),Label\n"
    st.download_button("Download the flagged groups (sex check), with their gaps and labels",
                       _tg_csv, file_name="flagged-groups-sex-check.csv", mime="text/csv")
    if len(RACE["flagged"]):
        _rf = RACE["flagged"].rename(columns={"family": "Kind of job", "level": "Level", "group": "Group", "n_group": "People in the group", "n_everyone": "Everyone in the same job and level", "gap_pct": "Pay gap (%)"})
        _rf_csv = _rf.to_csv(index=False)
    else:
        _rf_csv = "Kind of job,Level,Group,People in the group,Everyone in the same job and level,Pay gap (%)\n"
    st.download_button("Download the flagged groups (race), with their gaps",
                       _rf_csv, file_name="flagged-groups-race.csv", mime="text/csv")
    if len(FIXLIST):
        _byfam = FIXLIST.groupby("family").raise_needed.sum().reset_index().rename(columns={"family": "Kind of job", "raise_needed": "Fix money"})
        _byfam["Fix money"] = _byfam["Fix money"].round(2)
        _byfam_csv = _byfam.to_csv(index=False)
    else:
        _byfam_csv = "Kind of job,Fix money\n"
    st.download_button("Download where the fix money goes, by kind of job",
                       _byfam_csv, file_name="fix-money-by-kind-of-job.csv", mime="text/csv")
    _raise_pct = _current_merit_pct()
    st.download_button("Download the raise list from the current budget \u2014 a file your payroll system can read",
                       _raise_list_frame(_raise_pct).to_csv(index=False),
                       file_name="merit-raise-list.csv", mime="text/csv")
    _checks = st.session_state.get("offer_checks", [])
    if _checks:
        _rec = pd.DataFrame([{"Kind of check": ("Promotion" if r.get("_kind") == "promotion" else "Offer"),
                              **{k: v for k, v in r.items() if k not in ("_key", "_kind")}} for r in _checks])
        st.download_button("Download the working record from this session",
                           _rec.to_csv(index=False), file_name="working-record.csv", mime="text/csv")
    else:
        st.download_button("Download the working record from this session",
                           "", file_name="working-record.csv", mime="text/csv", disabled=True)
        st.caption("No checks recorded yet this session")
    nav_buttons("10. Export")


# ---------------------------------------------------------------------------
# Page-by-page navigation: one page at a time. The radio above the page is
# bound to st.session_state; the Next/Previous buttons at the foot of every
# page set the same state through a callback. Every page change is counted
# and lands the reader at the very top of the new page (see the scroll
# reset below), so the app reads as a flow, page by page, instead of ten
# tabs at once.
# ---------------------------------------------------------------------------
PAGES = [("1. Overview", page_overview),
         ("2. Jobs, Levels & Career Paths", page_jobs),
         ("3. Fair Pay & Open Pay Ranges", page_fairpay),
         ("4. Check a Job Offer", page_offer),
         ("5. Compare Pay & Look Ahead", page_compare),
         ("6. Yearly Pay Raises & the Budget", page_merit),
         ("7. Leader What-If Planner", page_leader),
         ("8. Money View for Finance", page_money),
         ("9. If you have a question", page_ask),
         ("10. Export", page_export)]
# Scroll-to-top on page change — THIRD mechanism. The first two failed
# live in a very specific pattern: the FIRST navigation after a fresh
# page load landed at the top; EVERY LATER navigation kept the old
# scroll position, while jumps made from the selector at the top worked
# (the reader was already at the top). The evidence points at delivery,
# not at the reset itself: a components.html block whose content is
# identical on a later rerun is not re-executed by Streamlit — the
# component is treated as unchanged, its iframe is left in place, and
# the script inside it never runs again. Both earlier mechanisms (a
# burst of timed resets; then the persistent MutationObserver loop) were
# delivered inside that once-only block, so on repeat navigations no
# reset code ran at all.
#
# This mechanism fixes the delivery:
#   * every page change — Next/Previous button or selector, detected the
#     same way as before — increments a navigation counter held in
#     session state (_nav_count);
#   * the reset component's HTML is built per navigation with the
#     counter and the target page name embedded in the script text
#     itself, so the block's content differs on EVERY navigation and
#     Streamlit mounts it as a new component and executes it every time;
#   * inside, the persistent reset from the second mechanism is kept
#     unchanged — it was never the weak part: scrollRestoration 'manual',
#     focus dropped from the clicked control, a MutationObserver plus a
#     50 ms interval forcing scrollTop = 0 on the window and on every
#     element Streamlit may use as its scroll container, stopping only
#     after the top has held for a full second with the new page's hero
#     strip present, hard stop at 4 seconds;
#   * as a second, independent safety net, a zero-height anchor element
#     whose id carries the same counter is rendered as the first content
#     element of the run, above the selector: its identity changes on
#     every navigation, so if Streamlit's own focus/scroll handling
#     goes to the first changed element after a rerun, that element is
#     at the top of the page, not the clicked button at the bottom.
# The global CSS also sets html{scroll-behavior:auto !important}, so no
# scroll on this page can ever be smoothed into a glide.
SCROLL_TOP_JS = """<script>
/* nav-reset __NAV_TOKEN__ */
(function () {
  var NAV_RESET_COUNT = __NAV_COUNT__;
  var NAV_RESET_PAGE = "__NAV_PAGE__";
  var p = window.parent;
  var doc = p.document;
  try { p.history.scrollRestoration = 'manual'; } catch (e) {}
  try { doc.documentElement.setAttribute('data-nav-reset', NAV_RESET_COUNT + ' -> ' + NAV_RESET_PAGE); } catch (e) {}
  var sels = ['[data-testid="stAppViewContainer"]', '[data-testid="stMain"]', 'section.main', '.main'];
  function toTop() {
    try {
      p.scrollTo(0, 0);
      if (doc.documentElement) { doc.documentElement.scrollTop = 0; }
      if (doc.body) { doc.body.scrollTop = 0; }
      for (var i = 0; i < sels.length; i++) {
        var els = doc.querySelectorAll(sels[i]);
        for (var j = 0; j < els.length; j++) { els[j].scrollTop = 0; }
      }
      if (!toTop.blurred && doc.activeElement && doc.activeElement.blur) { doc.activeElement.blur(); toTop.blurred = true; }
    } catch (e) {}
  }
  function atTop() {
    if ((p.scrollY || 0) !== 0) { return false; }
    for (var i = 0; i < sels.length; i++) {
      var els = doc.querySelectorAll(sels[i]);
      for (var j = 0; j < els.length; j++) { if (els[j].scrollTop !== 0) { return false; } }
    }
    return true;
  }
  function heroHere() { return !!doc.querySelector('.hero-strip'); }
  var start = Date.now();
  var stableSince = null;
  var done = false;
  var observer = null;
  var timer = null;
  function stop() {
    if (done) { return; }
    done = true;
    if (observer) { try { observer.disconnect(); } catch (e) {} }
    if (timer !== null) { clearInterval(timer); }
  }
  function tick() {
    if (done) { return; }
    if (!atTop()) { toTop(); }
    if (atTop() && heroHere()) {
      if (stableSince === null) { stableSince = Date.now(); }
      if (Date.now() - stableSince >= 300) { stop(); return; }
    } else {
      stableSince = null;
    }
    if (Date.now() - start >= 4000) { stop(); }
  }
  try {
    var lastTick = 0;
    observer = new MutationObserver(function () {
      var now = Date.now();
      if (now - lastTick >= 150) { lastTick = now; tick(); }
    });
    observer.observe(doc.documentElement, { childList: true, subtree: true });
  } catch (e) {}
  timer = setInterval(tick, 100);
  tick();
})();
</script>"""

def scroll_top_html(nav_count, page_label):
    """The scroll-reset component for ONE navigation. The counter and the
    target page name are embedded in the script text itself, so the
    block's content is unique on every navigation — that uniqueness is
    the fix: Streamlit does not re-execute a components.html block whose
    content is unchanged from the previous run, and an unchanged reset
    block is exactly what left later navigations stranded at the old
    scroll position."""
    return (SCROLL_TOP_JS
            .replace("__NAV_TOKEN__", f"#{nav_count} -> {page_label}")
            .replace("__NAV_COUNT__", str(nav_count))
            .replace("__NAV_PAGE__", page_label))

# --- Page-change detection, counter, safety-net anchor -------------------
# The incoming page is read from session state BEFORE the selector is
# drawn: by the time this script runs, the state already holds the new
# page — a nav button's callback set it, or the selector's own widget
# state was updated — which is the same detection the app has always
# used, just read a few lines earlier so the anchor below can be the
# first content element of the run.
_incoming_page = st.session_state.get("page_nav", PAGE_LABELS[0])
_nav_changed = st.session_state.get("_last_page") not in (None, _incoming_page)
if _nav_changed:
    st.session_state["_nav_count"] = st.session_state.get("_nav_count", 0) + 1
_nav_count = st.session_state.get("_nav_count", 0)
# Safety net: a zero-height anchor at the very top of the page whose
# identity changes with the navigation counter (see the mechanism note
# above). It carries no content and is hidden from assistive tech.
st.markdown(
    f'<div id="nav-top-anchor-{_nav_count}" data-nav-count="{_nav_count}" '
    f'data-nav-page="{_incoming_page}" aria-hidden="true" '
    'style="height:0;margin:0;padding:0;overflow:hidden;"></div>',
    unsafe_allow_html=True)
# While a visitor's own staff list is loaded, the banner sits at the top
# of every page: whose numbers these are, and the way back.
_dataset_banner()
_current_page = st.radio("Go to a page", PAGE_LABELS, key="page_nav", horizontal=True)
if _current_page != _incoming_page:
    # The selector returned a page the pre-draw read did not see (not
    # expected — both read the same state): count it as the navigation
    # it is, so the reset below is still unique to this change.
    _nav_changed = True
    st.session_state["_nav_count"] = _nav_count + 1
    _nav_count = st.session_state["_nav_count"]
if _nav_changed:
    _reset_html = scroll_top_html(_nav_count, _current_page)
    # The exact HTML handed to the component, kept in session state the
    # same way the charts keep their data (_viz_data): the test suite
    # asserts from it that two consecutive navigations emit two
    # different blocks carrying the incremented counter.
    st.session_state["_scroll_reset"] = {"count": _nav_count,
                                         "page": _current_page,
                                         "html": _reset_html}
    components.html(_reset_html, height=0)
st.session_state["_last_page"] = _current_page
dict(PAGES)[_current_page]()
# The ONE chatbot, rendered once on every page, after the page itself:
# the fixed bottom-right 'Ask Chat' button and, when open, its panel.
render_ask_chat()
