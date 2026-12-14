from pathlib import Path
import sys
import json
import pickle

# Use the same Python environment as the DBN training project.
WINDOWS_SITE_PACKAGES = Path(r"D:\Lib\site-packages")
if WINDOWS_SITE_PACKAGES.exists() and str(WINDOWS_SITE_PACKAGES) not in sys.path:
    sys.path.insert(0, str(WINDOWS_SITE_PACKAGES))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ================================================================
# TAMIL NADU | RAINFALL ANALYTICS
# Historical analytics + binary Dynamic Bayesian Network
# ================================================================

st.set_page_config(
    page_title="Tamil Nadu | Rainfall Analytics",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
SEQUENCE_FILE = BASE_DIR / "dbn_sequences.csv.gz"
MODEL_FILE = BASE_DIR / "rainfall_dbn_binary_model.pkl"
METRICS_FILE = BASE_DIR / "dbn_binary_metrics.json"
PREDICTIONS_FILE = BASE_DIR / "test_predictions_binary.csv"

RAW_CANDIDATES = [
    BASE_DIR / "rainfall_data.csv",
    BASE_DIR / "TamilNadu_Rainfall_Grid_2000_2024.csv",
]
PREPARED_CANDIDATES = [BASE_DIR / "rainfall_prepared.csv"]

SEASON_LABELS = {
    "Winter": "Winter (Jan–Feb)",
    "Summer": "Summer (Mar–May)",
    "Southwest Monsoon": "Southwest Monsoon (Jun–Sep)",
    "Northeast Monsoon": "Northeast Monsoon (Oct–Dec)",
}
SEASON_ORDER = list(SEASON_LABELS.values())
SEASON_ENCODING = {
    "Winter": 0,
    "Summer": 1,
    "Southwest Monsoon": 2,
    "Northeast Monsoon": 3,
}
TREND_ENCODING = {
    "No Recent Rain": 0,
    "Low Recent Rain": 1,
    "High Recent Rain": 2,
}

# Approximate town search reference coordinates. These are used only to
# find the nearest rainfall grid, NOT to claim that a grid is inside a town.
TOWN_COORDINATES = {
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Madurai": (9.9252, 78.1198),
    "Tiruchirappalli": (10.7905, 78.7047),
    "Salem": (11.6643, 78.1460),
    "Tirunelveli": (8.7139, 77.7567),
    "Thoothukudi": (8.7642, 78.1348),
    "Erode": (11.3410, 77.7172),
    "Vellore": (12.9165, 79.1325),
    "Thanjavur": (10.7870, 79.1378),
    "Dindigul": (10.3673, 77.9803),
    "Karur": (10.9601, 78.0766),
    "Kanchipuram": (12.8342, 79.7036),
    "Cuddalore": (11.7480, 79.7714),
    "Villupuram": (11.9401, 79.4861),
    "Nagapattinam": (10.7672, 79.8449),
    "Ramanathapuram": (9.3639, 78.8395),
    "Sivaganga": (9.8433, 78.4809),
    "Virudhunagar": (9.5680, 77.9624),
    "Tenkasi": (8.9590, 77.3152),
    "Nagercoil": (8.1833, 77.4119),
    "Ooty": (11.4064, 76.6932),
    "Tiruppur": (11.1085, 77.3411),
    "Krishnagiri": (12.5186, 78.2137),
    "Dharmapuri": (12.1277, 78.1579),
    "Ariyalur": (11.1401, 79.0786),
    "Perambalur": (11.2342, 78.8807),
    "Pudukkottai": (10.3797, 78.8208),
    "Tiruvarur": (10.7661, 79.6344),
    "Mayiladuthurai": (11.1035, 79.6550),
    "Tiruvannamalai": (12.2253, 79.0747),
    "Ranipet": (12.9273, 79.3333),
    "Tirupattur": (12.4960, 78.5730),
    "Kallakurichi": (11.7380, 78.9639),
    "Chengalpattu": (12.6819, 79.9888),
    "Tiruvallur": (13.1439, 79.9089),
    "The Nilgiris": (11.4916, 76.7337),
    "Kanniyakumari": (8.0883, 77.5385),
}

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f4f7fb; }
    [data-testid="stSidebar"] { background: #10243a; }
    [data-testid="stSidebar"] * { color: #eaf2f8; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #eaf2f8 !important; }
    .brand { padding: 8px 4px 18px 4px; }
    .brand-name { font-family: Manrope,sans-serif; font-weight: 800; font-size: 1.15rem; letter-spacing: .02em; color: white; }
    .brand-name span { color: #55d6c2; }
    .brand-sub { color: #a9bdce; font-size: .68rem; letter-spacing: .14em; text-transform: uppercase; margin-top: 3px; }
    .hero { background: linear-gradient(115deg,#10243a 0%,#16465a 58%,#087f83 100%); padding: 30px 34px; border-radius: 20px; color: white; margin: 4px 0 22px 0; box-shadow: 0 12px 32px rgba(16,36,58,.12); }
    .hero-kicker { color: #9fe3dc; text-transform: uppercase; letter-spacing: .16em; font-size: .7rem; font-weight: 700; margin-bottom: 9px; }
    .hero-title { font-family: Manrope,sans-serif; color: white !important; font-size: 2rem; line-height: 1.18; font-weight: 800; margin: 0 0 8px 0; }
    .hero-copy { color: #d9e9ef; font-size: .96rem; margin: 0; max-width: 950px; }
    .section-kicker { color: #0b8584; font-size: .69rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; margin: 5px 0 4px 0; }
    .section-copy { color: #64778b; font-size: .9rem; margin: -2px 0 14px 0; }
    .stMetric { background: white; border: 1px solid #e3eaf1; padding: 12px 15px; border-radius: 14px; box-shadow: 0 3px 12px rgba(22,48,72,.035); }
    div[data-testid="stDataFrame"] { border: 1px solid #e4ebf2; border-radius: 12px; overflow: hidden; }
    .note { background: #fff8e8; border: 1px solid #f0dfb9; border-left: 4px solid #d59a32; padding: 13px 16px; border-radius: 10px; color: #614c27; font-size: .88rem; margin: 10px 0 16px 0; }
    .good-note { background: #eaf7f4; border: 1px solid #cce9e2; border-left: 4px solid #159b83; padding: 13px 16px; border-radius: 10px; color: #225c53; font-size: .88rem; margin: 10px 0 16px 0; }
    .result { background: white; border: 1px solid #dfe9ef; border-radius: 16px; padding: 20px 22px; box-shadow: 0 5px 18px rgba(22,48,72,.05); }
    .result-label { color: #718397; font-size: .75rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; }
    .result-value { color: #12334b; font-family: Manrope,sans-serif; font-size: 1.8rem; font-weight: 800; margin: 5px 0 2px 0; }
    .small-muted { color: #718397; font-size: .8rem; }
    h1,h2,h3 { font-family: Manrope,sans-serif !important; color: #17334b; }
    </style>
    """,
    unsafe_allow_html=True,
)


def hero(kicker, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div><p class="hero-copy">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section(title, description=None):
    st.markdown(f'<div class="section-kicker">{title}</div>', unsafe_allow_html=True)
    if description:
        st.markdown(f'<div class="section-copy">{description}</div>', unsafe_allow_html=True)


def find_existing(paths):
    return next((p for p in paths if p.exists()), None)


def grid_coordinates(grid):
    """Parse GRID IDs, accepting either LAT_LON or LON_LAT ordering.

    Tamil Nadu's approximate extent is used only as a plausibility check;
    it is not treated as an official administrative boundary.
    """
    try:
        first_text, second_text = str(grid).strip().split("_", 1)
        first, second = float(first_text), float(second_text)

        # Standard dataset convention: latitude_longitude.
        lat, lon = first, second

        # Detect the common reversed convention: longitude_latitude.
        if (76.0 <= first <= 81.0) and (7.0 <= second <= 14.5):
            lat, lon = second, first

        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return np.nan, np.nan

        # Reject coordinates clearly outside the Tamil Nadu study region.
        if not (7.0 <= lat <= 14.5 and 75.0 <= lon <= 82.0):
            return np.nan, np.nan
        return lat, lon
    except (TypeError, ValueError):
        return np.nan, np.nan


def season_for_month(month):
    if month in (1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Southwest Monsoon"
    return "Northeast Monsoon"


def nearest_grid(latitude, longitude, coordinate_frame):
    """Return the closest available grid using great-circle distance."""
    if coordinate_frame.empty:
        raise ValueError("No valid Tamil Nadu rainfall-grid coordinates were found.")
    lat1 = np.radians(float(latitude))
    lon1 = np.radians(float(longitude))
    lat2 = np.radians(coordinate_frame["LATITUDE"].to_numpy(dtype=float))
    lon2 = np.radians(coordinate_frame["LONGITUDE"].to_numpy(dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    distances_km = 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return str(coordinate_frame.iloc[int(np.argmin(distances_km))]["GRID"])


@st.cache_resource(show_spinner="Loading prepared DBN sequences...")
def load_sequences(path_text):
    # Keep only the seven source columns used by the application.
    # Categorical and small numeric dtypes substantially reduce RAM usage.
    required = [
        "DATE", "GRID", "CURRENT_RAIN_CATEGORY", "RECENT_TREND",
        "SEASON", "NEXT_SEASON", "NEXT_RAIN_CATEGORY"
    ]
    available_columns = pd.read_csv(path_text, nrows=0).columns
    missing = set(required).difference(available_columns)
    if missing:
        raise ValueError(
            f"dbn_sequences.csv.gz is missing columns: {sorted(missing)}"
        )
    frame = pd.read_csv(
        path_text,
        usecols=required,
        parse_dates=["DATE"],
        dtype={
            "GRID": "category",
            "CURRENT_RAIN_CATEGORY": "float32",
            "RECENT_TREND": "category",
            "SEASON": "category",
            "NEXT_SEASON": "category",
            "NEXT_RAIN_CATEGORY": "float32",
        },
        low_memory=False,
    )
    frame = frame.dropna(
        subset=["DATE", "CURRENT_RAIN_CATEGORY", "NEXT_RAIN_CATEGORY"]
    )
    frame["RAIN_0"] = (frame["CURRENT_RAIN_CATEGORY"] > 0).astype("int8")
    frame["RAIN_1"] = (frame["NEXT_RAIN_CATEGORY"] > 0).astype("int8")
    frame["TREND_0"] = pd.to_numeric(
        frame["RECENT_TREND"].map(TREND_ENCODING), errors="coerce"
    )
    frame["SEASON_0"] = pd.to_numeric(
        frame["SEASON"].map(SEASON_ENCODING), errors="coerce"
    )
    frame["SEASON_1"] = pd.to_numeric(
        frame["NEXT_SEASON"].map(SEASON_ENCODING), errors="coerce"
    )
    frame = frame.dropna(subset=["TREND_0", "SEASON_0", "SEASON_1"])
    for column in ["TREND_0", "SEASON_0", "SEASON_1"]:
        frame[column] = frame[column].astype("int8")

    # Do not sort the full 1.2M-row table at startup. Individual grid
    # selections are sorted only when a date-ordered view is required.
    return frame


@st.cache_resource(show_spinner="Loading historical rainfall measurements...")
def load_amount_data(path_text):
    # Inspect only the header first, then read only the columns we need.
    header = pd.read_csv(path_text, nrows=0)
    lower_lookup = {str(c).strip().lower(): c for c in header.columns}
    if "DATE" not in header.columns:
        raise ValueError("Rainfall dataset must contain a DATE column.")

    grid_col = lower_lookup.get("grid")
    amount_col = next(
        (lower_lookup[k] for k in ["rainfall_mm", "rainfall", "rainfall (mm)", "value"] if k in lower_lookup),
        None,
    )

    if grid_col and amount_col:
        out = pd.read_csv(
            path_text,
            usecols=["DATE", grid_col, amount_col],
            parse_dates=["DATE"],
            dtype={grid_col: "category", amount_col: "float32"},
            low_memory=False,
        )
        out = out.rename(
            columns={grid_col: "GRID", amount_col: "RAINFALL_MM"}
        )
        out = out.dropna(subset=["DATE", "RAINFALL_MM"])
        return out

    # Wide-format fallback: read rainfall columns as float32 before melting.
    grid_cols = [c for c in header.columns if c != "DATE"]
    if not grid_cols:
        raise ValueError("No rainfall grid columns found.")
    wide = pd.read_csv(
        path_text,
        parse_dates=["DATE"],
        dtype={column: "float32" for column in grid_cols},
        low_memory=False,
    )
    wide = wide.dropna(subset=["DATE"])
    long = wide.melt(
        id_vars="DATE", value_vars=grid_cols,
        var_name="GRID", value_name="RAINFALL_MM"
    )
    del wide
    long["GRID"] = long["GRID"].astype("category")
    long["RAINFALL_MM"] = pd.to_numeric(
        long["RAINFALL_MM"], errors="coerce"
    ).astype("float32")
    long = long.dropna(subset=["RAINFALL_MM"])
    return long


def get_amount_data():
    """Load the optional rainfall-amount table only on pages that need it."""
    if amount_path is None:
        return None, None
    try:
        return load_amount_data(str(amount_path)), None
    except Exception as exc:
        return None, str(exc)


@st.cache_resource(show_spinner="Loading trained DBN model...")
def load_model(path_text):
    with open(path_text, "rb") as handle:
        return pickle.load(handle)


def build_probability_predictor(model):
    cpd = model.get_cpds(("RAIN", 1))
    if cpd is None:
        raise ValueError("The model does not contain CPD for ('RAIN', 1).")
    values = np.asarray(cpd.get_values(), dtype=float)
    parent_nodes = list(cpd.variables[1:])
    parent_names = []
    for node in parent_nodes:
        if hasattr(node, "node"):
            parent_names.append(node.node)
        elif isinstance(node, tuple):
            parent_names.append(node[0])
        else:
            parent_names.append(str(node))
    feature_map = {"RAIN": "RAIN_0", "TREND": "TREND_0", "SEASON": "SEASON_0"}
    if not set(parent_names).issubset(feature_map):
        raise ValueError(f"Unexpected DBN parent variables: {parent_names}")
    parent_cards = np.asarray(cpd.cardinality[1:], dtype=int)
    child_node = cpd.variables[0]
    child_states = [int(x) for x in cpd.state_names.get(child_node, [0, 1])]
    if set(child_states) != {0, 1}:
        raise ValueError(f"Expected binary rainfall states [0, 1], found {child_states}")
    values = values[[child_states.index(0), child_states.index(1)], :]

    def predict(frame):
        states = [frame[feature_map[parent]].to_numpy(dtype=int) for parent in parent_names]
        columns = np.ravel_multi_index(tuple(states), tuple(parent_cards), mode="raise")
        probs = values[:, columns].T
        probs = np.maximum(probs, 1e-10)
        return probs / probs.sum(axis=1, keepdims=True)

    return predict, parent_names


# ----------------------------- Load assets -----------------------------
if not SEQUENCE_FILE.exists():
    hero("SETUP REQUIRED", "Tamil Nadu | Rainfall Analytics",
         "Place the prepared DBN dataset and trained model beside this app.py file.")
    st.error(f"Cannot find {SEQUENCE_FILE.name} in {BASE_DIR}")
    st.stop()

try:
    sequences = load_sequences(str(SEQUENCE_FILE))
except Exception as exc:
    st.error(f"Could not load DBN sequences: {exc}")
    st.stop()

model = None
model_error = None
probability_function = None
dbn_parents = []
if MODEL_FILE.exists():
    try:
        model = load_model(str(MODEL_FILE))
        probability_function, dbn_parents = build_probability_predictor(model)
    except Exception as exc:
        model_error = str(exc)
else:
    model_error = f"Missing model file: {MODEL_FILE.name}"

metrics = {}
if METRICS_FILE.exists():
    try:
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except Exception:
        metrics = {}

amount_path = find_existing(PREPARED_CANDIDATES) or find_existing(RAW_CANDIDATES)
# The optional rainfall-amount dataset is loaded lazily inside the pages
# that use it, rather than being loaded for every visitor at app startup.

all_grids = sorted(sequences["GRID"].astype(str).unique().tolist())
coords = pd.DataFrame({"GRID": all_grids})
coords[["LATITUDE", "LONGITUDE"]] = coords["GRID"].apply(
    lambda value: pd.Series(grid_coordinates(value))
)
coords = coords.dropna(subset=["LATITUDE", "LONGITUDE"]).reset_index(drop=True)
if coords.empty:
    st.error("No valid Tamil Nadu rainfall-grid coordinates could be parsed from GRID IDs. Check the GRID identifier format in dbn_sequences.csv.gz.")
    st.stop()

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><div style="font-size:1.7rem">🌧️</div>'
        '<div class="brand-name">RAINFALL<span>.ANALYTICS</span></div>'
        '<div class="brand-sub">SPATIO-TEMPORAL RESEARCH PLATFORM</div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "WORKSPACE",
        [
            "Overview", "Rainfall Prediction", "Interactive Grid Map",
            "Rainfall Explorer", "Seasonal Analysis",
            "Model Evaluation", "Methodology"
        ],
    )
    st.markdown("---")
    st.markdown("**DATA COVERAGE**")
    st.caption(f"{sequences['DATE'].min():%d %b %Y} – {sequences['DATE'].max():%d %b %Y}")
    st.caption(f"{len(all_grids):,} grid locations")
    st.caption(f"{len(sequences):,} prepared time sequences")
    st.markdown("---")
    st.caption("Historical research prototype · Not a live weather service")

hero(
    "SPATIO-TEMPORAL · PROBABILISTIC · RESEARCH",
    "Tamil Nadu | Rainfall Analytics",
    "Explore historical rainfall patterns across Tamil Nadu and examine next-day rainfall-occurrence probabilities estimated by a Dynamic Bayesian Network.",
)

# ----------------------------- Overview -----------------------------
if page == "Overview":
    section("Platform overview",
            "A statewide research workspace built around daily gridded rainfall observations and a binary DBN model.")
    wet_share = float(sequences["RAIN_1"].mean() * 100)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grid locations", f"{len(all_grids):,}")
    c2.metric("Daily sequences", f"{len(sequences):,}")
    c3.metric("Study period", f"{sequences['DATE'].min():%Y}–{sequences['DATE'].max():%Y}")
    c4.metric("Rain observations", f"{wet_share:.1f}%",
              help="Share of next-day grid observations with rainfall greater than 0 mm.")

    left, right = st.columns([1.45, 1])
    with left:
        section("Rainfall occurrence through time",
                "Annual share of grid-day sequences with rainfall greater than 0 mm.")
        annual = sequences.groupby(sequences["DATE"].dt.year)["RAIN_1"].mean().mul(100)
        fig = px.line(annual, markers=True,
                      labels={"value": "Rain observations (%)", "YEAR": "Year"})
        fig.update_traces(line_color="#0b8f8c", marker_color="#0b8f8c")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
    with right:
        section("Rain / no-rain distribution",
                "The two target classes used by the current DBN.")
        distribution = sequences["RAIN_1"].map({0: "No Rain", 1: "Rain"}).value_counts().reindex(["No Rain", "Rain"])
        fig = px.pie(values=distribution.values, names=distribution.index, hole=0.68,
                     color=distribution.index,
                     color_discrete_map={"No Rain": "#9aaabd", "Rain": "#0b9a91"})
        fig.update_layout(height=330, margin=dict(l=5, r=5, t=20, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
        st.plotly_chart(fig, width="stretch")

    section("Explore the platform")
    cols = st.columns(3)
    descriptions = [
        ("01 · Prediction", "Inspect a historical one-day-ahead DBN estimate for a selected grid."),
        ("02 · Spatial", "Explore all coordinate-based rainfall grids on a geographic basemap."),
        ("03 · Analytics", "Compare rainfall occurrence and seasonal behaviour."),
    ]
    for col, (heading, copy) in zip(cols, descriptions):
        with col:
            st.markdown(f"**{heading}**")
            st.write(copy)
    if amount_path is None:
        st.info("Rainfall-amount charts are unavailable because rainfall_data.csv / rainfall_prepared.csv was not found. Occurrence analytics and DBN inference can still run from dbn_sequences.csv.gz.")

# ----------------------------- Prediction -----------------------------
elif page == "Rainfall Prediction":
    section("DBN inference laboratory",
            "Choose a familiar town or a grid, then select a historical input date. The DBN estimates rainfall occurrence on the following day.")
    st.markdown(
        '<div class="note"><b>Important:</b> The dataset ends in 2024. Predictions on this page are historical-data-based model demonstrations, not live forecasts for today or tomorrow.</div>',
        unsafe_allow_html=True,
    )
    if model is None:
        st.error(f"The trained binary DBN could not be loaded. {model_error}")
        st.stop()

    mode = st.radio(
        "Prediction mode",
        ["Test-period evaluation sample", "Latest dataset record (historical demo)"],
        horizontal=True,
        help="Test-period sample: checks a historical prediction against its recorded outcome. Latest dataset record: demonstrates the model using the newest available input date. Neither is a live forecast.",
    )

    loc_mode = st.radio("Choose location using", ["Town / city", "Grid ID"], horizontal=True)
    if loc_mode == "Town / city":
        town = st.selectbox("Search town / city", list(TOWN_COORDINATES.keys()))
        town_lat, town_lon = TOWN_COORDINATES[town]
        selected_grid = nearest_grid(town_lat, town_lon, coords)
        st.caption(
            f"Nearest dataset grid to {town}: {selected_grid} "
            f"({grid_coordinates(selected_grid)[0]:.3f}° N, {grid_coordinates(selected_grid)[1]:.3f}° E). "
            "Town coordinates are approximate search references; the grid is not the town centre."
        )
    else:
        selected_grid = st.selectbox("Grid location", all_grids)

    grid_rows = sequences[sequences["GRID"].astype(str) == selected_grid].sort_values("DATE")
    if mode == "Test-period evaluation sample":
        test_start = pd.to_datetime(metrics.get("test_period_start", "2021-03-31"), errors="coerce")
        choices = grid_rows[grid_rows["DATE"] >= test_start] if pd.notna(test_start) else grid_rows
    else:
        choices = grid_rows

    available_dates = choices["DATE"].drop_duplicates().tolist()
    if not available_dates:
        st.warning("No eligible records are available for this grid and prediction mode.")
        st.stop()

    available_dates = pd.to_datetime(pd.Series(available_dates)).sort_values()
    min_available_date = available_dates.iloc[0].date()
    max_available_date = available_dates.iloc[-1].date()
    selected_input_date = st.date_input(
        "Choose historical input date",
        value=max_available_date,
        min_value=min_available_date,
        max_value=max_available_date,
        format="DD/MM/YYYY",
        help="Use the calendar to select a date. The selected date is the input day; the model predicts the following day.",
    )
    selected_input_date = pd.Timestamp(selected_input_date)
    matching_rows = choices[choices["DATE"] == selected_input_date]
    if matching_rows.empty:
        st.warning("No prepared record exists for this exact date and grid. Please choose another date from the calendar.")
        st.stop()
    selected_row = matching_rows.iloc[0]
    model_input = pd.DataFrame([{
        "RAIN_0": int(selected_row["RAIN_0"]),
        "TREND_0": int(selected_row["TREND_0"]),
        "SEASON_0": int(selected_row["SEASON_0"]),
    }])
    probabilities = probability_function(model_input)[0]
    predicted_state = int(np.argmax(probabilities))
    actual_state = int(selected_row["RAIN_1"])
    target_date = pd.Timestamp(selected_input_date) + pd.Timedelta(days=1)
    lat, lon = grid_coordinates(selected_grid)

    st.markdown("### Prediction location")
    l1, l2, l3 = st.columns(3)
    l1.metric("Selected place", town if loc_mode == "Town / city" else "Coordinate grid")
    l2.metric("Grid ID", selected_grid)
    l3.metric("Grid coordinates", f"{lat:.3f}° N, {lon:.3f}° E")

    r1, r2 = st.columns([1.05, 1])
    with r1:
        st.markdown(
            f'<div class="result"><div class="result-label">Most likely next-day outcome</div>'
            f'<div class="result-value">{"Rain" if predicted_state == 1 else "No Rain"}</div>'
            f'<div style="font-size:1.05rem;font-weight:700;color:#0b8985">{probabilities[predicted_state]*100:.2f}% model probability</div>'
            f'<div class="small-muted" style="margin-top:12px">Input date: {pd.Timestamp(selected_input_date):%d %B %Y}<br>'
            f'Predicted target date: {target_date:%d %B %Y}<br>'
            f'Grid: {selected_grid} · {lat:.3f}° N, {lon:.3f}° E</div></div>',
            unsafe_allow_html=True,
        )
    with r2:
        st.metric("Rain probability", f"{probabilities[1]*100:.2f}%")
        st.metric("No-rain probability", f"{probabilities[0]*100:.2f}%")
        st.metric("Previous-day rainfall state", "Rain" if selected_row["RAIN_0"] else "No Rain")

    section("Probability distribution",
            "The higher probability determines the predicted category. Probabilities are model estimates.")
    prob_frame = pd.DataFrame({
        "Outcome": ["No Rain", "Rain"],
        "Probability (%)": probabilities * 100,
    })
    fig = px.bar(
        prob_frame, x="Probability (%)", y="Outcome", orientation="h",
        text=prob_frame["Probability (%)"].map(lambda value: f"{value:.2f}%"),
        color="Outcome",
        color_discrete_map={"No Rain": "#9aaabd", "Rain": "#0b9a91"},
    )
    fig.update_layout(height=230, showlegend=False, margin=dict(l=5, r=10, t=15, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                      xaxis_range=[0, 100])
    st.plotly_chart(fig, width="stretch")

    if mode == "Test-period evaluation sample":
        st.markdown("**Recorded outcome comparison**")
        actual_label = "Rain" if actual_state == 1 else "No Rain"
        predicted_label = "Rain" if predicted_state == 1 else "No Rain"
        if predicted_state == actual_state:
            st.success(f"The historical DBN prediction matched the recorded next-day outcome: {actual_label}.")
        else:
            st.warning(f"The historical DBN prediction was {predicted_label}; the recorded next-day outcome was {actual_label}.")
        st.caption("The known next-day label is used only after inference to evaluate the historical prediction. It is not an input to the prediction.")
    else:
        st.info("This uses the newest available input record for the selected grid. The model estimates the following day, but this is a historical-data demonstration, not a live forecast.")

    with st.expander("See the exact model inputs used"):
        st.dataframe(pd.DataFrame({
            "Input variable": ["Previous-day rainfall state", "Recent rainfall trend", "Season"],
            "Value": [
                "Rain" if selected_row["RAIN_0"] else "No Rain",
                selected_row["RECENT_TREND"],
                selected_row["SEASON"],
            ],
        }), width="stretch", hide_index=True)

# ----------------------------- Interactive map -----------------------------
elif page == "Interactive Grid Map":
    section("Tamil Nadu rainfall grid map",
            "Explore rainfall-grid locations within a Tamil Nadu-focused map view. Each coloured circle represents one dataset grid.")
    st.markdown(
        '<div class="good-note"><b>How to read this map:</b> The view is focused on Tamil Nadu. '
        'Blue marks the selected town reference point; yellow marks its selected nearest rainfall grid. '
        'The remaining circles show dataset grid locations, coloured by historical wet-day frequency. '
        'These are historical research locations, not live weather observations.</div>',
        unsafe_allow_html=True,
    )

    amount_data, amount_error = get_amount_data()
    map_data = coords.copy()
    if amount_data is not None:
        wet_stats = (
            amount_data["RAINFALL_MM"].gt(0)
            .groupby(amount_data["GRID"], observed=True)
            .mean().mul(100).rename("Wet-day frequency (%)")
        )
    else:
        wet_stats = sequences.groupby("GRID", observed=True)["RAIN_1"].mean().mul(100).rename("Rain occurrence (%)")
        if amount_error:
            st.info(f"Rainfall-amount data could not be loaded; showing DBN occurrence instead. Details: {amount_error}")
    map_data = map_data.merge(wet_stats, on="GRID", how="left")
    color_column = wet_stats.name

    # Keep town and grid widgets synchronized. A town change updates the
    # grid widget's actual session-state value before Streamlit renders it.
    def sync_map_grid_from_town():
        town_name = st.session_state.get("map_town_search", "")
        if town_name in TOWN_COORDINATES:
            town_latitude, town_longitude = TOWN_COORDINATES[town_name]
            st.session_state["map_grid_dropdown"] = nearest_grid(
                town_latitude, town_longitude, coords
            )

    if "map_town_search" not in st.session_state:
        st.session_state["map_town_search"] = ""
    map_grid_options = coords["GRID"].astype(str).tolist()
    if "map_grid_dropdown" not in st.session_state or st.session_state["map_grid_dropdown"] not in map_grid_options:
        st.session_state["map_grid_dropdown"] = map_grid_options[0]

    chosen_town = st.selectbox(
        "Find a town or city",
        [""] + list(TOWN_COORDINATES.keys()),
        key="map_town_search",
        on_change=sync_map_grid_from_town,
        help="Selecting a town automatically updates the nearest available rainfall grid.",
    )
    selected_map_grid = st.selectbox(
        "Selected rainfall grid",
        map_grid_options,
        key="map_grid_dropdown",
        help="You can also choose a grid manually. The yellow marker shows this grid.",
    )

    selected_point = map_data[map_data["GRID"] == selected_map_grid].iloc[0]
    town_latitude = town_longitude = None
    if chosen_town in TOWN_COORDINATES:
        town_latitude, town_longitude = TOWN_COORDINATES[chosen_town]

    selected_point = map_data[map_data["GRID"] == selected_map_grid].iloc[0]
    hover_fields = {
        "LATITUDE": ":.3f",
        "LONGITUDE": ":.3f",
        color_column: ":.1f",
    }
    # Geographic extent is based on the Tamil Nadu study region and includes
    # a small margin so northern/southern/western/eastern grid points remain visible.
    map_center = {"lat": 10.8, "lon": 78.4}
    tamil_nadu_bounds = {
        "west": 75.9, "east": 80.7,
        "south": 7.7, "north": 13.8,
    }

    # Plotly renamed its Mapbox Express API to scatter_map. Use the
    # modern API when available, retain compatibility with older builds,
    # and fall back to a geographic plot if neither map API is installed.
    if hasattr(px, "scatter_map") and hasattr(go, "Scattermap"):
        fig = px.scatter_map(
            map_data, lat="LATITUDE", lon="LONGITUDE", color=color_column,
            hover_name="GRID", hover_data=hover_fields,
            color_continuous_scale=["#dce8ef", "#69c5b4", "#087f83"],
            zoom=6.0, center=map_center, height=650,
            map_style="open-street-map",
        )
        fig.update_traces(marker={"size": 11, "opacity": 0.82})
        fig.add_trace(go.Scattermap(
            lat=[selected_point["LATITUDE"]], lon=[selected_point["LONGITUDE"]],
            mode="markers", marker={"size": 19, "color": "#f59e0b"},
            name="Selected rainfall grid", text=[f"Rainfall grid: {selected_map_grid}"],
            hoverinfo="text",
        ))
        if town_latitude is not None:
            fig.add_trace(go.Scattermap(
                lat=[town_latitude], lon=[town_longitude], mode="markers+text",
                marker={"size": 15, "color": "#2563eb", "symbol": "circle"},
                text=[chosen_town], textposition="top right", name="Selected town",
                hovertemplate=f"Town: {chosen_town}<extra></extra>",
            ))
        fig.update_layout(map={"bounds": tamil_nadu_bounds, "center": map_center, "zoom": 6.4})
    elif hasattr(px, "scatter_mapbox") and hasattr(go, "Scattermapbox"):
        fig = px.scatter_mapbox(
            map_data, lat="LATITUDE", lon="LONGITUDE", color=color_column,
            hover_name="GRID", hover_data=hover_fields,
            color_continuous_scale=["#dce8ef", "#69c5b4", "#087f83"],
            zoom=6.0, center=map_center, height=650,
        )
        fig.update_traces(marker={"size": 11, "opacity": 0.82})
        fig.add_trace(go.Scattermapbox(
            lat=[selected_point["LATITUDE"]], lon=[selected_point["LONGITUDE"]],
            mode="markers", marker={"size": 19, "color": "#f59e0b"},
            name="Selected rainfall grid", text=[f"Rainfall grid: {selected_map_grid}"],
            hoverinfo="text",
        ))
        if town_latitude is not None:
            fig.add_trace(go.Scattermapbox(
                lat=[town_latitude], lon=[town_longitude], mode="markers+text",
                marker={"size": 15, "color": "#2563eb"}, text=[chosen_town],
                textposition="top right", name="Selected town",
                hovertemplate=f"Town: {chosen_town}<extra></extra>",
            ))
        fig.update_layout(
            mapbox_style="open-street-map",
            mapbox={"bounds": tamil_nadu_bounds, "zoom": 6.4, "center": map_center},
        )
    else:
        # Compatibility fallback for older/minimal Plotly installations.
        fig = px.scatter_geo(
            map_data, lat="LATITUDE", lon="LONGITUDE", color=color_column,
            hover_name="GRID", hover_data=hover_fields,
            color_continuous_scale=["#dce8ef", "#69c5b4", "#087f83"],
            height=650,
        )
        fig.update_geos(
            lataxis_range=[7.5, 13.7], lonaxis_range=[76.0, 80.5],
            showcountries=True, showcoastlines=True, showland=True,
            landcolor="#f0f4f5", showocean=True, oceancolor="#e8f1f6",
            coastlinecolor="#91a5b3", bgcolor="rgba(0,0,0,0)",
        )
        fig.add_trace(go.Scattergeo(
            lat=[selected_point["LATITUDE"]], lon=[selected_point["LONGITUDE"]],
            mode="markers", marker={"size": 15, "color": "#f59e0b"},
            name="Selected rainfall grid", text=[f"Rainfall grid: {selected_map_grid}"],
            hoverinfo="text",
        ))
        if town_latitude is not None:
            fig.add_trace(go.Scattergeo(
                lat=[town_latitude], lon=[town_longitude], mode="markers+text",
                marker={"size": 12, "color": "#2563eb"}, text=[chosen_town],
                textposition="top right", name="Selected town",
                hovertemplate=f"Town: {chosen_town}<extra></extra>",
            ))
        st.info("Your Plotly installation does not include the street-map API, so the grid is shown on a Tamil Nadu-focused geographic view instead.")

    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 5, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
    )
    st.plotly_chart(fig, width="stretch", key="tn_rainfall_map")

    map_row = map_data[map_data["GRID"] == selected_map_grid].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Grid ID", selected_map_grid)
    m2.metric("Latitude", f"{map_row['LATITUDE']:.3f}° N")
    m3.metric("Longitude", f"{map_row['LONGITUDE']:.3f}° E")
    st.metric(color_column, f"{map_row[color_column]:.2f}%")
    if chosen_town in TOWN_COORDINATES:
        st.caption(
            f"{chosen_town} is shown at its approximate town reference coordinate (blue). "
            f"{selected_map_grid} is the selected dataset grid (yellow). The grid is the nearest available point, "
            "so it may not sit exactly on the town centre. Changing the town updates the grid automatically; "
            "changing the grid manually moves only the yellow marker."
        )
    else:
        st.caption("Choose a town to highlight its approximate location and automatically select the nearest available rainfall grid, or select a grid directly.")

    with st.expander("View all mapped grid locations"):
        st.dataframe(map_data.rename(columns={
            "GRID": "Grid ID",
            "LATITUDE": "Latitude",
            "LONGITUDE": "Longitude",
        }).sort_values("Grid ID"), width="stretch", hide_index=True)

# ----------------------------- Rainfall Explorer -----------------------------
elif page == "Rainfall Explorer":
    section("Location-level historical analysis",
            "Explore rainfall occurrence and, when the measurement dataset is available, rainfall amounts for an individual grid.")
    selected_grid = st.selectbox("Choose a grid", all_grids, key="explorer_grid")
    lat, lon = grid_coordinates(selected_grid)
    st.caption(f"Grid {selected_grid} · {lat:.3f}° N, {lon:.3f}° E")

    amount_data, amount_error = get_amount_data()
    if amount_data is not None:
        series = amount_data.loc[amount_data["GRID"].astype(str) == selected_grid].sort_values("DATE").copy()
        if series.empty:
            st.warning("No rainfall amount records found for this grid. Showing occurrence history instead.")
        else:
            a, b, c = st.columns(3)
            a.metric("Mean daily rainfall", f"{series['RAINFALL_MM'].mean():.2f} mm")
            b.metric("Maximum recorded", f"{series['RAINFALL_MM'].max():.2f} mm")
            c.metric("Wet-day frequency", f"{(series['RAINFALL_MM'] > 0).mean()*100:.1f}%")
            section(
                "Daily Rainfall Trend",
                "Historical daily rainfall measurements (mm) for the selected grid from 2000–2024.",
            )
            fig = px.line(series, x="DATE", y="RAINFALL_MM",
                          labels={"DATE": "Date", "RAINFALL_MM": "Rainfall (mm)"})
            fig.update_traces(line_color="#0b8f8c", line_width=2)
            fig.update_layout(height=350, margin=dict(l=5, r=5, t=15, b=5),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white")
            st.plotly_chart(fig, width="stretch")

            monthly = series.assign(MONTH=series["DATE"].dt.month).groupby("MONTH")["RAINFALL_MM"].mean().reindex(range(1, 13))
            monthly.index = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            section(
                "Monthly Rainfall Pattern",
                "Average rainfall (mm) across each calendar month, highlighting the seasonal distribution of rainfall.",
            )
            st.bar_chart(monthly, width="stretch")
    else:
        detail = f" Details: {amount_error}" if amount_error else ""
        st.info("Rainfall amount data is unavailable. The two rainfall-measurement charts require rainfall_data.csv or rainfall_prepared.csv. Historical DBN sequence records remain available below." + detail)

    occurrence = sequences[sequences["GRID"].astype(str) == selected_grid].copy()
    with st.expander("View prepared sequence records"):
        st.dataframe(
            occurrence[["DATE", "GRID", "CURRENT_RAIN_CATEGORY", "RECENT_TREND",
                        "SEASON", "NEXT_RAIN_CATEGORY"]],
            width="stretch", hide_index=True,
        )
    csv_data = occurrence.to_csv(index=False).encode("utf-8")
    st.download_button("Download this grid's prepared records", csv_data,
                       file_name=f"{selected_grid}_rainfall_sequences.csv",
                       mime="text/csv")

# ----------------------------- Seasonal Analysis -----------------------------
elif page == "Seasonal Analysis":
    section("Seasonal rainfall behaviour",
            "Compare rainy-day frequency across the four seasonal periods used during dataset preparation.")
    season_labels = sequences["SEASON"].map(SEASON_LABELS)
    summary = sequences.groupby(
        season_labels, observed=True
    )["RAIN_1"].agg(["mean", "size"])
    summary = summary.rename(
        columns={"mean": "Rain occurrence (%)", "size": "Sequences"}
    )
    summary["Rain occurrence (%)"] *= 100
    summary = summary.reindex(SEASON_ORDER)
    seasonal_chart_data = summary.rename_axis("SEASON").reset_index()
    fig = px.bar(seasonal_chart_data, x="SEASON", y="Rain occurrence (%)",
                 text_auto=".1f", color_discrete_sequence=["#0b8f8c"],
                 labels={"SEASON": "Season"})
    fig.update_layout(height=350, margin=dict(l=5, r=5, t=15, b=5),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(summary.round(2), width="stretch")
    yearly = sequences.groupby(
        [sequences["DATE"].dt.year, season_labels], observed=True
    )["RAIN_1"].mean().unstack() * 100
    yearly = yearly.reindex(columns=SEASON_ORDER)
    section("Seasonal occurrence over the years")
    st.line_chart(yearly)

    amount_data, amount_error = get_amount_data()
    if amount_data is not None:
        month_to_season = {
            1: "Winter", 2: "Winter",
            3: "Summer", 4: "Summer", 5: "Summer",
            6: "Southwest Monsoon", 7: "Southwest Monsoon",
            8: "Southwest Monsoon", 9: "Southwest Monsoon",
            10: "Northeast Monsoon", 11: "Northeast Monsoon",
            12: "Northeast Monsoon",
        }
        amount_seasons = amount_data["DATE"].dt.month.map(month_to_season).map(SEASON_LABELS)
        amount_summary = (
            amount_data["RAINFALL_MM"].groupby(amount_seasons, observed=True)
            .mean().reindex(SEASON_ORDER)
        )
        section("Average daily rainfall amount",
                "Calculated from the rainfall measurement dataset, not from binary DBN probabilities.")
        st.bar_chart(amount_summary.rename("Mean rainfall (mm)"))
    elif amount_error:
        st.info(f"Rainfall-amount seasonal summary is unavailable. Details: {amount_error}")

# ----------------------------- Model Evaluation -----------------------------
elif page == "Model Evaluation":
    section("Held-out model performance",
            "The binary DBN is evaluated on a chronological unseen test period. These are the saved results from the completed training run.")
    if not metrics:
        st.warning("dbn_binary_metrics.json was not found or could not be read.")
    else:
        result = metrics.get("dbn_test_metrics", {})
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{result.get('accuracy', 0)*100:.2f}%")
        b.metric("Balanced accuracy", f"{result.get('balanced_accuracy', 0)*100:.2f}%")
        c.metric("Macro precision", f"{result.get('macro_precision', 0):.4f}")
        d.metric("Macro F1", f"{result.get('macro_f1', 0):.4f}")

        baseline = metrics.get("majority_baseline_metrics", {})
        comparison = pd.DataFrame({
            "Metric": ["Accuracy (%)", "Balanced accuracy (%)", "Macro F1"],
            "DBN": [
                result.get("accuracy", 0) * 100,
                result.get("balanced_accuracy", 0) * 100,
                result.get("macro_f1", 0),
            ],
            "Majority baseline": [
                baseline.get("accuracy", 0) * 100,
                baseline.get("balanced_accuracy", 0) * 100,
                baseline.get("macro_f1", 0),
            ],
        })
        section("DBN compared with majority baseline")
        st.dataframe(comparison.round(4), width="stretch", hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(name="DBN", x=comparison["Metric"], y=comparison["DBN"], marker_color="#0b8f8c"))
        fig.add_trace(go.Bar(name="Majority baseline", x=comparison["Metric"], y=comparison["Majority baseline"], marker_color="#9aaabd"))
        fig.update_layout(barmode="group", height=350, margin=dict(l=5, r=5, t=20, b=5),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")

        class_rows = []
        for metric_name in ["class_precision", "class_recall", "class_f1"]:
            for class_name, value in result.get(metric_name, {}).items():
                class_rows.append({
                    "Class": class_name,
                    "Metric": metric_name.replace("class_", "").replace("_", " ").title(),
                    "Score": value,
                })
        if class_rows:
            class_frame = pd.DataFrame(class_rows)
            fig = px.bar(
                class_frame, x="Class", y="Score", color="Metric",
                barmode="group", text_auto=".3f",
                color_discrete_map={"Precision": "#0b8f8c", "Recall": "#3e7295", "F1": "#d69a3b"},
            )
            fig.update_layout(height=350, yaxis_range=[0, 1],
                              margin=dict(l=5, r=5, t=15, b=5),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white")
            st.plotly_chart(fig, width="stretch")

        confusion = result.get("confusion_matrix")
        if confusion:
            cm = np.asarray(confusion, dtype=int)
            fig = px.imshow(
                cm, text_auto=True,
                x=["Predicted No Rain", "Predicted Rain"],
                y=["Actual No Rain", "Actual Rain"],
                color_continuous_scale="Teal", aspect="auto",
            )
            fig.update_layout(height=360, margin=dict(l=5, r=5, t=20, b=5))
            st.plotly_chart(fig, width="stretch")

        st.caption(
            f"Training period ends: {metrics.get('training_period_end', 'Not recorded')} · "
            f"Validation ends: {metrics.get('validation_period_end', 'Not recorded')} · "
            f"Test period begins: {metrics.get('test_period_start', 'Not recorded')}"
        )
        dbn_accuracy = float(result.get("accuracy", 0)) * 100
        dbn_balanced = float(result.get("balanced_accuracy", 0)) * 100
        base_accuracy = float(baseline.get("accuracy", 0)) * 100
        base_balanced = float(baseline.get("balanced_accuracy", 0)) * 100
        rain_recall = float(result.get("class_recall", {}).get("Rain", 0)) * 100
        missed_rain = 100 - rain_recall
        accuracy_gain = dbn_accuracy - base_accuracy
        balanced_gain = dbn_balanced - base_balanced

        interpretation = (
            f'<div class="good-note"><b>Test-result interpretation:</b> '
            f'The DBN achieved {dbn_accuracy:.2f}% accuracy and {dbn_balanced:.2f}% '
            f'balanced accuracy. Compared with the majority-class baseline, this is '
            f'an improvement of {accuracy_gain:.2f} and {balanced_gain:.2f} '
            f'percentage points, respectively. For actual rainy observations, the '
            f'model correctly identified {rain_recall:.2f}% (Rain recall) and missed '
            f'{missed_rain:.2f}%. Therefore, the model performs better than the baseline '
            f'overall, but detecting rainy days remains an area for improvement.</div>'
        )
        st.markdown(interpretation, unsafe_allow_html=True)
        st.markdown("**What the metrics mean**")
        st.write(
            "- **Accuracy:** fraction of all test predictions that were correct.\n"
            "- **Balanced accuracy:** average recall across Rain and No Rain; useful when classes are imbalanced.\n"
            "- **Precision:** among predictions for a class, how many were correct.\n"
            "- **Recall:** among actual observations in a class, how many the model identified.\n"
            "- **F1-score:** harmonic balance between precision and recall.\n"
            "- **Confusion matrix:** counts correct and incorrect predictions for each actual class."
        )

# ----------------------------- Methodology -----------------------------
elif page == "Methodology":
    section("Research design",
            "A transparent description of the current binary rainfall-occurrence experiment.")
    st.markdown("""
    ### 1. Research objective
    Estimate whether rainfall will occur at a Tamil Nadu rainfall-grid location on the following day using a Dynamic Bayesian Network (DBN).

    ### 2. Study area and dataset
    - Study area: Tamil Nadu, India.
    - Historical study period: 2000–2024.
    - Spatial representation: coordinate-based rainfall grid locations.
    - The prepared sequence dataset contains daily observations for each grid.

    ### 3. Target definition
    - **0 — No Rain:** rainfall equals 0 mm.
    - **1 — Rain:** rainfall is greater than 0 mm.
    - Light and moderate-to-heavy rainfall observations are merged into the Rain class for this binary experiment.

    ### 4. DBN input variables
    - **Current-day rainfall state:** whether rain was recorded on the input day.
    - **Recent rainfall trend:** encoded recent rainfall behaviour.
    - **Current season:** Winter, Summer, Southwest Monsoon or Northeast Monsoon.

    ### 5. Temporal modelling
    The DBN represents relationships across consecutive time slices. The model estimates the next time-slice rainfall state from the evidence supplied for the current time slice.

    ### 6. Training and evaluation
    Data are split chronologically into training, validation and held-out test periods. Chronological splitting helps ensure that later observations are not used to train a model evaluated on earlier observations. The exact split dates are displayed in the Model Evaluation section.

    ### 7. Prediction output
    The inference page displays two model probabilities:
    - Probability of No Rain.
    - Probability of Rain.

    The class with the larger probability is shown as the most likely outcome. These are model-estimated probabilities and are not guaranteed to be calibrated.

    ### 8. Scope and limitations
    - The binary model predicts rainfall occurrence only.
    - It does not estimate rainfall amount in millimetres or rainfall intensity.
    - It does not predict flooding or severe-weather risk.
    - The historical dataset ends in 2024; this application does not provide a live 2026 weather forecast.
    - Grid points are coordinate-based cells and should not be interpreted as exact town-centre locations.
    - In the held-out test results, Rain recall indicates the share of actual rainy observations correctly identified; the remaining share represents missed rainy observations.
    """)
    st.markdown("### Model files")
    st.code(
        "dbn_sequences.csv.gz\n"
        "rainfall_dbn_binary_model.pkl\n"
        "dbn_binary_metrics.json\n"
        "rainfall_prepared.csv or rainfall_data.csv  (optional for rainfall amount charts)",
        language="text",
    )
    if amount_path is None:
        st.caption("Optional rainfall-amount dataset was not found; DBN occurrence analysis remains available.")

# ----------------------------- Footer -----------------------------
st.markdown("---")
st.caption(
    "TAMIL NADU | RAINFALL ANALYTICS · Dynamic Bayesian Network research interface · "
    "Historical data: 2000–2024"
)
