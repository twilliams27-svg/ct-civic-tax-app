import os
from pathlib import Path
import folium
import geopandas as gpd
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(
    page_title="CT Civic Tax Access Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
FEATURE_MATRIX_PATH = BASE_DIR / "data" / "processed" / "02_feature_matrix.csv"
LOCAL_GEOJSON_PATH = BASE_DIR / "data" / "raw" / "ct_zctas.geojson"
REMOTE_GEOJSON_URL = (
    "https://raw.githubusercontent.com/OpenDataDE/State-zip-code-GeoJSON/master/"
    "ct_connecticut_zip_codes_geo.min.json"
)

def get_optional_carto_key() -> str:
    key = os.getenv("CARTO_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("CARTO_API_KEY", "")).strip()
        except Exception:
            key = ""
    return key

@st.cache_data
def load_data():
    if not FEATURE_MATRIX_PATH.exists():
        st.error(f"Missing feature dataset at: {FEATURE_MATRIX_PATH}")
        st.stop()

    df = pd.read_csv(FEATURE_MATRIX_PATH)
    df["zip_code"] = df["zip_code"].astype(str).str.strip().str.zfill(5)

    for col in ["total_returns", "eitc_returns", "paid_prep_returns", "capital_leakage_dollars"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if not LOCAL_GEOJSON_PATH.exists():
        LOCAL_GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            res = requests.get(REMOTE_GEOJSON_URL, timeout=30)
            if res.status_code == 200:
                with open(LOCAL_GEOJSON_PATH, "wb") as f:
                    f.write(res.content)
            else:
                st.error("Failed to retrieve boundary map file from remote endpoint.")
                st.stop()
        except Exception as e:
            st.error(f"Failed to fetch GeoJSON geometry: {e}")
            st.stop()

    gdf_ct = gpd.read_file(LOCAL_GEOJSON_PATH)
    zip_col_candidates = ["ZCTA5CE10", "ZCTA5CE20", "ZIP", "zip", "ZCTA", "ZCTA5"]
    matched_col = next((c for c in zip_col_candidates if c in gdf_ct.columns), None)
    if matched_col:
        gdf_ct = gdf_ct.rename(columns={matched_col: "zip_code"})
    else:
        non_geom = [c for c in gdf_ct.columns if c != "geometry"][0]
        gdf_ct = gdf_ct.rename(columns={non_geom: "zip_code"})

    gdf_ct["zip_code"] = gdf_ct["zip_code"].astype(str).str.strip().str.zfill(5)

    if gdf_ct.crs is None:
        gdf_ct = gdf_ct.set_crs("EPSG:4326")

    gdf_merged = gdf_ct.merge(df, on="zip_code", how="inner").to_crs("EPSG:4326")
    matched_zips = set(gdf_merged["zip_code"].unique())
    unmatched_count = int((~df["zip_code"].isin(matched_zips)).sum())

    return gdf_merged, df, len(matched_zips), unmatched_count

gdf, df_raw, matched_zip_count, unmatched_zip_count = load_data()

tax_year_val = (
    int(df_raw["irs_tax_year"].dropna().iloc[0])
    if "irs_tax_year" in df_raw.columns and df_raw["irs_tax_year"].notna().any()
    else 2021
)

st.sidebar.title("Civic Tax Access")
st.sidebar.markdown("**Connecticut Community Tax Access Explorer**")

zip_options = ["All Connecticut ZCTAs"] + sorted(gdf["zip_code"].unique().tolist())
selected_zip = st.sidebar.selectbox("Select ZIP Code / ZCTA:", zip_options)

st.sidebar.divider()
st.sidebar.markdown("### Scenario & Source Info")
st.sidebar.info(
    "**Assumed Prep Fee:** $250/est. paid EITC return\n\n"
    "**Spotlight Example:** 06608 (Bridgeport, CT)\n\n"
    f"**Sources:** IRS SOI ({tax_year_val}) & Census ACS 5 Yr\n\n"
    f"**Boundary Match:** {matched_zip_count} matched / {unmatched_zip_count} unmatched"
)

st.title("Connecticut Civic Tax Access & EITC Expense Explorer")
st.markdown(
    "Exploratory mapping of EITC utilization, paid tax preparer reliance, and "
    "modeled potential commercial tax preparation expenditures across Connecticut."
)

with st.expander("Methodology, Assumptions & Limitations"):
    st.markdown(
        f"""
* **Data Sources & Units:** Combines IRS Statistics of Income (SOI) ZIP code return aggregates (Tax Year {tax_year_val}) and U.S. Census Bureau American Community Survey (ACS) 5 year estimates by ZIP Code Tabulation Area (ZCTA).
* **Weighted Statewide Shares:** Statewide EITC and paid preparer shares are computed from summed return counts (sum(EITC returns) / sum(total returns) and sum(paid preparer returns) / sum(total returns)), weighting larger filing areas proportionally.
* **Modeled Expenditure Assumption:** IRS ZIP tables report EITC filers and paid preparer filers separately instead of cross tabulating paid preparation specifically among EITC claimants. Modeled expenditure multiplies EITC returns by the area's overall paid preparer share and a **$250** fee scenario. It is a scenario estimate, not observed spending.
* **ZIP vs. ZCTA Approximation:** IRS ZIP codes (delivery/PO box/unique codes) and Census ZCTAs (areal tabulations) are closely related but not identical. 5 digit matching is approximate ({matched_zip_count} matched on the map; {unmatched_zip_count} unmatched).
* **Associational Scope & Unmeasured Factors:** Regression and geographic patterns show statistical associations instead of causation. This dataset unfortunately does not measure actual VITA/free tax prep clinic capacity, local fee schedules, or individual filer behavior.
        """
    )

if selected_zip != "All Connecticut ZCTAs":
    target_rows = gdf[gdf["zip_code"] == selected_zip]
    if not target_rows.empty:
        r = target_rows.iloc[0]
        st.subheader(f"Area Snapshot: {selected_zip}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Returns", f"{int(r['total_returns']):,}")
        m2.metric("EITC Return Share", f"{r['eitc_rate_pct']:.1f}%")
        m3.metric("Paid Preparer Share", f"{r['paid_prep_rate_pct']:.1f}%")
        m4.metric(
            "Modeled Potential Expenditure ($250)",
            f"${r['capital_leakage_dollars']:,.0f}",
        )
else:
    st.subheader("Statewide Summary (Weighted by Return Volume)")
    total_state_returns = float(df_raw["total_returns"].sum())
    total_state_eitc = float(df_raw["eitc_returns"].sum())
    total_state_paid_prep = float(df_raw["paid_prep_returns"].sum())
    total_state_modeled_exp = float(df_raw["capital_leakage_dollars"].sum())

    weighted_eitc_share = (
        (total_state_eitc / total_state_returns) * 100.0 if total_state_returns > 0 else 0.0
    )
    weighted_prep_share = (
        (total_state_paid_prep / total_state_returns) * 100.0 if total_state_returns > 0 else 0.0
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Returns", f"{int(total_state_returns):,}")
    m2.metric("Statewide EITC Return Share", f"{weighted_eitc_share:.1f}%")
    m3.metric("Statewide Paid Preparer Share", f"{weighted_prep_share:.1f}%")
    m4.metric(
        "Modeled Statewide Expenditure ($250)",
        f"${total_state_modeled_exp:,.0f}",
    )
    st.caption(
        "Modeled expenditure assumes EITC claimants use paid preparers at each area's overall "
        "paid preparer share and a $250 per return fee; it represents modeled potential spending, not observed receipts."
    )

st.divider()
st.subheader("Modeled Potential Tax Preparation Expenditure ($250 Fee Scenario)")

map_center = [41.6032, -72.6877]
zoom = 9

if selected_zip != "All Connecticut ZCTAs":
    sel_gdf = gdf[gdf["zip_code"] == selected_zip]
    if not sel_gdf.empty:
        # Project to NAD83 / Conus Albers (EPSG:5070) for planar centroid calculation before WGS84
        pt = sel_gdf.to_crs("EPSG:5070").geometry.centroid.to_crs("EPSG:4326").iloc[0]
        map_center = [float(pt.y), float(pt.x)]
        zoom = 12

carto_key = get_optional_carto_key()
if carto_key:
    m = folium.Map(
        location=map_center,
        zoom_start=zoom,
        tiles=f"https://basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}@2x.png?key={carto_key}",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
    )
else:
    m = folium.Map(
        location=map_center,
        zoom_start=zoom,
        tiles="OpenStreetMap",
    )

folium.Choropleth(
    geo_data=gdf,
    name="Modeled Expenditure ($250)",
    data=gdf,
    columns=["zip_code", "capital_leakage_dollars"],
    key_on="feature.properties.zip_code",
    fill_color="YlOrRd",
    fill_opacity=0.75,
    line_opacity=0.3,
    legend_name="Modeled Potential Expenditure ($250 Scenario)",
    highlight=True,
).add_to(m)

tooltip = folium.GeoJsonTooltip(
    fields=[
        "zip_code",
        "total_returns",
        "eitc_rate_pct",
        "paid_prep_rate_pct",
        "capital_leakage_dollars",
    ],
    aliases=[
        "ZIP/ZCTA:",
        "Total Returns:",
        "EITC Share (%):",
        "Paid Prep Share (%):",
        "Modeled Exp. ($250):",
    ],
    localize=True,
    sticky=False,
)

folium.GeoJson(
    gdf,
    style_function=lambda x: {
        "fillColor": "#00000000",
        "color": "#333333",
        "weight": 0.5,
    },
    tooltip=tooltip,
).add_to(m)

if selected_zip != "All Connecticut ZCTAs":
    sel_gdf = gdf[gdf["zip_code"] == selected_zip]
    if not sel_gdf.empty:
        folium.GeoJson(
            sel_gdf,
            style_function=lambda x: {
                "fillColor": "#00FFFF",
                "color": "#0000FF",
                "weight": 3,
                "fillOpacity": 0.4,
            },
        ).add_to(m)

st_folium(m, width="100%", height=580, returned_objects=[])