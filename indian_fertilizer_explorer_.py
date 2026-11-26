import inspect
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Indian Fertilizer Explorer", layout="wide")

st.title("📊 Indian Fertilizer Explorer")
st.markdown("### Created by Mayank Dwivedi And Om Singh")

# --------------------------------
# EMBEDDED NPK DENSITY DATASET (kg/km²)
# --------------------------------
NPK_RAW_CSV = """State,Area,N_t,P_t,K_t,N,P,K,Total,N_high,P_high,K_high,High_count
Punjab,50362,1631.06,356.27,54.76,32386.72014614193,7074.182915690401,1087.327747110917,40548.23080894325,True,True,False,2
Haryana,44212,1151.4,286.76,39.43,26042.70333846015,6486.021894508278,891.8393196417262,33420.56455261015,True,True,False,2
Uttar Pradesh,240928,4151.08,1229.97,182.76,17229.54575640855,5105.135144109444,758.5668747509629,23093.247775268956,True,True,False,2
West Bengal,88752,949.95,515.84,354.36,10703.42076798269,5812.15071209663,3992.69875608437,20508.27023616369,True,True,True,3
Bihar,94163,1385.77,416.42,125.51,14716.71463313616,4422.331489013732,1332.901458109873,20471.947580259766,True,True,True,3
Telangana,112077,1287.07,489.7,102.26,11483.80131516725,4369.317522774521,912.4084334876915,16765.527271429462,True,True,False,2
Karnataka,191791,1352.53,690.33,228.17,7052.1035919308,3599.386832541673,1189.680433388428,11841.170857860901,True,True,True,3
Andhra Pradesh,160205,1102.36,571.32,180.52,6880.933803564183,3566.180830810524,1126.806279454449,11573.920913829157,False,False,True,1
Maharashtra,307713,1798.09,1048.39,427.7,5843.399531381515,3407.038376669169,1389.931527104802,10640.369435155486,False,False,True,1
Madhya Pradesh,308252,2118.56,946.54,138.22,6872.818343433295,3070.669452266327,448.3993615613199,10391.887157260942,False,False,False,0
Gujarat,196024,1362.93,422.22,92.65,6952.873117577439,2153.919928172061,472.6462065869486,9579.43925233645,False,False,False,0
Tamil Nadu,130058,709.61,284.93,144.52,5456.104199664765,2190.791800581279,1111.196543080779,8758.092543326822,False,False,True,1
Chhattisgarh,135192,577.42,264.96,51.67,4271.11071661045,1959.879282797798,382.1971714302621,6613.18717083851,False,False,False,0
Rajasthan,342239,1378.72,453.43,30.19,4028.529770131399,1324.892838045927,88.2132077291016,5441.6358159064275,False,False,False,0
Kerala,38863,79.02,34.2,58.17,2033.296451637805,880.0144095926717,1496.796438772097,4410.1073000025735,False,False,True,1
Odisha,155707,426.31,199.35,51.29,2737.89874572113,1280.289261240664,329.4007334288118,4347.588740390606,False,False,False,0
Assam,78438,207.42,55.84,36.33,2644.381549759045,711.8998444631428,463.1683622733879,3819.449756495576,False,False,False,0
Jharkhand,79716,200.68,58.95,5.38,2517.436900998545,739.5002258015957,67.48958803753324,3324.426714837674,False,False,False,0
Uttarakhand,53483,115.93,26.84,5.22,2167.60465942449,501.8417067105435,97.60110689377933,2767.0474730288124,False,False,False,0
Tripura,10486,8.56,4.52,2.75,816.3265306122449,431.0509250429143,262.254434484074,1509.6318901392333,False,False,False,0
Himachal Pradesh,55673,34.78,10.87,6.91,624.7193433082464,195.2472473191673,124.1176153611266,944.0842059885402,False,False,False,0
Goa,3702,1.17,0.6,0.67,316.0453808752026,162.0745542949757,180.9832522960562,659.1031874662345,False,False,False,0
Manipur,22327,6.78,2.41,0.97,303.6682044161777,107.9410579119452,43.44515608904018,455.0544184171631,False,False,False,0
Mizoram,21081,9.41,0.13,0.02,446.3735116929937,6.166690384706608,0.9487215976471705,453.4889236753475,False,False,False,0
Meghalaya,22429,1.73,0.41,0.0,77.13228409648224,18.27990547951313,0.0,95.41218957599537,False,False,False,0
Nagaland,16579,0.61,0.04,0.01,36.79353398878099,2.412690753362688,0.603172688340672,39.80939743048435,False,False,False,0
Arunachal Pradesh,83743,0.61,0.07,0.11,7.284190917449816,0.8358907610188314,1.313542624458164,9.43362430292681,False,False,False,0"""

@st.cache_data
def load_npk_dataset():
    return pd.read_csv(io.StringIO(NPK_RAW_CSV))

# ---------------------------------------------------------------------
# INDIA STATE GPS COORDINATES (LAT / LON)
# ---------------------------------------------------------------------
STATE_COORDINATES = {
    "Punjab": (31.1471, 75.3412),
    "Haryana": (29.0588, 76.0856),
    "Uttar Pradesh": (26.8467, 80.9462),
    "West Bengal": (22.9868, 87.8550),
    "Bihar": (25.0961, 85.3131),
    "Telangana": (18.1124, 79.0193),
    "Karnataka": (15.3173, 75.7139),
    "Andhra Pradesh": (15.9129, 79.7400),
    "Maharashtra": (19.7515, 75.7139),
    "Madhya Pradesh": (22.9734, 78.6569),
    "Gujarat": (22.2587, 71.1924),
    "Tamil Nadu": (11.1271, 78.6569),
    "Chhattisgarh": (21.2787, 81.8661),
    "Rajasthan": (27.0238, 74.2179),
    "Kerala": (10.8505, 76.2711),
    "Odisha": (20.9517, 85.0985),
    "Assam": (26.2006, 92.9376),
    "Jharkhand": (23.6102, 85.2799),
    "Uttarakhand": (30.0668, 79.0193),
    "Tripura": (23.9408, 91.9882),
    "Himachal Pradesh": (31.1048, 77.1734),
    "Goa": (15.2993, 74.1240),
    "Manipur": (24.6637, 93.9063),
    "Mizoram": (23.1645, 92.9376),
    "Meghalaya": (25.4670, 91.3662),
    "Nagaland": (26.1584, 94.5624),
    "Arunachal Pradesh": (28.2180, 94.7278),
}

# --------------------------------
# DATASET FILE PATH
# --------------------------------

file_path = r"C:\Users\Om Singh Chhari\Downloads\Fertilizer_Yield_Health_Datasets final.xlsx"

if not os.path.exists(file_path):
    _here = Path(__file__).resolve().parent
    for _name in ["Fertilizer_Yield_Health_Datasets final.xlsx", "Fertilizer_Yield_Health_Datasets.xlsx"]:
        if (_here / _name).exists():
            file_path = str(_here / _name)
            break

# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_data(path):
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    elif path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    else:
        raise ValueError("Only CSV and Excel files are supported.")


@st.cache_data
def load_all(path):
    if not os.path.exists(path) or not path.lower().endswith((".xlsx", ".xls")):
        return {}
    sheets = pd.read_excel(path, sheet_name=None)
    for name in sheets:
        sheets[name].columns = [str(c).strip() for c in sheets[name].columns]
    return sheets


try:
    df = load_data(file_path)
    if df.empty:
        st.error("Dataset is empty.")
        st.stop()
    if len(df.columns) == 0:
        st.error("No columns found.")
        st.stop()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

st.sidebar.success("Dataset Loaded Successfully!")

# =====================================================================
# STYLING & HELPERS
# =====================================================================
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
_NEW_CHART_API = "width" in inspect.signature(st.plotly_chart).parameters
_NEW_TABLE_API = "width" in inspect.signature(st.dataframe).parameters


def show_chart(fig):
    if _NEW_CHART_API:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def show_table(table):
    if _NEW_TABLE_API:
        st.dataframe(table, width="stretch")
    else:
        st.dataframe(table, use_container_width=True)


def style_fig(fig, height=460):
    fig.update_layout(
        template="plotly_white", height=height, colorway=PALETTE,
        font=dict(size=13), margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor="#e8ebf0", zeroline=False)
    fig.update_yaxes(gridcolor="#e8ebf0", zeroline=False)
    return fig


def strength(r):
    a = abs(r)
    return "very weak" if a < 0.2 else "weak" if a < 0.4 else "moderate" if a < 0.6 else "strong" if a < 0.8 else "very strong"


def describe_r(r, n):
    direction = "positive" if r > 0 else "negative"
    return f"r = {r:.2f} across {n} states: a {strength(r)} {direction} link."


def get_tables(needed):
    tables = load_all(file_path)
    missing = [s for s in needed if s not in tables]
    if missing:
        st.warning("This section needs these sheets in the Excel file: " + ", ".join(missing))
        return None
    return tables


def yield_table(t, year):
    y = t["Foodgrain_Yield_By_Year"]
    y = y[y["Year"] == year][["State", "Yield_kg_ha"]]
    if year == "2024-25" and "Extra_Yield_2024_25" in t:
        extra = t["Extra_Yield_2024_25"].rename(columns={"Yield_kg_ha_2024_25": "Yield_kg_ha"})
        y = pd.concat([y, extra[~extra["State"].isin(y["State"])]])
    return y.dropna()


def build_area_table(t):
    cons = t["State_Consumption_2022_23"]
    per_ha = t["Fertilizer_Per_Hectare"]
    j = cons.merge(per_ha, on="State")
    j = j[(j["Urea_kg_ha_2022_23"] > 0) & (j["Urea_LMT"] > 0)].copy()
    j["Area_Mha"] = j["Urea_LMT"] * 100 / j["Urea_kg_ha_2022_23"]
    j["Urea_DAP_kg_ha"] = j["UreaPlusDAP_kg_ha_2022_23"]
    return j


def scatter_with_fit(d, x, y, xlabel, ylabel, title, size=None, hline=None, hline_text=""):
    fig = px.scatter(d, x=x, y=y, text="State", size=size, size_max=40, hover_name="State",
                     labels={x: xlabel, y: ylabel}, title=title, color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(textposition="top center", marker=dict(line=dict(width=2, color="white")))
    if size is None:
        fig.update_traces(marker=dict(size=12, line=dict(width=2, color="white")))
    r = None
    pair = d[[x, y]].dropna()
    if len(pair) >= 3 and pair[x].nunique() > 1 and pair[y].nunique() > 1:
        slope, icpt = np.polyfit(pair[x], pair[y], 1)
        xs = np.array([pair[x].min(), pair[x].max()])
        fig.add_trace(go.Scatter(x=xs, y=icpt + slope * xs, mode="lines", name="Straight-line fit",
                                 line=dict(color="#6b7686", dash="dash", width=2), hoverinfo="skip"))
        r = float(pair[x].corr(pair[y]))
    if hline is not None:
        fig.add_hline(y=hline, line_dash="dot", line_color="#e34948", annotation_text=hline_text)
    fig.update_layout(showlegend=False)
    return style_fig(fig), r


# ---------------------------------------------------------------------
# PAGE 1: AREA & FERTILIZER
# ---------------------------------------------------------------------
def page_area():
    st.header("🌾 Land vs Fertilizer: Who Farms More, Who Uses More?")
    st.write("How much land each state farms, and how that compares with how much fertilizer it uses in total and per hectare.")
    t = get_tables(["State_Consumption_2022_23", "Fertilizer_Per_Hectare"])
    if t is None:
        return
    area = build_area_table(t)
    hide_small = st.checkbox("Hide very small states and territories (under 1 million hectares)", value=True)
    view = area[area["Area_Mha"] >= 1] if hide_small else area

    c1, c2, c3 = st.columns(3)
    c1.metric("States shown", len(view))
    big = view.loc[view["Area_Mha"].idxmax()]
    c2.metric("Largest area", big["State"], f"{big['Area_Mha']:.1f} million ha", delta_color="off")
    hi = view.loc[view["Urea_DAP_kg_ha"].idxmax()]
    c3.metric("Most fertilizer per hectare", hi["State"], f"{hi['Urea_DAP_kg_ha']:.0f} kg/ha (urea + DAP)", delta_color="off")

    tab1, tab2, tab3 = st.tabs(["Area used", "Area vs total fertilizer", "Area vs fertilizer per hectare"])

    with tab1:
        d = view.sort_values("Area_Mha")
        fig = px.bar(d, x="Area_Mha", y="State", orientation="h", text=d["Area_Mha"].round(1),
                     labels={"Area_Mha": "Cropped area (million hectares)", "State": ""},
                     title="Cropped area by state", color_discrete_sequence=[PALETTE[0]])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig, max(380, 30 * len(d) + 120)))

    with tab2:
        fig, r = scatter_with_fit(view, "Area_Mha", "Total_LMT", "Cropped area (million hectares)",
                                  "Total fertilizer used, 2022-23 (lakh tonnes)",
                                  "Cropped area vs Total fertilizer", size="Urea_DAP_kg_ha")
        show_chart(fig)
        if r is not None:
            st.info(describe_r(r, len(view)) + " States with more land use more fertilizer in total.")

    with tab3:
        fig, r = scatter_with_fit(view, "Area_Mha", "Urea_DAP_kg_ha", "Cropped area (million hectares)",
                                  "Urea + DAP per hectare, 2022-23 (kg/ha)",
                                  "Do bigger states put more fertilizer on each hectare?")
        show_chart(fig)
        if r is not None:
            top3 = view.nlargest(3, "Urea_DAP_kg_ha")
            names = ", ".join(f"{a} ({b:.1f} million ha)" for a, b in zip(top3["State"], top3["Area_Mha"]))
            st.info(describe_r(r, len(view)) + f" The three states with the highest kg/ha use are {names}.")


# ---------------------------------------------------------------------
# PAGE 2: FERTILIZER & YIELD
# ---------------------------------------------------------------------
def page_yield():
    st.header("📈 Does More Fertilizer Mean More Grain?")
    st.write("How the amount of fertilizer relates to how much grain each hectare produces.")
    t = get_tables(["Fertilizer_Per_Hectare", "Foodgrain_Yield_By_Year", "Correlation_By_State", "State_Consumption_2022_23"])
    if t is None:
        return
    per_ha = t["Fertilizer_Per_Hectare"]
    per_ha = per_ha[~per_ha["State"].str.upper().eq("ALL INDIA")]

    tab1, tab2, tab3 = st.tabs(["States compared", "Yield per kg of fertilizer", "Link in each state"])

    with tab1:
        choice = st.radio("Compare", ["NPK per hectare (2024-25) with yield (2024-25)",
                                      "Urea + DAP per hectare (2022-23) with yield (2022-23)"])
        by_area = st.checkbox("Size the dots by cropped area", value=False)
        if choice.startswith("NPK"):
            x, xl, year = "NPK_kg_ha_2024_25", "NPK applied, 2024-25 (kg/ha)", "2024-25"
        else:
            x, xl, year = "UreaPlusDAP_kg_ha_2022_23", "Urea + DAP applied, 2022-23 (kg/ha)", "2022-23"
        d = per_ha[["State", x]].merge(yield_table(t, year), on="State")
        d = d[d[x] > 0]
        size = None
        if by_area:
            d = d.merge(build_area_table(t)[["State", "Area_Mha"]], on="State")
            size = "Area_Mha"
        fig, r = scatter_with_fit(d, x, "Yield_kg_ha", xl, f"Foodgrain yield, {year} (kg/ha)",
                                  "Fertilizer per hectare and foodgrain yield", size=size)
        show_chart(fig)
        if r is not None:
            st.info(describe_r(r, len(d)) + " States that apply more fertilizer per hectare tend to harvest more per hectare.")

    with tab2:
        d = per_ha[["State", "NPK_kg_ha_2024_25"]].merge(yield_table(t, "2024-25"), on="State")
        d = d[d["NPK_kg_ha_2024_25"] > 0].copy()
        d["Grain_per_kg"] = d["Yield_kg_ha"] / d["NPK_kg_ha_2024_25"]
        d = d.sort_values("Grain_per_kg")
        fig = px.bar(d, x="Grain_per_kg", y="State", orientation="h", text=d["Grain_per_kg"].round(1),
                     labels={"Grain_per_kg": "kg of foodgrain per kg of NPK applied (2024-25)", "State": ""},
                     title="Foodgrain harvested for each kg of nutrient applied", color_discrete_sequence=[PALETTE[2]])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig, max(380, 30 * len(d) + 120)))

    with tab3:
        c = t["Correlation_By_State"].dropna(subset=["Correlation_r"]).sort_values("Correlation_r")
        c = c.assign(Direction=np.where(c["Correlation_r"] >= 0, "Rises together", "Moves opposite"))
        fig = px.bar(c, x="Correlation_r", y="State", orientation="h", color="Direction", text=c["Correlation_r"].round(2),
                     hover_data=["Reading", "Paired_years"],
                     color_discrete_map={"Rises together": PALETTE[0], "Moves opposite": PALETTE[7]},
                     labels={"Correlation_r": "Correlation between fertilizer use and yield", "State": ""},
                     title="Does yield follow fertilizer use in each state?")
        fig.update_xaxes(range=[-1, 1])
        fig.update_traces(textposition="outside", cliponaxis=False)
        show_chart(style_fig(fig, max(420, 28 * len(c) + 140)))


# ---------------------------------------------------------------------
# PAGE 3: CROP QUALITY & HEALTH
# ---------------------------------------------------------------------
def page_quality():
    st.header("🩺 Food Quality & Health: What Heavy Fertilizer Use Means for Soil, Grain and Water")
    st.write("How heavy or unbalanced fertilizer use lines up with grain quality, soil health and groundwater.")
    t = get_tables(["Grain_Soil_Quality", "NPK_Ratio_Imbalance", "Groundwater_Nitrate", "Fertilizer_Per_Hectare",
                    "State_Consumption_2022_23"])
    if t is None:
        return
    per_ha = t["Fertilizer_Per_Hectare"]
    per_ha = per_ha[~per_ha["State"].str.upper().eq("ALL INDIA")]

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Grain and soil quality",
        "Nutrient imbalance",
        "Groundwater nitrate",
        "NPK share & concentration (pie)",
        "Cancer & Health Studies (Govt / WHO)"
    ])

    with tab1:
        g = t["Grain_Soil_Quality"].dropna(subset=["Change_pct"]).sort_values("Change_pct")
        fig = px.bar(g, x="Change_pct", y="Parameter", orientation="h", text=g["Change_pct"].round(1),
                     hover_data=["Baseline_1960s", "Modern_overfertilized"],
                     labels={"Change_pct": "Change since the 1960s (%)", "Parameter": ""},
                     title="Grain and soil quality: over-fertilized fields today vs the 1960s",
                     color_discrete_sequence=[PALETTE[7]])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig, 400))
        show_table(t["Grain_Soil_Quality"][["Parameter", "Baseline_1960s", "Modern_overfertilized", "Change_pct", "Human_consequence"]])

    with tab2:
        r_ = t["NPK_Ratio_Imbalance"]
        r_ = r_[~r_["State"].str.contains("India|Ideal", case=False)]
        d = r_.merge(per_ha[["State", "NPK_kg_ha_2024_25"]], on="State")
        d = d[d["NPK_kg_ha_2024_25"] > 0]
        fig, r = scatter_with_fit(d, "NPK_kg_ha_2024_25", "N", "NPK applied, 2024-25 (kg/ha)",
                                  "Nitrogen parts per 1 part potassium",
                                  "Amount of fertilizer and balance of nutrients", hline=4, hline_text="Ideal ratio (about 4)")
        show_chart(fig)

    with tab3:
        gw = t["Groundwater_Nitrate"]
        d = gw[["State", "Pct_samples_above_45mgL"]].merge(per_ha[["State", "UreaPlusDAP_kg_ha_2022_23"]], on="State")
        d = d.merge(build_area_table(t)[["State", "Area_Mha"]], on="State", how="left")
        choice = st.radio("Compare unsafe groundwater with", ["Urea + DAP per hectare", "Cropped area"], horizontal=True)
        x = "UreaPlusDAP_kg_ha_2022_23" if choice.startswith("Urea") else "Area_Mha"
        xl = "Urea + DAP applied, 2022-23 (kg/ha)" if choice.startswith("Urea") else "Cropped area (million hectares)"
        d = d.dropna(subset=[x])
        fig, r = scatter_with_fit(d, x, "Pct_samples_above_45mgL", xl, "Groundwater samples above 45 mg/L nitrate (%)",
                                  "Fertilizer, land and unsafe groundwater")
        show_chart(fig)

    with tab4:
        st.subheader("National Fertilizer Share & Top State Concentration")
        st.write("How national fertilizer use is split between nutrients (N, P, K) and how heavily application intensity is concentrated in the top 5 states.")

        npk_d = load_npk_dataset()
        k_t = float(npk_d["K_t"].sum())
        p_t = float(npk_d["P_t"].sum())
        n_t = float(npk_d["N_t"].sum())

        col1, col2 = st.columns(2)

        with col1:
            df_nutrients = pd.DataFrame({
                "Nutrient": ["K (Potassium)", "P (Phosphorus)", "N (Nitrogen)"],
                "Tonnes": [k_t, p_t, n_t]
            })
            fig_left = px.pie(
                df_nutrients,
                names="Nutrient",
                values="Tonnes",
                title="All-India share of N, P, K<br><sup>(by tonnes, 27 states, 2024-25)</sup>",
                color="Nutrient",
                color_discrete_map={
                    "K (Potassium)": "#1b9e77",
                    "P (Phosphorus)": "#7570b3",
                    "N (Nitrogen)": "#d95f02"
                }
            )
            fig_left.update_traces(
                textposition="outside",
                textinfo="label+percent",
                sort=False,
                direction="clockwise",
                rotation=90
            )
            fig_left.update_layout(
                showlegend=False,
                title=dict(x=0.5, font=dict(size=15)),
                margin=dict(l=20, r=20, t=80, b=20),
                height=480
            )
            show_chart(fig_left)
            st.info("💡 **Extreme Nitrogen Dominance:** Nitrogen constitutes **67.3%** of all fertilizer nutrients used in India, while potassium is only **7.1%**. This severe skew away from the balanced ratio (4:2:1) is the core driver of groundwater nitrate contamination.")

        with col2:
            ranked = npk_d.sort_values("Total", ascending=False)
            top5 = ranked.head(5)[["State", "Total"]].copy()
            other_val = ranked.iloc[5:]["Total"].sum()
            other_row = pd.DataFrame([{"State": "Other 22 states", "Total": other_val}])
            pie_states = pd.concat([top5, other_row], ignore_index=True)

            state_colors = {
                top5.iloc[0]["State"]: "#b30000",
                top5.iloc[1]["State"]: "#f03b20",
                top5.iloc[2]["State"]: "#fd8d3c",
                top5.iloc[3]["State"]: "#feb24c",
                top5.iloc[4]["State"]: "#fed976",
                "Other 22 states": "#cccccc"
            }

            fig_right = px.pie(
                pie_states,
                names="State",
                values="Total",
                title="Top 5 states' share in total NPK intensity<br><sup>(sum of kg per km²)</sup>",
                color="State",
                color_discrete_map=state_colors
            )
            fig_right.update_traces(
                textposition="outside",
                textinfo="label+percent",
                sort=False,
                direction="clockwise",
                rotation=90
            )
            fig_right.update_layout(
                showlegend=False,
                title=dict(x=0.5, font=dict(size=15)),
                margin=dict(l=20, r=20, t=80, b=20),
                height=480
            )
            show_chart(fig_right)
            st.info("💡 **Geographic Concentration:** Just 5 states (**Punjab 16.1%, Haryana 13.2%, UP 9.1%, West Bengal 8.1%, and Bihar 8.1%**) account for **54.7%** of the entire country's fertilizer application intensity.")

    with tab5:
        st.subheader("🏥 Government & WHO Health Data: Fertilizer Consumption & Cancer Link")
        st.write("Official data from the **Indian Council of Medical Research (ICMR)**, **Ministry of Health & Family Welfare (MoHFW)**, **PGIMER Chandigarh**, and **Central Ground Water Board (CGWB)** on chemical agricultural impact and cancer incidence.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("WHO Nitrate Safe Limit", "45 mg/L", "Exceeded in 21+ Punjab dist.")
        c2.metric("Malwa Cancer Peak", "136.3 / 100k", "Muktsar District")
        c3.metric("Punjab State Average", "90.0 / 100k", "24,000+ confirmed cases")
        c4.metric("Non-Chemical Control", "68.2 / 100k", "SBS Nagar (Nawanshahr)")

        st.markdown("---")
        st.markdown("### 1. The Biological & Chemical Link to Cancer")
        st.markdown(
            "Over-fertilization and agrochemical overuse impact public health primarily through **groundwater leaching and chronic biological accumulation**:"
        )

        mech_df = pd.DataFrame([
            {
                "Factor": "Nitrogen / Urea Overuse",
                "Primary Mechanism": "Unabsorbed urea leaches into aquifers as Nitrate (NO3-)",
                "WHO / Health Status": "BIS limit: 45 mg/L. IARC Group 2A (Probably Carcinogenic under nitrosation)",
                "Health Consequence": "Reduced to nitrites in gut -> forms N-Nitroso compounds (Nitrosamines); linked to gastric, colorectal, esophageal cancers & infant methemoglobinemia."
            },
            {
                "Factor": "Phosphatic Fertilizers (DAP)",
                "Primary Mechanism": "Phosphate rocks naturally contain trace heavy metals (Uranium, Cadmium, Arsenic)",
                "WHO / Health Status": "WHO Group 1 Carcinogens (Arsenic, Cadmium)",
                "Health Consequence": "Renal (kidney) damage, bone mineral loss, lung, bladder and skin malignancies."
            },
            {
                "Factor": "Pesticide Cocktails",
                "Primary Mechanism": "Intensive multi-spray regimens (chlorpyrifos, monocrotophos, endosulfan)",
                "WHO / Health Status": "IARC Group 2A / 2B carcinogens & endocrine disruptors",
                "Health Consequence": "Bioaccumulation in fat tissue, breast milk, and blood; strongly linked to breast cancer, leukemia, and lymphomas."
            }
        ])
        st.dataframe(mech_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### 2. Case Study: The Malwa Punjab 'Cancer Belt' & Survey Data")
        st.write(
            "In a statewide door-to-door cancer screening survey conducted by the **Punjab Health Department** covering 2.65 crore people, "
            "over **24,000 confirmed cancer cases** and **84,000 suspected cases** were documented. "
            "The **Malwa region** (cotton & intensive wheat belt using ~75% of Punjab's agrochemicals) exhibited the highest concentrations:"
        )

        malwa_data = pd.DataFrame({
            "District / Region": [
                "Muktsar (Malwa)",
                "Mansa (Malwa)",
                "Bathinda (Malwa)",
                "Faridkot (Malwa)",
                "Punjab State Average",
                "SBS Nagar / Nawanshahr (Doaba - Low Chemical)"
            ],
            "Cases per 100,000": [136.3, 134.8, 125.8, 108.9, 90.0, 68.2],
            "Zone": ["Malwa (Heavy Chemical)", "Malwa (Heavy Chemical)", "Malwa (Heavy Chemical)", "Malwa (Heavy Chemical)", "State Baseline", "Low Chemical Control"]
        })

        fig_malwa = px.bar(
            malwa_data,
            x="Cases per 100,000",
            y="District / Region",
            orientation="h",
            color="Zone",
            text="Cases per 100,000",
            color_discrete_map={
                "Malwa (Heavy Chemical)": "#b30000",
                "State Baseline": "#2a78d6",
                "Low Chemical Control": "#1baf7a"
            },
            title="Cancer Incidence in Punjab: Heavy Agrochemical Belt vs Low-Use Control (per 100,000)"
        )
        fig_malwa.update_traces(textposition="outside", cliponaxis=False)
        fig_malwa.update_yaxes(categoryorder="array", categoryarray=list(reversed(malwa_data["District / Region"])))
        fig_malwa.add_vline(x=90.0, line_dash="dash", line_color="#2a78d6", annotation_text="State Avg (90.0)")
        show_chart(style_fig(fig_malwa, 400))

        col_train1, col_train2 = st.columns([1, 1])
        with col_train1:
            st.error("🚂 **The 'Cancer Train' (Train No. 54703):**")
            st.write(
                "The daily overnight passenger train from **Bathinda (Punjab) to Bikaner (Rajasthan)** earned international attention as the "
                "**'Cancer Train'**. It routinely carries hundreds of rural cancer patients from southern Punjab's farming villages to the "
                "subsidized Acharya Tulsi Regional Cancer Treatment & Research Centre in Bikaner."
            )
        with col_train2:
            st.warning("🔬 **PGIMER Chandigarh Comparative Findings:**")
            st.write(
                "Studies by PGIMER School of Public Health compared **Talwandi Sabo** (Bathinda, intensive pesticide block) with **Anandpur Sahib** (low pesticide use). "
                "Researchers found significantly elevated levels of heptachlor, chlorpyrifos, and alpha-endosulfan in blood and tap water, "
                "correlating with higher DNA damage, cell death, and cancer mortality in the heavy-use block."
            )

        st.markdown("---")
        st.markdown("### 3. Comparison Across High-Fertilizer Indian States (ICMR & MoHFW)")
        st.write(
            "State-wise comparison combining **Fertilizer Consumption (kg/ha)**, **Groundwater Nitrate Contamination (CGWB)**, "
            "and **Estimated Annual Cancer Burden (ICMR-NCRP / MoHFW Lok Sabha Replies)**:"
        )

        state_cancer_df = pd.DataFrame([
            {
                "State": "Punjab",
                "Avg NPK Use (kg/ha)": 254.0,
                "CGWB Nitrate Status": "Extremely High (>70% wells in southern dist. exceed 45 mg/L; Uranium & Nitrate co-occurrence)",
                "Annual Cancer Burden (ICMR)": "40,000 - 43,000",
                "Dominant Environmental Cancer Sites": "Esophagus, stomach, breast (24.5%), leukemia"
            },
            {
                "State": "Haryana",
                "Avg NPK Use (kg/ha)": 226.0,
                "CGWB Nitrate Status": "High in Sirsa, Fatehabad, Jind, and Hisar districts",
                "Annual Cancer Burden (ICMR)": "31,000 - 34,000",
                "Dominant Environmental Cancer Sites": "Gastrointestinal, lung, breast"
            },
            {
                "State": "Uttar Pradesh",
                "Avg NPK Use (kg/ha)": 188.0,
                "CGWB Nitrate Status": "Widespread nitrate leaching across Gangetic basin; highest total tonnage (>41 LMT)",
                "Annual Cancer Burden (ICMR)": "210,000 - 225,000 (Highest in India)",
                "Dominant Environmental Cancer Sites": "Gallbladder (among highest in the world), esophageal, head & neck"
            },
            {
                "State": "West Bengal",
                "Avg NPK Use (kg/ha)": 181.0,
                "CGWB Nitrate Status": "Dual agricultural chemical runoff + endemic geological Arsenic contamination",
                "Annual Cancer Burden (ICMR)": "110,000 - 118,000",
                "Dominant Environmental Cancer Sites": "Gallbladder, lung, bladder, skin, colorectal"
            },
            {
                "State": "Kerala",
                "Avg NPK Use (kg/ha)": 78.0,
                "CGWB Nitrate Status": "Generally low nitrate in drinking water; historic legacy of Endosulfan (Kasaragod)",
                "Annual Cancer Burden (ICMR)": "60,000 - 65,000",
                "Dominant Environmental Cancer Sites": "Colorectal, breast (driven predominantly by aging demographics)"
            }
        ])
        st.dataframe(state_cancer_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### 4. Official Government Action & Mitigation Policies")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.success("💰 **Cancer Raahat Kosh**\nMukh Mantri Punjab Cancer Raahat Kosh provides direct financial assistance of up to **₹1.5 Lakh** per patient for treatment.")
        with p2:
            st.info("💧 **Canal Water Shift**\nReplacing shallow nitrate-rich groundwater borewells with **mega-surface canal water treatment plants** for drinking in Malwa.")
        with p3:
            st.warning("🚫 **Pesticide Bans**\nState bans on 10 to 12 hazardous agricultural chemical formulations (including monocrotophos, tricyclazole, and acephate).")
        with p4:
            st.success("🌱 **PM-PRANAM & Nano Urea**\nCentral schemes promoting balanced fertilization, bio-fertilizers, and Nano Urea to cut nitrate leaching by up to 50%.")


# ---------------------------------------------------------------------
# PAGE 0: STATE COMPARISON
# ---------------------------------------------------------------------
ALL_INDIA_UNSAFE_PCT = 20.7
SIGNAL_COLORS = {"Heavy fertilizer use": PALETTE[1], "Unsafe groundwater nitrate": PALETTE[0],
                 "Nutrient imbalance": PALETTE[6], "Documented health risk": PALETTE[7]}


def state_signals(t):
    per_ha_all = t["Fertilizer_Per_Hectare"]
    nat_npk = float(per_ha_all.loc[per_ha_all["State"].str.upper().eq("ALL INDIA"), "NPK_kg_ha_2024_25"].iloc[0])
    per_ha = per_ha_all[~per_ha_all["State"].str.upper().eq("ALL INDIA")]
    ratio_all = t["NPK_Ratio_Imbalance"]
    nat_ratio = float(ratio_all.loc[ratio_all["State"].str.contains("India", case=False), "N"].iloc[0])
    ratio = ratio_all[~ratio_all["State"].str.contains("India|Ideal", case=False)]
    hot = t["Health_Hotspots"].copy()
    hot["State"] = hot["State_hotspot"].str.split(" \\(").str[0].str.split(" & ").str[0].str.strip()

    d = per_ha[["State", "NPK_kg_ha_2024_25"]].merge(yield_table(t, "2024-25").rename(columns={"Yield_kg_ha": "Yield"}), on="State", how="left")
    d = d.merge(hot[["State", "Risk_rating"]], on="State", how="left")
    d = d.merge(t["Groundwater_Nitrate"][["State", "Pct_samples_above_45mgL"]], on="State", how="left")
    d = d.merge(ratio[["State", "N"]].rename(columns={"N": "N_per_K"}), on="State", how="left")

    rows = []
    for r in d.itertuples(index=False):
        if pd.notna(r.NPK_kg_ha_2024_25):
            rows.append((r.State, "Heavy fertilizer use", int(r.NPK_kg_ha_2024_25 > nat_npk),
                         f"{r.NPK_kg_ha_2024_25:.0f} kg/ha NPK (India {nat_npk:.0f})"))
        if pd.notna(r.Pct_samples_above_45mgL):
            rows.append((r.State, "Unsafe groundwater nitrate", int(r.Pct_samples_above_45mgL > ALL_INDIA_UNSAFE_PCT),
                         f"{r.Pct_samples_above_45mgL:.0f}% of wells unsafe (India {ALL_INDIA_UNSAFE_PCT:.1f}%)"))
        if pd.notna(r.N_per_K):
            rows.append((r.State, "Nutrient imbalance", int(r.N_per_K > nat_ratio),
                         f"{r.N_per_K:.1f} parts N per 1 K (India {nat_ratio:.1f}, ideal 4)"))
        if pd.notna(r.Risk_rating):
            rows.append((r.State, "Documented health risk", int(str(r.Risk_rating).upper() in ("CRITICAL", "HIGH", "MODERATE-HIGH")),
                         f"Source rating: {r.Risk_rating}"))
    signs = pd.DataFrame(rows, columns=["State", "Signal", "Flagged", "Detail"])
    return d, signs, nat_npk


def page_states():
    st.header("⚔️ State Showdown: Yield, Fertilizer & Warning Signs")
    st.write("Bar graphs that put each state's yield, fertilizer use and warning signs side by side.")
    t = get_tables(["Fertilizer_Per_Hectare", "Foodgrain_Yield_By_Year", "Groundwater_Nitrate", "NPK_Ratio_Imbalance", "Health_Hotspots", "State_Consumption_2022_23"])
    if t is None:
        return
    d, signs, nat_npk = state_signals(t)
    tab1, tab2, tab3 = st.tabs(["Yield and fertilizer", "Which states show warning signs", "Share of fertilizer (pie)"])

    with tab1:
        both = d.dropna(subset=["Yield"])
        both = both[both["NPK_kg_ha_2024_25"] > 0].sort_values("Yield")
        order = both["State"].tolist()
        all_yield = yield_table(t, "2024-25")
        nat_yield = all_yield.loc[all_yield["State"].eq("All India"), "Yield_kg_ha"]
        left, right = st.columns(2)
        with left:
            fig = px.bar(both, x="Yield", y="State", orientation="h", text=both["Yield"].round(0),
                         labels={"Yield": "Foodgrain yield, 2024-25 (kg/ha)", "State": ""}, title="Yield",
                         color_discrete_sequence=[PALETTE[0]])
            if len(nat_yield):
                fig.add_vline(x=float(nat_yield.iloc[0]), line_dash="dot", line_color="#6b7686", annotation_text="All India")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(categoryorder="array", categoryarray=order)
            fig.update_layout(showlegend=False)
            show_chart(style_fig(fig, max(400, 30 * len(both) + 120)))
        with right:
            fig = px.bar(both, x="NPK_kg_ha_2024_25", y="State", orientation="h", text=both["NPK_kg_ha_2024_25"].round(0),
                         labels={"NPK_kg_ha_2024_25": "NPK applied, 2024-25 (kg/ha)", "State": ""}, title="Fertilizer used (same order)",
                         color_discrete_sequence=[PALETTE[1]])
            fig.add_vline(x=nat_npk, line_dash="dot", line_color="#6b7686", annotation_text="All India")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(categoryorder="array", categoryarray=order)
            fig.update_layout(showlegend=False)
            show_chart(style_fig(fig, max(400, 30 * len(both) + 120)))

    with tab2:
        n_meas = signs.groupby("State")["Flagged"].agg(Flagged="sum", Measured="count").reset_index()
        n_meas = n_meas[n_meas["Measured"] >= 2].sort_values(["Flagged", "Measured"], ascending=[True, False])
        long = signs[signs["State"].isin(n_meas["State"])].copy()
        long["Value"] = long["Flagged"]
        long["Detail"] = long.apply(lambda r_: ("Warning: " if r_["Flagged"] else "Not flagged: ") + r_["Detail"], axis=1)
        order = n_meas["State"].tolist()
        fig = px.bar(long, x="Value", y="State", color="Signal", orientation="h", hover_data={"Detail": True, "Value": False},
                     color_discrete_map=SIGNAL_COLORS, category_orders={"State": order},
                     labels={"Value": "Number of warning signs", "State": ""}, title="Warning signs recorded for each state")
        fig.update_yaxes(categoryorder="array", categoryarray=order)
        show_chart(style_fig(fig, max(400, 34 * len(order) + 140)))

    with tab3:
        cons = t["State_Consumption_2022_23"]
        cons = cons[cons["Total_LMT"] > 0]
        mode = st.radio("Show", ["Each state's share of India's fertilizer use", "Product mix inside one state"], horizontal=True)
        if mode.startswith("Each"):
            ranked = cons.sort_values("Total_LMT", ascending=False)
            top = ranked.head(6)[["State", "Total_LMT"]]
            other = ranked.iloc[6:]["Total_LMT"].sum()
            pie = pd.concat([top, pd.DataFrame({"State": ["All other states"], "Total_LMT": [other]})])
            fig = px.pie(pie, names="State", values="Total_LMT", hole=0.55, color_discrete_sequence=PALETTE[:6] + ["#b8c0cc"],
                         title="Share of fertilizer used, 2022-23")
            fig.update_traces(textinfo="label+percent", sort=False)
            show_chart(style_fig(fig, 470))
        else:
            pick = st.selectbox("State", cons.sort_values("Total_LMT", ascending=False)["State"].tolist())
            row = cons[cons["State"] == pick].iloc[0]
            parts = pd.DataFrame({"Product": ["Urea", "DAP", "MOP (potash)", "NPK complexes"],
                                  "Lakh tonnes": [row["Urea_LMT"], row["DAP_LMT"], row["MOP_LMT"], row["NPKS_LMT"]]})
            fig = px.pie(parts, names="Product", values="Lakh tonnes", hole=0.55, color_discrete_sequence=PALETTE[:4],
                         title=f"{pick}: fertilizer products used, 2022-23")
            fig.update_traces(textinfo="label+percent", sort=False)
            show_chart(style_fig(fig, 470))


# ---------------------------------------------------------------------
# PAGE 4: NPK HEATMAP & RISK EXPOSURE
# ---------------------------------------------------------------------
NPK_LABELS = {
    "N": "Nitrogen (N)<br>Nitrate in drinking water",
    "P": "Phosphorus (P)<br>Kidney & bone health",
    "K": "Potassium (K)<br>Heart rhythm & muscle function"
}

def page_heatmap():
    st.header("🔥 NPK Hotspots: Where Is Fertilizer Use Heaviest?")
    st.write("State-by-state consumption density of Nitrogen (N), Phosphorus (P), and Potassium (K) in **kg per km²**.")

    d = load_npk_dataset()

    c1, c2, c3, c4 = st.columns(4)
    top_total = d.loc[d["Total"].idxmax()]
    top_n = d.loc[d["N"].idxmax()]
    top_p = d.loc[d["P"].idxmax()]
    all_3_high = d[d["High_count"] == 3]

    c1.metric("Top Overall Intensity", top_total["State"], f"{top_total['Total']:,.0f} kg/km²")
    c2.metric("Highest Nitrogen (N)", top_n["State"], f"{top_n['N']:,.0f} kg/km²")
    c3.metric("Highest Phosphorus (P)", top_p["State"], f"{top_p['P']:,.0f} kg/km²")
    c4.metric("High-Risk Exposure (All 3 NPK)", f"{len(all_3_high)} States", f"{', '.join(all_3_high['State'])}")

    tab1, tab2, tab3 = st.tabs(["NPK Intensity Heatmap", "Exposure & High Risk Flags", "Complete Data Table"])

    with tab1:
        sort_by = st.selectbox("Sort states by", ["Total N+P+K Intensity", "Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"])
        col_map = {"Total N+P+K Intensity": "Total", "Nitrogen (N)": "N", "Phosphorus (P)": "P", "Potassium (K)": "K"}
        plot_df = d.sort_values(col_map[sort_by], ascending=False).reset_index(drop=True)

        rng = (plot_df[["N", "P", "K"]].max() - plot_df[["N", "P", "K"]].min()).replace(0, 1)
        z = ((plot_df[["N", "P", "K"]] - plot_df[["N", "P", "K"]].min()) / rng).to_numpy()
        text_vals = [[f"{v:,.0f}" for v in row] for row in plot_df[["N", "P", "K"]].to_numpy()]

        fig = go.Figure(go.Heatmap(
            z=z,
            x=["N", "P", "K"],
            y=plot_df["State"],
            text=text_vals,
            texttemplate="%{text}",
            colorscale="YlOrRd",
            zmin=0,
            zmax=1,
            xgap=3,
            ygap=3,
            hovertemplate="<b>%{y}</b><br>%{x}: %{text} kg/km²<extra></extra>",
            colorbar=dict(
                title=dict(text="Relative Column Intensity (0=Low, 1=High)", side="right")
            )
        ))

        fig.update_xaxes(
            side="top",
            tickvals=["N", "P", "K"],
            ticktext=list(NPK_LABELS.values()),
            gridcolor="rgba(0,0,0,0)"
        )
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        fig.update_layout(
            title=dict(text=f"State-wise NPK Density Heatmap (kg/km²)<br><sup>Values show kg/km²; colors show normalized nutrient intensity</sup>", x=0.5),
            margin=dict(l=10, r=10, t=110, b=10)
        )
        show_chart(style_fig(fig, max(550, 28 * len(plot_df) + 140)))
        st.info("💡 **How to read:** Numbers in each tile show actual consumption in **kg/km²**. Colors represent the relative intensity of that nutrient across India (yellow = low, deep red = highest).")

    with tab2:
        st.subheader("Nutrient High-Exposure Breakdown")
        st.write("Number of nutrients (out of N, P, K) flagged as high exposure for each state.")

        risk_df = d.sort_values(["High_count", "Total"], ascending=[False, False])
        fig_risk = px.bar(
            risk_df,
            x="High_count",
            y="State",
            orientation="h",
            color="High_count",
            text="High_count",
            color_continuous_scale="YlOrRd",
            labels={"High_count": "Nutrients Flagged High (out of 3)", "State": ""},
            title="States by Number of High-Risk Nutrients (N, P, K)"
        )
        fig_risk.update_yaxes(categoryorder="array", categoryarray=list(reversed(risk_df["State"])))
        fig_risk.update_traces(textposition="outside")
        show_chart(style_fig(fig_risk, max(450, 26 * len(risk_df) + 120)))

        st.markdown("#### High-Risk Nutrient Flags")
        st.dataframe(
            risk_df[["State", "High_count", "N_high", "P_high", "K_high", "Total", "Area"]].rename(
                columns={
                    "High_count": "Flagged Nutrients",
                    "N_high": "N High?",
                    "P_high": "P High?",
                    "K_high": "K High?",
                    "Total": "Total NPK (kg/km²)",
                    "Area": "Area (km²)"
                }
            ),
            use_container_width=True
        )

    with tab3:
        st.subheader("NPK Consumption & Density Data")
        show_table(d.round(2))


# ---------------------------------------------------------------------
# PAGE 5: INDIA FERTILIZER MAP
# ---------------------------------------------------------------------
def page_india_map():
    st.header("🗺️ India Fertilizer & Exposure Map")
    st.write("Geographic distribution of fertilizer consumption density and health exposure risk across Indian states.")

    d = load_npk_dataset().copy()

    # Map GPS coordinates to states
    d["lat"] = d["State"].map(lambda s: STATE_COORDINATES.get(s, (None, None))[0])
    d["lon"] = d["State"].map(lambda s: STATE_COORDINATES.get(s, (None, None))[1])
    d = d.dropna(subset=["lat", "lon"])

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        metric = st.selectbox(
            "Select Map Metric",
            [
                "Total N+P+K Density (kg/km²)",
                "Nitrogen (N) Density (kg/km²)",
                "Phosphorus (P) Density (kg/km²)",
                "Potassium (K) Density (kg/km²)",
                "High Risk Nutrients Count (0-3)"
            ]
        )
    with col2:
        map_style = st.selectbox("Map Style", ["OpenStreetMap (Detailed)", "Vector Geo (Clean Outline)"])
    with col3:
        bubble_scale = st.slider("Bubble Size", min_value=15, max_value=60, value=35)

    metric_col_map = {
        "Total N+P+K Density (kg/km²)": "Total",
        "Nitrogen (N) Density (kg/km²)": "N",
        "Phosphorus (P) Density (kg/km²)": "P",
        "Potassium (K) Density (kg/km²)": "K",
        "High Risk Nutrients Count (0-3)": "High_count"
    }
    target_col = metric_col_map[metric]

    if map_style.startswith("OpenStreet"):
        map_kwargs = dict(
            data_frame=d,
            lat="lat",
            lon="lon",
            text="State",
            size=target_col,
            color=target_col,
            size_max=bubble_scale,
            color_continuous_scale="YlOrRd",
            hover_name="State",
            hover_data={
                target_col: ":,.0f",
                "Total": ":,.0f",
                "High_count": True,
                "Area": ":,.0f",
                "lat": False,
                "lon": False
            },
            zoom=3.8,
            center=dict(lat=22.5, lon=82.0),
            title=f"India Map: {metric}"
        )
        if hasattr(px, "scatter_map"):
            fig = px.scatter_map(map_style="open-street-map", **map_kwargs)
        else:
            fig = px.scatter_mapbox(mapbox_style="open-street-map", **map_kwargs)

        fig.update_layout(
            height=650,
            margin=dict(l=10, r=10, t=50, b=10),
            font=dict(size=13)
        )
    else:
        fig = px.scatter_geo(
            d,
            lat="lat",
            lon="lon",
            text="State",
            size=target_col,
            color=target_col,
            size_max=bubble_scale,
            color_continuous_scale="YlOrRd",
            hover_name="State",
            hover_data={
                target_col: ":,.0f",
                "Total": ":,.0f",
                "High_count": True,
                "Area": ":,.0f",
                "lat": False,
                "lon": False
            },
            scope="asia",
            title=f"India Map: {metric}"
        )
        fig.update_geos(
            fitbounds="locations",
            visible=True,
            showcountries=True,
            showcoastlines=True,
            showland=True,
            landcolor="#f8f9fa",
            countrycolor="#cbd5e1",
            coastlinecolor="#cbd5e1"
        )
        fig.update_traces(
            textposition="top center",
            marker=dict(line=dict(width=1.5, color="white"))
        )
        fig.update_layout(
            height=650,
            margin=dict(l=10, r=10, t=50, b=10),
            font=dict(size=13)
        )

    show_chart(fig)

    c1, c2, c3 = st.columns(3)
    top_state = d.loc[d[target_col].idxmax()]
    low_state = d.loc[d[target_col].idxmin()]
    high_count_states = len(d[d["High_count"] >= 2])

    c1.metric("Highest in Selected Metric", top_state["State"], f"{top_state[target_col]:,.0f}")
    c2.metric("Lowest in Selected Metric", low_state["State"], f"{low_state[target_col]:,.0f}")
    c3.metric("States with ≥ 2 High Risk Flags", f"{high_count_states} States")


# ---------------------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------------------
NAV_HOME = "🏠 Home"
NAV_STATES = "⚔️ State Showdown"
NAV_AREA = "🌾 Land vs Fertilizer"
NAV_YIELD = "📈 Does Fertilizer Boost Yield?"
NAV_QUALITY = "🩺 Food Quality & Health"
NAV_HEATMAP = "🔥 NPK Hotspot Heatmap"
NAV_MAP = "🗺️ India Fertilizer Map"

# Where the data came from. Links are the official documents listed in the project's
# Official_Sources_Directory sheet, plus the official CGWB report. Use None when there is no link.
SOURCES = [
    ("State-wise use of urea, DAP, MOP and NPK fertilizer (2018-19 to 2022-23)",
     "Lok Sabha Unstarred Question 2118 (15 Dec 2023), Department of Fertilizers",
     "Lok Sabha reply 2118", "https://eparlib.nic.in/bitstream/123456789/2970218/1/AU2118.pdf"),
    ("Urea and DAP per hectare by state; production vs consumption",
     "Lok Sabha Unstarred Question 2284 (15 Dec 2023), Department of Fertilizers and Ministry of Agriculture",
     "Lok Sabha reply 2284", "https://eparlib.nic.in/bitstream/123456789/2973369/1/AU2284.pdf"),
    ("Foodgrain yield and NPK per hectare by state (2004-05 to 2024-25)",
     "Reserve Bank of India, Handbook of Statistics on Indian States (Tables 84 and 88)",
     "RBI Handbook 2024-25",
     "https://website.rbi.org.in/web/rbi/-/press-releases/rbi-releases-handbook-of-statistics-on-indian-states-2024-25-"),
    ("Groundwater nitrate by state (share of samples above 45 mg/L)",
     "Central Ground Water Board, Ministry of Jal Shakti, Annual Ground Water Quality Report",
     "CGWB report 2024 (PDF)", "https://cgwb.gov.in/cgwbpnm/public/uploads/documents/173951023952337139file.pdf"),
    ("502 districts with nitrate above the safe limit",
     "News report on the CGWB findings (The Week, 7 Aug 2026)",
     "News article", "https://www.theweek.in/news/health/2026/08/07/unsafe-groundwater-nitrate-levels-in-502-districts-across-india-how-does-it-affect-your-health.html"),
    ("National nutrient ratio (10.9 : 4.4 : 1) and nutrient imbalance",
     "ICAR-NIAP (National Institute of Agricultural Economics and Policy Research), Policy Brief 75",
     "Policy Brief 75", "https://www.ncap.res.in/pdf/publication/policy-briefs/Policy_Brief_75.pdf"),
    ("Grain and soil quality compared with the 1960s (zinc, iron, protein, soil carbon)",
     "ICAR long-term fertilizer experiments, as summarised in the project workbook",
     None, None),
    ("NPK density by state (kg per km²) for the heatmap and map",
     "Worked out by the project team: state NPK consumption divided by state area",
     None, None),
    ("Position of each state's bubble on the map",
     "Approximate state-centre coordinates entered by the team",
     None, None),
]


def goto(label):
    """Button action: switch the sidebar menu to another page."""
    st.session_state["nav"] = label


def sources_table():
    lines = ["| Data used in this project | Where it came from | Link |", "|---|---|---|"]
    for what, where, link_text, url in SOURCES:
        link = f"[{link_text}]({url})" if url else "Compiled by the team (no public link)"
        lines.append(f"| {what} | {where} | {link} |")
    return "\n".join(lines)


def page_home():
    st.header("🌾 Does More Fertilizer Mean a Better Harvest, and What Does It Cost?")
    st.write("This project puts fertilizer use, crop yield and health signals side by side for Indian states, using public "
             "government and research data. Pick a story below, or use the menu on the left.")

    d = load_npk_dataset()
    t = load_all(file_path)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("States on the map", len(d))
    yl = t.get("Foodgrain_Yield_By_Year")
    shown = False
    if yl is not None and {"State", "Year", "Yield_kg_ha"}.issubset(yl.columns):
        ai = yl[yl["State"] == "All India"].set_index("Year")["Yield_kg_ha"]
        if "2004-05" in ai.index and "2024-25" in ai.index:
            c2.metric("India's grain yield, 2024-25", f"{ai['2024-25']:,.0f} kg/ha",
                      f"{(ai['2024-25'] / ai['2004-05'] - 1) * 100:+.0f}% since 2004-05")
            shown = True
    if not shown:
        c2.metric("Years of data", "2004-05 to 2024-25")
    top = d.loc[d["Total"].idxmax()]
    c3.metric("Heaviest fertilizer density", top["State"], f"{top['Total']:,.0f} kg/km²", delta_color="off")
    all3 = d[d["High_count"] == 3]
    c4.metric("High on all three nutrients (N, P, K)", f"{len(all3)} states", ", ".join(all3["State"]), delta_color="off")

    st.subheader("What can you explore?")
    cards = [
        (NAV_MAP, "See fertilizer density and exposure risk on an interactive map of India."),
        (NAV_HEATMAP, "A heatmap of nitrogen, phosphorus and potassium use per square kilometre."),
        (NAV_QUALITY, "Grain quality since the 1960s, unbalanced nutrients, nitrate in groundwater, and health studies."),
        (NAV_STATES, "Which states harvest the most, which use the most fertilizer, and which show the most warning signs?"),
        (NAV_AREA, "Do big farming states use more fertilizer, or does use per hectare matter more?"),
        (NAV_YIELD, "Charts that link fertilizer per hectare to the grain each hectare produces, in every state and over time."),
    ]
    for row in (cards[:3], cards[3:]):
        cols = st.columns(3)
        for col, (label, text) in zip(cols, row):
            with col, st.container(border=True):
                st.markdown(f"**{label}**")
                st.write(text)
                st.button("Open", key="open_" + label, on_click=goto, args=(label,))

    st.subheader("Questions this project answers")
    st.markdown(
        "- Do states that use more fertilizer per hectare harvest more grain?\n"
        "- Which states show the most warning signs: heavy use, unbalanced nutrients or unsafe groundwater?\n"
        "- How has the nutrition of grain and soil changed under heavy fertilizer use?\n"
        "- Where in India is fertilizer use most concentrated?"
    )
    st.caption("Tip: hover over any chart for exact values, click a legend item to hide it, drag to zoom and double-click to reset.")

    st.subheader("Where the data came from")
    st.markdown(sources_table())
    st.caption("The figures were gathered into the project workbook from these sources. The workbook's Official_Sources_Directory sheet "
               "lists the same citations. Quote the original document when you use a number.")

    with st.expander("Good to know before you read the charts"):
        st.markdown(
            "- Cropped area is not in the data. It is worked out from fertilizer used divided by fertilizer per hectare, so area and fertilizer are partly linked by the calculation.\n"
            "- Crop quality is only available as a national comparison with the 1960s, not state by state. Nitrate and nutrient imbalance are used as the closest state-level signals.\n"
            "- A link between two numbers does not prove that one causes the other. Irrigation, seed, soil and rainfall also matter.\n"
            "- A warning sign means a state is above the all-India figure, not a measured amount of harm."
        )


# --------------------------------
# SIDEBAR NAVIGATION
# --------------------------------

PAGES = {
    NAV_HOME: page_home,
    NAV_MAP: page_india_map,
    NAV_HEATMAP: page_heatmap,
    NAV_QUALITY: page_quality,
    NAV_STATES: page_states,
    NAV_AREA: page_area,
    NAV_YIELD: page_yield,
}

st.sidebar.divider()
st.sidebar.markdown("## 🌾 Explore the Project")
menu = st.sidebar.radio("Choose a story", list(PAGES.keys()), key="nav")

# --------------------------------
# ROUTING
# --------------------------------

PAGES[menu]()

# --------------------------------
# DOWNLOAD CLEANED DATASET
# --------------------------------

st.sidebar.divider()
cleaned_df = df.drop_duplicates()
st.sidebar.download_button(
    label="Download Dataset Without Duplicates",
    data=cleaned_df.to_csv(index=False).encode("utf-8"),
    file_name="dataset_without_duplicates.csv",
    mime="text/csv"
)