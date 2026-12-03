import inspect
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="KrishiMetric India — Fertilizer Intensity, Crop Productivity & Public Health Analytics",
    layout="wide",
)

st.title("📊 KrishiMetric India")
st.markdown("#### A Multi-Source Data Analytics System for Fertilizer Intensity, Crop Productivity & Public Health Risk Across Indian States")
st.markdown("**Created by Om Singh chhari and Mayank Dwivedi**")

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


# ---------------------------------------------------------------------
# RECONCILED EXPO AGROCHEMICAL, PESTICIDE, CANCER & BIO-IPM DATASETS
# (MoA&FW, Glance 2025 T5A, ICAR-NIAP ADR 2024, ICMR-NCRP, RGI, NFHS-5, CGWB)
# ---------------------------------------------------------------------
EXPO_UNIFIED_ROWS = [
    ["Punjab", "North", 375.63, 91.49, 252.3, 4470, 4761, 5130, 7851, 0.617, 40435, 41337, 42288, 30926000, 12.9, 22.8, 34.0, "VERY HIGH INTENSITY: Highest Urea (375.6 kg/ha), plateauing yield, 2.23x NIAP pesticide; Malwa region reports higher cancer rates (association, not proven cause); lowest male tobacco (12.9%)"],
    ["Haryana", "North", 323.96, 88.55, 225.0, 3846, 4036, 4066, 6605, 0.621, 30851, 31679, 32513, 30573000, 29.1, 16.1, 31.0, "VERY HIGH INTENSITY: 2.24x NIAP pesticide + 412.5 kg/ha Urea+DAP; 31% CGWB nitrate exceedance; faster cancer growth (+5.4%)"],
    ["Uttar Pradesh", "North", 253.54, 75.95, 197.4, 2817, 2986, 11824, 26859, None, 210958, 215931, 221000, 238078000, 44.1, 15.1, 9.37, "HIGH VOLUME: #1 total pesticide (11,824 MT) & Urea (74.7 LMT), moderate kg/ha (0.44), high male tobacco (44.1%)"],
    ["Telangana", "South", 206.56, 40.72, 208.5, 3401, 3655, 4920, 5774, None, 49983, 51145, 52334, 38272000, None, None, None, "HIGH INTENSITY: Computed 0.85 kg/ha pesticide + 208.5 NPK; 5.9% fruit/veg MRL exceedance (highest in LS reply)"],
    ["Andhra Pradesh", "South", 197.45, 57.72, 214.2, 3301, 3157, 2200, 7297, None, 73536, 75086, 76708, 53340000, None, None, 24.0, "MODERATE-HIGH: High NPK (214.2) & coastal agrochemical runoff; Uddanam CKDu hotspot; 143.8 cancer/100k"],
    ["Maharashtra", "West", 89.83, 26.14, 135.2, 1479, 1574, 6814, 22194, None, 121717, 124584, 127512, 127360000, 38.9, 13.9, None, "MODERATE: High gross MT (2020-21 ~13k, 2022-23 6,814 MT), low-moderate kg/ha (0.31), rainfed yield volatility"],
    ["West Bengal", "East", 147.41, 39.58, 189.1, 3093, 2999, 3321, 9960, None, 113581, 116230, 118910, 99563000, None, None, None, "MODERATE + BIO LEADER: 3-crop density, ~0.33 kg/ha chem pesticide, #1/#2 bio-pesticide adopter (1,039 MT in 2022-23)"],
    ["Tamil Nadu", "South", 132.38, 36.37, 160.0, 3162, None, 1952, 5672, None, 93536, 95944, 98386, 77089000, None, None, 37.0, "MODERATE-HIGH: 0.34 kg/ha pesticide, 37% CGWB nitrate exceedance; urban/registry detection raises cancer rate (127.6/100k)"],
    ["Gujarat", "West", 174.07, 42.91, 146.0, 2309, 2278, 1747, 12233, None, 73382, 75290, 77205, 72367000, None, None, None, "LOW-MODERATE: Cotton/cash crop belt; 0.14 kg/ha pesticide; 106.7 cancer/100k"],
    ["Bihar", "East", 216.24, 55.69, 212.0, 2931, 3104, 1020, 7406, None, 109274, 112180, 115123, 128592000, 48.8, 15.4, 2.35, "LOW PESTICIDE / HIGH TOBACCO: 0.14 kg/ha pesticide, 212 NPK (+160% yield surge), 48.8% male tobacco + arsenic risk"],
    ["Karnataka", "South", 115.96, 39.56, 142.0, None, 1749, 1669, 13551, None, 90349, 92560, 94832, 68115000, None, None, 48.0, "WATER NITRATE ALERT: Low pesticide (0.12 kg/ha) but 48% CGWB wells >45 mg/L nitrate; 139.2 cancer/100k"],
    ["Odisha", "East", None, None, None, None, None, 1348, 4527, None, 52960, 54136, 55335, 44420000, None, None, None, "MODERATE: Computed 0.30 kg/ha pesticide; 124.6 cancer/100k; coastal cyclone yield shocks"],
    ["Rajasthan", "West", 89.44, 30.10, 73.8, 1584, 1672, 1865, 25313, None, 74725, 76655, 78604, 81897000, None, None, 49.0, "LOW INTENSITY / HIGH NITRATE: Vast cropped area -> 0.07 kg/ha pesticide, 73.8 NPK; 49% CGWB nitrate exceedance (arid soil)"],
    ["Madhya Pradesh", "West", 114.15, 48.80, 105.0, 2296, 2470, 598, 26115, 0.020, 81901, 84029, 86124, 87610000, None, None, None, "LOW-PESTICIDE BENCHMARK: 0.020 kg/ha (NIAP), strong yield surge (+118%); 98.3 cancer/100k"],
    ["Kerala", "South", 22.06, 3.65, 41.5, 3090, 2906, 504, 2571, None, 59143, 60162, 61175, 35920000, 16.9, 19.9, None, "CONFOUNDER EXAMPLE: Low NPK (41.5) & low pesticide (0.20), yet the HIGHEST cancer rate (170.3/100k); an older population and better cancer detection are plausible explanations (not tested here)"],
    ["Sikkim", "Northeast", 0.00, 0.00, 0.0, None, None, 0, 162, None, 496, 525, 561, 695000, None, None, None, "ORGANIC STATE (small, hilly): Zero synthetic NPK/pesticides; lowest benchmark cancer rate (80.7/100k) but only 561 estimated cases, so the rate is unstable and not a clean control"],
    ["ALL INDIA", "National", 151.98, 44.80, 141.2, 2494, 2601, 60676, 199608, 0.277, 1461427, None, 1533055, 1398598000, None, None, 20.71, "NATIONAL BASELINE: 0.277 kg/ha pesticide (NIAP), 141.2 NPK, 20.7% wells >45 mg/L nitrate; ~109.6 cancer/100k (est.)"],
]

CHEM_PEST_FULL = [
    ["Uttar Pradesh", 9736, 10457, 10614, 10824, 11116, 12217, 11557, 11688, 11824, 13275, None, "Glance/Parl 13,275 vs RS/tribune 11,828"],
    ["Maharashtra", 8663, 11665, 13496, 15568, 11746, 12783, 13243, 13175, 6814, 8719, None, "Sharp drop reported in 2022-23 (6,814 MT)"],
    ["Punjab", 5689, 5743, 5843, 5835, 5543, 4995, 5193, 5376, 5130, 5216, 5110, "Glance 2025 (5,216); 5-yr trend flat (-1.6%)"],
    ["Telangana", 2806, 993, 3436, 4866, 4894, 4915, 4986, 4920, 4920, 4920, None, "Consistent across sources"],
    ["Haryana", 4070, 4100, 4050, 4025, 4015, 4200, 4050, 4066, 4066, 4047, 4066, "Glance 2025 (4,047); 5-yr trend stable (+0.4%)"],
    ["West Bengal", 3060, 3712, 2624, 2982, 3190, 3630, 3630, 3630.02, 3321, 4081.18, None, "2022-23 revised to 3,761.64 in later reply"],
    ["Andhra Pradesh", 4050, 2713, 2015, 1738, 1689, 1559, 1559, 1759.26, 2200, 1940, 1661, "Glance 2025 (1,940 / 1,661) vs Dataful"],
    ["Tamil Nadu", 2096, 2096, 2092, 1929, 1901, 2225, 1834, 1851, 1952, 1970, None, "2018-19 FIXED: 462 -> 1,901 MT (Parliament)"],
    ["Rajasthan", 2694, 2475, 2269, 2307, 2290, 2088, 2330, 2104, 1865, 1898, None, "2018-19 FIXED: 1,280 -> 2,290 MT (Parliament)"],
    ["Chhattisgarh", 1589, 1625, 1660, 1685, 1398, 1672, 1639, 1740, 1775, 1781, 1786, "Consistent across Glance/Dataful"],
    ["Gujarat", 1730, 1980, 1713, 1692, 1558, 1784, 1573, 1869, 1747, 1835, 1811, "Consistent across Glance/Dataful"],
    ["Karnataka", 1793, 1434, 1288, 1502, 1458, 1568, 1930, 2224, 1669, 1830, 1830, "Consistent across Dataful"],
    ["Odisha", 1278, 994, 1050, 1633, 1609, 1115, 1158, 1240, 1348, None, None, "2023-24+ pending PPQS download"],
    ["Bihar", 787, 831, 790, 840, 981, 850, 995, 850, 1020, 995, 1250.07, "Glance 2025 2022-23=1,020; Dataful 2024-25=1,250.07"],
    ["Madhya Pradesh", 696, 732, 694, 502, 540, 540, 691, 654, 598, 584, 700, "Glance 2025 Table 5A complete"],
    ["Assam", 190, 185, 306, 241, 385, 410, 420, 474.18, 543.05, None, None, "2023-24+ pending PPQS download"],
    ["Kerala", 910, 1123, 895, 1067, 1037, 656, 585, 532, 504, 528.92, 566.21, "Steady decline 2017-2023"],
    ["Himachal Pradesh", 379, 450, 341, 467, 407, 881, 56, 279, 470, 277.32, 513.96, "FLAG: Large 2020-21 drop & 2024-25 jump (+85%)"],
    ["Jharkhand", 650, 493, 541, 619, 650, 681, 1161, 450, 450, 455, 1336.52, "FLAG: Unverified +194% jump in 2024-25 Dataful"],
    ["Uttarakhand", 172, 217, 198, 210, 102, 224, 135, 213, 111, None, None, "2023-24+ pending PPQS download"],
    ["Sikkim", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "100% Certified Organic State (Zero synthetic pesticides)"],
]

TOXICITY_ROWS = [
    ["Lindane (gamma-HCH)", "Organochlorine insecticide", "Class II (Moderately Hazardous)", "Group 1 (Carcinogenic)", "BANNED", "CIB&RC Prohibition Orders", "Confirmed human carcinogen; legacy soil persistence"],
    ["Methyl Parathion / Phorate / Dichlorvos / Triazophos", "Organophosphates (18-ban order)", "Class Ia / Ib (Extremely / Highly Hazardous)", "Group 2B / Mixed", "BANNED", "S.O. 3951(E), Aug 2018", "Replaced high-acute-toxicity molecules with safer alternatives"],
    ["Dicofol", "Organochlorine miticide", "Class II (Moderately Hazardous)", "Group 3 (Not classifiable)", "BANNED", "S.O. 4294(E), Oct 2023", "Persistent & bioaccumulative; banned after Anupam Verma review"],
    ["Dinocap", "Dinitrophenyl fungicide/miticide", "Class II (Moderately Hazardous)", "Not evaluated", "BANNED", "S.O. 4294(E), Oct 2023", "Reproductive/teratogenic hazard concerns"],
    ["Monocrotophos", "Organophosphate insecticide", "Class Ib (Highly Hazardous)", "Not evaluated", "RESTRICTED", "S.O. 4294(E), Oct 2023", "Banned on vegetables; 36% SL phase-out; acute poisoning driver"],
    ["DDT", "Organochlorine insecticide", "Class II (Moderately Hazardous)", "Group 2A (Probably carcinogenic)", "RESTRICTED", "CIB&RC Restriction", "Banned in agriculture; vector-control only; legacy residues"],
    ["Glyphosate", "Organophosphorus herbicide", "Class III (Slightly Hazardous)", "Group 2A (Probably carcinogenic)", "RESTRICTED", "MoA&FW Notification (2022)", "Use only via Pest Control Operators (PCOs); heavy herbicide"],
    ["Malathion", "Organophosphate insecticide", "Class III (Slightly Hazardous)", "Group 2A (Probably carcinogenic)", "ALLOWED", "IARC Vol. 112 (2015)", "Lower acute LD50 than Class Ib, but IARC 2A hazard classification"],
    ["Diazinon", "Organophosphate insecticide", "Class II (Moderately Hazardous)", "Group 2A (Probably carcinogenic)", "ALLOWED", "IARC Vol. 112 (2015)", "Limited human evidence for NHL/lung cancer in cohorts"],
    ["Chlorpyrifos", "Organophosphate insecticide", "Class II (Moderately Hazardous)", "Under global scrutiny", "ALLOWED", "CIB&RC Registered List", "High volume in rice/cotton; neurodevelopmental concern if misused"],
]

BIO_PEST_ROWS = [
    ["Madhya Pradesh", 309, 395, 1063, 326, 767, 540, 58.7, "58.7% bio share in 2018-19; low chemical baseline"],
    ["Kerala", 631, 606, 662, 717, 733, 1037, 41.4, "41.4% bio share; plantation & organic push"],
    ["Bihar", 252, 286, 314, 320, 554, 981, 36.1, "36.1% bio share in 2018-19"],
    ["Tamil Nadu", 286, 286, 294, 630, 677, 1901, 26.3, "26.3% bio share (using revised 1,901 MT chem)"],
    ["Karnataka", 530, 505, 473, 544, 520, 1458, 26.3, "26.3% bio share in 2018-19"],
    ["Chhattisgarh", 284, 370, 380, 405, 455, 1398, 24.6, "24.6% bio share in 2018-19"],
    ["West Bengal", 680, 950, 838, 951, 997, 3190, 23.8, "Rose to 1,039 MT in 2022-23 (#1 active IPM growth state)"],
    ["Haryana", 330, 340, 380, 390, 410, 4015, 9.3, "9.3% bio share — major IPM expansion opportunity"],
    ["Maharashtra", 486, 1173, 1454, 1271, 1164, 11746, 9.0, "Historical volume leader (~934 MT in 2020-22)"],
    ["Punjab", 136, 138, 134, 259, 174, 5543, 3.0, "Only 3.0% bio share — key PM-PRANAM/IPM target!"],
    ["Rajasthan", 157, 9, 9, 10, 10, 2290, 0.4, "0.4% bio share in 2018-19 (rev. 2,290 MT chem)"],
]

MRL_RESIDUE_ROWS = [
    ["National All Food (2022-25, n=86,401)", 2.8, 97.2, "DA&FW MPRNL / Lok Sabha"],
    ["Fruits & Vegetables (2023-26)", 3.1, 96.9, "Lok Sabha MPRNL Reply"],
    ["Telangana Fruits & Veg (n=8,198)", 5.9, 94.1, "Highest regional count (486 > MRL)"],
    ["Vegetables (2019 baseline)", 1.9, 98.1, "FSSAI / MPRNL Report"],
    ["Spices (2019 concentrated matrix)", 12.1, 87.9, "FSSAI / MPRNL Report"],
]


@st.cache_data
def load_npk_dataset():
    return pd.read_csv(io.StringIO(NPK_RAW_CSV))


@st.cache_data
def load_expo_unified():
    cols = [
        "State", "Zone", "Urea_22_23", "DAP_22_23", "NPK_24_25",
        "Yield_22_23", "Yield_24_25", "Chem_Pest_MT_22_23", "Cropped_Area_000ha",
        "NIAP_Pest_kgha", "Cancer_2022", "Cancer_2023", "Cancer_2024", "Pop_2024",
        "Male_Tobacco_Pct", "Male_Alcohol_Pct", "CGWB_Nitrate_Pct", "Classification"
    ]
    d = pd.DataFrame(EXPO_UNIFIED_ROWS, columns=cols)
    d["Computed_Pest_kgha"] = d["Chem_Pest_MT_22_23"] / d["Cropped_Area_000ha"]
    d["Cancer_Rate_100k"] = (d["Cancer_2024"] / d["Pop_2024"]) * 100_000
    d["Cancer_Growth_Pct"] = ((d["Cancer_2024"] - d["Cancer_2022"]) / d["Cancer_2022"]) * 100
    return d


@st.cache_data
def load_pest_history():
    cols = [
        "State", "2014-15", "2015-16", "2016-17", "2017-18", "2018-19",
        "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "Quality_Note"
    ]
    return pd.DataFrame(CHEM_PEST_FULL, columns=cols)


@st.cache_data
def load_toxicity_table():
    cols = ["Molecule", "Class_Use", "WHO_Class", "IARC_Group", "Reg_Status", "Gazette_Ref", "Policy_Note"]
    return pd.DataFrame(TOXICITY_ROWS, columns=cols)


@st.cache_data
def load_bio_pesticides():
    cols = ["State", "2014-15", "2015-16", "2016-17", "2017-18", "2018-19", "Chem_2018_19", "Bio_Share_Pct", "Insight"]
    return pd.DataFrame(BIO_PEST_ROWS, columns=cols)


@st.cache_data
def load_mrl_residues():
    return pd.DataFrame(MRL_RESIDUE_ROWS, columns=["Category", "Exceed_MRL_Pct", "Within_MRL_Pct", "Source"])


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
    "Sikkim": (27.5330, 88.5122),
}

# --------------------------------
# DATASET FILE PATH
# --------------------------------
file_path = r"C:\Users\Om Singh Chhari\Downloads\Fertilizer_Yield_Health_Datasets final.xlsx"

# A workbook placed next to this script (or in the folder it was launched from) always wins,
# so the app also works on another laptop without editing the path above.
_here = Path(__file__).resolve().parent
_found = None
for _dir in [_here, _here.parent, Path.cwd()]:
    for _name in ["Fertilizer_Yield_Health_Datasets final.xlsx", "Fertilizer_Yield_Health_Datasets.xlsx"]:
        if (_dir / _name).exists():
            _found = str(_dir / _name)
            break
    if _found:
        break
if _found:
    file_path = _found


# --------------------------------
# LOAD DATASET (OPTIONAL WORKBOOK)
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


df = pd.DataFrame()
if os.path.exists(file_path):
    try:
        df = load_data(file_path)
        st.sidebar.success("Workbook Loaded Successfully!")
    except Exception as e:
        st.sidebar.warning(f"Workbook load issue ({e}); running with embedded reconciled datasets.")
else:
    st.sidebar.info("Primary Excel workbook not found locally — Fertilizer/Yield Excel tabs will wait for it, while all embedded NPK, Pesticide, Cancer & Bio-IPM pages are active.")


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
        font=dict(size=13), margin=dict(l=10, r=10, t=55, b=10),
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
        st.warning("This Excel-backed section needs these sheets in `Fertilizer_Yield_Health_Datasets final.xlsx`: " + ", ".join(missing))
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


def spread_labels(fig, size=10):
    """Stop state names from sitting on top of each other.
    Points are sorted left to right and each neighbour gets a different
    label position (above, below, right, left). Full names still show on hover."""
    spots = ["top center", "bottom center", "middle right", "middle left"]
    pts = []
    for ti, tr in enumerate(fig.data):
        txt = getattr(tr, "text", None)
        if txt is None or tr.x is None or getattr(tr, "mode", "") in (None, "lines"):
            continue
        for pi, (xv, t) in enumerate(zip(tr.x, txt)):
            if t:
                pts.append((float(xv), ti, pi))
    pts.sort()
    pos = {}
    for k, (_, ti, pi) in enumerate(pts):
        pos.setdefault(ti, {})[pi] = spots[k % len(spots)]
    for ti, d in pos.items():
        n = len(fig.data[ti].x)
        fig.data[ti].textposition = [d.get(i, "top center") for i in range(n)]
        fig.data[ti].textfont = dict(size=size)
    return fig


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
    spread_labels(fig)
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
    st.header("🩺 Food Quality & Health: What Heavy Fertilizer & Pesticide Use Means")
    st.write("How heavy or unbalanced agrochemical use lines up with grain quality, soil health, groundwater, food residues, and cancer incidence.")

    t = load_all(file_path)
    has_excel_quality = all(s in t for s in ["Grain_Soil_Quality", "NPK_Ratio_Imbalance", "Groundwater_Nitrate", "Fertilizer_Per_Hectare", "State_Consumption_2022_23"])

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Grain and soil quality",
        "Nutrient imbalance",
        "Groundwater nitrate",
        "NPK share & concentration (pie)",
        "Cancer, Confounders & MRL (ICMR / WHO)"
    ])

    with tab1:
        if not has_excel_quality:
            st.warning("This tab requires `Grain_Soil_Quality` in the Excel workbook.")
        else:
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
        if not has_excel_quality:
            st.warning("This tab requires `NPK_Ratio_Imbalance` in the Excel workbook.")
        else:
            per_ha = t["Fertilizer_Per_Hectare"]
            per_ha = per_ha[~per_ha["State"].str.upper().eq("ALL INDIA")]
            r_ = t["NPK_Ratio_Imbalance"]
            r_ = r_[~r_["State"].str.contains("India|Ideal", case=False)]
            d = r_.merge(per_ha[["State", "NPK_kg_ha_2024_25"]], on="State")
            d = d[d["NPK_kg_ha_2024_25"] > 0]
            fig, _ = scatter_with_fit(d, "NPK_kg_ha_2024_25", "N", "NPK applied, 2024-25 (kg/ha)",
                                      "Nitrogen parts per 1 part potassium",
                                      "Amount of fertilizer and balance of nutrients", hline=4, hline_text="Ideal ratio (about 4)")
            show_chart(fig)

    with tab3:
        if not has_excel_quality:
            st.warning("This tab requires `Groundwater_Nitrate` in the Excel workbook.")
        else:
            per_ha = t["Fertilizer_Per_Hectare"]
            per_ha = per_ha[~per_ha["State"].str.upper().eq("ALL INDIA")]
            gw = t["Groundwater_Nitrate"]
            d = gw[["State", "Pct_samples_above_45mgL"]].merge(per_ha[["State", "UreaPlusDAP_kg_ha_2022_23"]], on="State")
            d = d.merge(build_area_table(t)[["State", "Area_Mha"]], on="State", how="left")
            choice = st.radio("Compare unsafe groundwater with", ["Urea + DAP per hectare", "Cropped area"], horizontal=True)
            x = "UreaPlusDAP_kg_ha_2022_23" if choice.startswith("Urea") else "Area_Mha"
            xl = "Urea + DAP applied, 2022-23 (kg/ha)" if choice.startswith("Urea") else "Cropped area (million hectares)"
            d = d.dropna(subset=[x])
            fig, _ = scatter_with_fit(d, x, "Pct_samples_above_45mgL", xl, "Groundwater samples above 45 mg/L nitrate (%)",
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
        st.subheader("🏥 ICMR-NCRP Cancer Rates, Confounders & Exposure Evidence")
        st.write(
            "Reconciled data from **ICMR-NCRP (Lok Sabha Q.3579)**, **RGI/UIDAI 2024 Population**, **NFHS-5 Tobacco/Alcohol**, "
            "**DA&FW MPRNL Food Residues**, **CGWB Nitrate**, and **PGIMER Chandigarh**."
        )

        expo = load_expo_unified()
        states_16 = expo[expo["State"] != "ALL INDIA"].copy()
        india_rate = float(expo.loc[expo["State"] == "ALL INDIA", "Cancer_Rate_100k"].iloc[0])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Punjab Cancer Rate (2024)", "136.7 / 100k", "42,288 cases | 12.9% male tobacco")
        c2.metric("Haryana Cancer Rate (2024)", "106.3 / 100k", "32,513 cases | +5.4% (2022–24)")
        c3.metric("Kerala (Confounder Example)", "170.3 / 100k", "Low pesticide (0.20 kg/ha), older pop.")
        c4.metric("Sikkim (Small Organic State)", "80.7 / 100k", "0 synthetic NPK/pesticide; only 561 cases")

        st.markdown("---")
        st.markdown("### 1. 16-State Normalized Cancer Incidence Rate (2024, per 100,000)")
        st.write("Normalizing ICMR-NCRP case counts by RGI 2024 population eliminates raw-population distortion (where UP's 221,000 cases only look largest due to 23.8 crore population).")

        def _cancer_role(s):
            if s in ("Punjab", "Haryana"):
                return "Focus High-Input States"
            if s == "Kerala":
                return "Confounder Control (Aging/Screening)"
            if s == "Sikkim":
                return "Organic State (Sikkim)"
            return "Other Benchmark States"

        states_16["Role"] = states_16["State"].map(_cancer_role)
        sorted_c = states_16.sort_values("Cancer_Rate_100k")
        fig_rate = px.bar(
            sorted_c,
            x="Cancer_Rate_100k",
            y="State",
            orientation="h",
            color="Role",
            text=sorted_c["Cancer_Rate_100k"].round(1),
            hover_data={"Computed_Pest_kgha": ":.3f", "NPK_24_25": ":.1f", "Cancer_2024": ":,"},
            color_discrete_map={
                "Focus High-Input States": "#e34948",
                "Confounder Control (Aging/Screening)": "#eda100",
                "Organic State (Sikkim)": "#1baf7a",
                "Other Benchmark States": "#2a78d6",
            },
            labels={"Cancer_Rate_100k": "Estimated Cancer Cases per 100,000 Population (2024)", "State": ""},
            title="Cancer Incidence Rate per 100,000 Across 16 States (2024, ICMR-NCRP / RGI)"
        )
        fig_rate.add_vline(x=india_rate, line_dash="dash", line_color="#475569", annotation_text=f"All India (~{india_rate:.1f}/100k)")
        fig_rate.update_traces(textposition="outside", cliponaxis=False)
        show_chart(style_fig(fig_rate, 540))

        col_z, col_m = st.columns(2)
        with col_z:
            st.markdown("### 2. Zero-Baseline Cancer Trend (Punjab & Haryana)")
            ph_trend = pd.DataFrame({
                "Year": ["2022", "2023", "2024", "2022", "2023", "2024"],
                "State": ["Punjab", "Punjab", "Punjab", "Haryana", "Haryana", "Haryana"],
                "Cases": [40435, 41337, 42288, 30851, 31679, 32513],
            })
            fig_ph = px.bar(
                ph_trend,
                x="Year",
                y="Cases",
                color="State",
                barmode="group",
                text="Cases",
                color_discrete_map={"Punjab": "#e34948", "Haryana": "#eb6834"},
                title="Punjab & Haryana Cancer Cases (Strict Y-Axis = 0)"
            )
            fig_ph.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_ph.update_yaxes(rangemode="tozero", range=[0, 50000])
            show_chart(style_fig(fig_ph, 420))
            st.caption("Audit Note: Y-axis starts strictly at 0 (not 38,000) so Punjab's +4.6% rise (2022–24) is shown truthfully without visual exaggeration.")

        with col_m:
            st.markdown("### 3. Food Residue MRL Exceedance (DA&FW MPRNL)")
            mrl_df = load_mrl_residues().sort_values("Exceed_MRL_Pct")
            fig_mrl = px.bar(
                mrl_df,
                x="Exceed_MRL_Pct",
                y="Category",
                orientation="h",
                text=mrl_df["Exceed_MRL_Pct"].map(lambda v: f"{v:.1f}%"),
                hover_data=["Within_MRL_Pct", "Source"],
                color="Exceed_MRL_Pct",
                color_continuous_scale="YlOrRd",
                labels={"Exceed_MRL_Pct": "Samples Exceeding Legal MRL (%)", "Category": ""},
                title="Food Samples Above Legal Pesticide Residue Limit (MRL %)"
            )
            fig_mrl.update_traces(textposition="outside", cliponaxis=False)
            fig_mrl.update_layout(coloraxis_showscale=False)
            show_chart(style_fig(fig_mrl, 420))
            st.caption("97.2% of 86,401 national samples (2022–25) were within legal limits; confirms dietary exposure exists, not single-cause cancer proof.")

        st.markdown("---")
        st.markdown("### 4. Why State Correlation ≠ Single-Cause Proof (Confounder Analysis)")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_sc, r_pc = scatter_with_fit(
                states_16, "Computed_Pest_kgha", "Cancer_Rate_100k",
                "Computed Chemical Pesticide (kg/ha, 2022-23)",
                "Cancer Incidence Rate 2024 (per 100,000)",
                "Pesticide Intensity vs. Cancer Rate (Confounder Effect)"
            )
            show_chart(fig_sc)
            if r_pc is not None:
                st.info(f"{describe_r(r_pc, len(states_16))} Kerala (170.3/100k, low pesticide) & Telangana (high pesticide, moderate rate) demonstrate why ecological state data shows association/risk only.")

        with col_c2:
            conf_states = states_16[states_16["State"].isin(["Punjab", "Haryana", "Uttar Pradesh", "Maharashtra", "Bihar", "Kerala"])].copy()
            hm_cols = ["Urea_22_23", "Computed_Pest_kgha", "CGWB_Nitrate_Pct", "Male_Tobacco_Pct", "Male_Alcohol_Pct", "Cancer_Rate_100k"]
            hm_labels = ["Urea<br>(kg/ha)", "Pesticide<br>(kg/ha)", "CGWB Nitrate<br>(>45 mg/L %)", "Male Tobacco<br>(NFHS-5 %)", "Male Alcohol<br>(NFHS-5 %)", "Cancer Rate<br>(/100k)"]
            mat = conf_states[hm_cols].copy()
            norm_mat = (mat - mat.min()) / (mat.max() - mat.min()).replace(0, 1)
            raw_text = []
            for _, row in mat.iterrows():
                raw_text.append([
                    f"{row['Urea_22_23']:.0f}" if pd.notna(row['Urea_22_23']) else "n/a",
                    f"{row['Computed_Pest_kgha']:.2f}" if pd.notna(row['Computed_Pest_kgha']) else "n/a",
                    f"{row['CGWB_Nitrate_Pct']:.0f}%" if pd.notna(row['CGWB_Nitrate_Pct']) else "n/a",
                    f"{row['Male_Tobacco_Pct']:.1f}%" if pd.notna(row['Male_Tobacco_Pct']) else "n/a",
                    f"{row['Male_Alcohol_Pct']:.1f}%" if pd.notna(row['Male_Alcohol_Pct']) else "n/a",
                    f"{row['Cancer_Rate_100k']:.1f}" if pd.notna(row['Cancer_Rate_100k']) else "n/a",
                ])
            fig_hm = go.Figure(go.Heatmap(
                z=norm_mat.to_numpy(),
                x=hm_labels,
                y=conf_states["State"],
                text=raw_text,
                texttemplate="%{text}",
                colorscale="YlOrRd",
                xgap=3, ygap=3,
                showscale=False,
                hovertemplate="<b>%{y}</b><br>%{x}: %{text}<extra></extra>"
            ))
            fig_hm.update_yaxes(autorange="reversed")
            fig_hm.update_layout(title="Multi-Risk Confounder Profile (Normalized Color, Raw Values)")
            show_chart(style_fig(fig_hm, 460))

        st.markdown("---")
        st.markdown("### 5. Case Study: The Malwa Punjab 'Cancer Belt' & Survey Data")
        malwa_data = pd.DataFrame({
            "District / Region": [
                "Muktsar (Malwa)", "Mansa (Malwa)", "Bathinda (Malwa)",
                "Faridkot (Malwa)", "Punjab State Average", "SBS Nagar / Nawanshahr (Doaba - Low Chemical)"
            ],
            "Cases per 100,000": [136.3, 134.8, 125.8, 108.9, 90.0, 68.2],
            "Zone": ["Malwa (Heavy Chemical)"] * 4 + ["State Baseline", "Low Chemical Control"]
        })
        fig_malwa = px.bar(
            malwa_data, x="Cases per 100,000", y="District / Region", orientation="h",
            color="Zone", text="Cases per 100,000",
            color_discrete_map={"Malwa (Heavy Chemical)": "#b30000", "State Baseline": "#2a78d6", "Low Chemical Control": "#1baf7a"},
            title="District Cancer Survey in Punjab: Malwa Belt vs Low-Use Control (per 100,000)"
        )
        fig_malwa.update_traces(textposition="outside", cliponaxis=False)
        fig_malwa.update_yaxes(categoryorder="array", categoryarray=list(reversed(malwa_data["District / Region"])))
        fig_malwa.add_vline(x=90.0, line_dash="dash", line_color="#2a78d6", annotation_text="Survey Avg (90.0)")
        show_chart(style_fig(fig_malwa, 380))

        col_train1, col_train2 = st.columns(2)
        with col_train1:
            st.error("🚂 **PGIMER Chandigarh / PPCB Survey (183,243 people, 129 villages):**")
            st.write(
                "Talwandi Sabo (Malwa intensive cotton/wheat block) recorded **103.2/lakh** cancer prevalence vs **71/lakh** in Chamkaur Sahib, "
                "with heptachlor exceeding limits in tap & groundwater and higher DNA damage in exposed farmers (Punjabi Univ. Patiala)."
            )
        with col_train2:
            st.success("⚖️ **Judge-Proof Expo Conclusion:**")
            st.write(
                "Punjab & Haryana use **2.2x India's pesticide/ha** and **2.1–2.5x India's Urea/ha**, driving nitrate leaching & residue exposure. "
                "While state totals cannot prove single-cause causation (confounded by aging in Kerala & tobacco in UP/Bihar), integrated **INM + IPM (PM-PRANAM)** is an urgent preventive imperative."
            )


# ---------------------------------------------------------------------
# PAGE 4 (NEW): PESTICIDE, TOXICITY & BIO-IPM
# ---------------------------------------------------------------------
def page_pesticide():
    st.header("🧪 Pesticide Intensity, Toxicity & Bio-IPM Transition")
    st.write(
        "Reconciled chemical pesticide consumption (**2014-15 to 2024-25**, Glance 2025 + Parliament + Dataful), "
        "per-hectare intensity (**ICAR-NIAP ADR 2024** vs standardized GCA), **WHO/IARC/CIBRC bans**, and **Bio-Pesticide adoption**."
    )

    expo = load_expo_unified()
    states_16 = expo[expo["State"] != "ALL INDIA"].copy()
    hist = load_pest_history()
    tox = load_toxicity_table()
    bio = load_bio_pesticides()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("India NIAP Baseline", "0.277 kg/ha", "2022-23 technical grade / GCA")
    c2.metric("Punjab Intensity", "0.617 kg/ha", "2.23x India avg | 5,130 MT")
    c3.metric("Haryana Intensity", "0.621 kg/ha", "2.24x India avg | 4,066 MT")
    c4.metric("#1 Total Volume (UP)", "13,275 MT", "2023-24 (0.44 kg/ha intensity)")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Volume vs. Intensity",
        "10-Year Trend (2014–25)",
        "Fertilizer → Pesticide → Yield Cascade",
        "Toxicity Bans & Bio-Pesticides"
    ])

    with tab1:
        col_a, col_b = st.columns([3, 2])
        with col_a:
            fig_quad = px.scatter(
                states_16,
                x="Chem_Pest_MT_22_23",
                y="Computed_Pest_kgha",
                size="Cropped_Area_000ha",
                color="Zone",
                text="State",
                size_max=44,
                hover_name="State",
                hover_data={"Chem_Pest_MT_22_23": ":,.0f", "Computed_Pest_kgha": ":.3f", "Cropped_Area_000ha": ":,.0f"},
                labels={
                    "Chem_Pest_MT_22_23": "Total Chemical Pesticide Consumption 2022-23 (MT)",
                    "Computed_Pest_kgha": "Computed Intensity 2022-23 (kg/ha)"
                },
                title="Volume (MT) vs. Intensity (kg/ha) — Sized by Cropped Area"
            )
            fig_quad.update_traces(textposition="top center", marker=dict(line=dict(width=1.5, color="white")))
            fig_quad.add_hline(y=0.277, line_dash="dot", line_color="#e34948", annotation_text="ICAR-NIAP India Avg (0.277 kg/ha)")
            spread_labels(fig_quad)
            show_chart(style_fig(fig_quad, 500))

        with col_b:
            niap_df = pd.DataFrame({
                "Region": ["Haryana", "Punjab", "All India", "Madhya Pradesh"],
                "kg_ha": [0.621, 0.617, 0.277, 0.020],
                "Highlight": ["Focus (2.24x)", "Focus (2.23x)", "National Baseline", "Low-Use Benchmark (0.07x)"]
            }).sort_values("kg_ha")
            fig_niap = px.bar(
                niap_df, x="kg_ha", y="Region", orientation="h", color="Highlight",
                text=niap_df["kg_ha"].map(lambda v: f"{v:.3f}"),
                color_discrete_map={
                    "Focus (2.24x)": "#e34948", "Focus (2.23x)": "#eb6834",
                    "National Baseline": "#2a78d6", "Low-Use Benchmark (0.07x)": "#1baf7a"
                },
                labels={"kg_ha": "Technical-Grade kg / Gross Cropped Area (ha)", "Region": ""},
                title="Official ICAR-NIAP Table 4.6 (2022-23)"
            )
            fig_niap.update_traces(textposition="outside", cliponaxis=False)
            fig_niap.update_layout(showlegend=False)
            show_chart(style_fig(fig_niap, 320))

            st.warning(
                "**Methodology Guardrail (FAOSTAT Table B — Do Not Mix):**  \n"
                "FAOSTAT reports *active ingredient* estimates (**India 0.24** vs **World 2.49 kg a.i./ha** in 2024). "
                "Never rank FAOSTAT active-ingredient figures on the same chart as ICAR-NIAP technical-grade figures."
            )

    with tab2:
        year_cols = ["2014-15", "2015-16", "2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
        default_states = ["Uttar Pradesh", "Maharashtra", "Punjab", "Haryana", "Telangana", "West Bengal"]
        c_ctrl1, c_ctrl2 = st.columns([2, 1])
        with c_ctrl1:
            picked = st.multiselect("Select States", hist["State"].tolist(), default=default_states)
        with c_ctrl2:
            mode = st.radio("Metric View", ["Absolute Tonnage (MT)", "Indexed (2020-21 = 100)"], horizontal=True)

        if not picked:
            st.info("Select at least one state to display the trend.")
        else:
            sub = hist[hist["State"].isin(picked)].copy()
            long = sub.melt(id_vars=["State", "Quality_Note"], value_vars=year_cols, var_name="Year", value_name="MT")
            long["MT"] = pd.to_numeric(long["MT"], errors="coerce")
            if mode.startswith("Indexed"):
                base = long[long["Year"] == "2020-21"].set_index("State")["MT"]
                long["Value"] = long.apply(lambda r: (r["MT"] / base[r["State"]]) * 100 if pd.notna(r["MT"]) and r["State"] in base and base[r["State"]] > 0 else np.nan, axis=1)
                long = long[long["Year"].isin(["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"])]
                ylab = "Consumption Index (2020-21 = 100)"
                title = "5-Year Pesticide Direction (2020-21 = 100): Plateau vs. Growth"
            else:
                long["Value"] = long["MT"]
                ylab = "Chemical Pesticide Consumption (MT, Technical Grade)"
                title = "10-Year Chemical Pesticide Consumption Trend (2014-15 to 2024-25)"

            fig_line = px.line(
                long.dropna(subset=["Value"]),
                x="Year", y="Value", color="State", markers=True,
                hover_data={"Quality_Note": True},
                labels={"Value": ylab, "Year": "Fiscal Year"},
                title=title
            )
            if mode.startswith("Indexed"):
                fig_line.add_hline(y=100, line_dash="dot", line_color="#6b7686", annotation_text="2020-21 Baseline (100)")
            show_chart(style_fig(fig_line, 480))
            st.caption("Data Quality Fixes Applied: 2018-19 Tamil Nadu revised (462 → 1,901 MT) & Rajasthan revised (1,280 → 2,290 MT). Unverified 2024-25 jumps in Jharkhand (+194%) & HP (+85%) are flagged.")

    with tab3:
        x_choice = st.radio("Fertilizer Driver (X-axis)", ["Urea 2022-23 (kg/ha)", "NPK 2024-25 (kg/ha)"], horizontal=True)
        x_col = "Urea_22_23" if x_choice.startswith("Urea") else "NPK_24_25"
        col_l, col_r = st.columns(2)
        with col_l:
            fig_cas, r_cas = scatter_with_fit(
                states_16.dropna(subset=[x_col, "Computed_Pest_kgha", "Yield_24_25"]),
                x_col, "Computed_Pest_kgha",
                x_choice, "Computed Chemical Pesticide 2022-23 (kg/ha)",
                "Fertilizer Overuse → Higher Pesticide Intensity (Sized by Yield)",
                size="Yield_24_25"
            )
            show_chart(fig_cas)
            if r_cas is not None:
                st.info(describe_r(r_cas, len(states_16.dropna(subset=[x_col, "Computed_Pest_kgha"]))) + " Excess nitrogen promotes lush vegetative growth & higher pest vulnerability.")

        with col_r:
            yd = states_16.dropna(subset=["Yield_22_23", "Yield_24_25"]).sort_values("Yield_24_25")
            fig_db = go.Figure()
            for _, row in yd.iterrows():
                fig_db.add_trace(go.Scatter(
                    x=[row["Yield_22_23"], row["Yield_24_25"]],
                    y=[row["State"], row["State"]],
                    mode="lines", line=dict(color="#cbd5e1", width=3),
                    showlegend=False, hoverinfo="skip"
                ))
            fig_db.add_trace(go.Scatter(
                x=yd["Yield_22_23"], y=yd["State"], mode="markers", name="2022-23",
                marker=dict(color="#6b7686", size=10)
            ))
            fig_db.add_trace(go.Scatter(
                x=yd["Yield_24_25"], y=yd["State"], mode="markers", name="2024-25",
                marker=dict(color="#1baf7a", size=11)
            ))
            fig_db.update_layout(
                title="Foodgrain Yield Shift (2022-23 → 2024-25, kg/ha)",
                xaxis_title="Foodgrain Yield (kg/ha)", yaxis_title=""
            )
            show_chart(style_fig(fig_db, 460))

    with tab4:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            fig_sun = px.sunburst(
                tox,
                path=["Reg_Status", "WHO_Class", "IARC_Group", "Molecule"],
                color="Reg_Status",
                color_discrete_map={"BANNED": "#e34948", "RESTRICTED": "#eda100", "ALLOWED": "#2a78d6"},
                title="Key Molecules by CIBRC Status → WHO Hazard → IARC Group"
            )
            fig_sun.update_layout(margin=dict(l=10, r=10, t=55, b=10), height=470)
            show_chart(fig_sun)

        with col_t2:
            bio_sorted = bio.sort_values("Bio_Share_Pct")
            fig_bio = px.bar(
                bio_sorted,
                x="Bio_Share_Pct",
                y="State",
                orientation="h",
                text=bio_sorted["Bio_Share_Pct"].map(lambda v: f"{v:.1f}%"),
                color="Bio_Share_Pct",
                color_continuous_scale="YlGn",
                hover_data={"2018-19": ":,.0f", "Chem_2018_19": ":,.0f", "Insight": True},
                labels={"Bio_Share_Pct": "Bio-Pesticide Share of Total Pesticides (2018-19, %)", "State": ""},
                title="Bio-Pesticide Adoption Gap: Punjab (3.0%) & Haryana (9.3%) vs Leaders"
            )
            fig_bio.update_traces(textposition="outside", cliponaxis=False)
            fig_bio.update_layout(coloraxis_showscale=False)
            show_chart(style_fig(fig_bio, 470))

        st.markdown("#### CIB&RC Regulatory Bans & Toxicity Reference")
        show_table(tox[["Molecule", "Class_Use", "WHO_Class", "IARC_Group", "Reg_Status", "Gazette_Ref", "Policy_Note"]])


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
# PAGE 5: NPK HEATMAP & RISK EXPOSURE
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
            title=dict(text="State-wise NPK Density Heatmap (kg/km²)<br><sup>Values show kg/km²; colors show normalized nutrient intensity</sup>", x=0.5),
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
# PAGE 6: INDIA FERTILIZER & AGROCHEMICAL MAP
# ---------------------------------------------------------------------
def page_india_map():
    st.header("🗺️ India Agrochemical & Exposure Map")
    st.write("Geographic distribution of fertilizer density, chemical pesticide intensity, bio-pesticide share, and cancer rates across Indian states.")

    d = load_npk_dataset().copy()
    expo = load_expo_unified()[["State", "Computed_Pest_kgha", "Cancer_Rate_100k"]]
    bio = load_bio_pesticides()[["State", "Bio_Share_Pct"]]
    d = d.merge(expo, on="State", how="outer").merge(bio, on="State", how="outer")
    d = d[d["State"] != "ALL INDIA"].copy()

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
                "High Risk Nutrients Count (0-3)",
                "Chemical Pesticide Intensity (kg/ha, 2022-23)",
                "Cancer Incidence Rate (per 100k, 2024)",
                "Bio-Pesticide Share (%, 2018-19)"
            ]
        )
    with col2:
        map_style = st.selectbox("Map Style", ["OpenStreetMap (Detailed)", "Vector Geo (Clean Outline)"])
    with col3:
        bubble_scale = st.slider("Bubble Size", min_value=15, max_value=60, value=35)

    metric_col_map = {
        "Total N+P+K Density (kg/km²)": ("Total", ":,.0f", "YlOrRd"),
        "Nitrogen (N) Density (kg/km²)": ("N", ":,.0f", "YlOrRd"),
        "Phosphorus (P) Density (kg/km²)": ("P", ":,.0f", "YlOrRd"),
        "Potassium (K) Density (kg/km²)": ("K", ":,.0f", "YlOrRd"),
        "High Risk Nutrients Count (0-3)": ("High_count", ":.0f", "YlOrRd"),
        "Chemical Pesticide Intensity (kg/ha, 2022-23)": ("Computed_Pest_kgha", ":.3f", "YlOrRd"),
        "Cancer Incidence Rate (per 100k, 2024)": ("Cancer_Rate_100k", ":.1f", "YlOrRd"),
        "Bio-Pesticide Share (%, 2018-19)": ("Bio_Share_Pct", ":.1f", "YlGn"),
    }
    target_col, fmt, cscale = metric_col_map[metric]
    plot_d = d.dropna(subset=[target_col]).copy()
    plot_d["_size"] = plot_d[target_col].clip(lower=0.01)

    hover_dict = {
        target_col: fmt,
        "lat": False,
        "lon": False,
        "_size": False,
    }

    if map_style.startswith("OpenStreet"):
        map_kwargs = dict(
            data_frame=plot_d,
            lat="lat",
            lon="lon",
            text="State",
            size="_size",
            color=target_col,
            size_max=bubble_scale,
            color_continuous_scale=cscale,
            hover_name="State",
            hover_data=hover_dict,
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
            plot_d,
            lat="lat",
            lon="lon",
            text="State",
            size="_size",
            color=target_col,
            size_max=bubble_scale,
            color_continuous_scale=cscale,
            hover_name="State",
            hover_data=hover_dict,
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
        spread_labels(fig, 11)
        fig.update_layout(
            height=650,
            margin=dict(l=10, r=10, t=50, b=10),
            font=dict(size=13)
        )

    show_chart(fig)

    c1, c2, c3 = st.columns(3)
    top_state = plot_d.loc[plot_d[target_col].idxmax()]
    low_state = plot_d.loc[plot_d[target_col].idxmin()]
    val_fmt = "{:,.2f}" if target_col == "Computed_Pest_kgha" else "{:,.1f}" if target_col in ("Cancer_Rate_100k", "Bio_Share_Pct") else "{:,.0f}"

    c1.metric("Highest in Selected Metric", top_state["State"], val_fmt.format(top_state[target_col]))
    c2.metric("Lowest in Selected Metric", low_state["State"], val_fmt.format(low_state[target_col]))
    c3.metric("States Plotted", f"{len(plot_d)} States")


# ---------------------------------------------------------------------
# PAGE 7: HYPOTHESIS TEST (fertilizer - pesticide - nitrate - cancer)
# ---------------------------------------------------------------------
HT_ALPHA = 0.05

HT_PREDICTORS = {
    "Fertilizer (Urea+DAP, kg/ha)": "fert",
    "Computed Pesticide (kg/ha)": "pest",
    "CGWB Nitrate (>45 mg/L %)": "nitrate",
    "NPK 2024-25 (kg/ha)": "npk",
    "Male Tobacco % (NFHS-5)": "tobacco",
    "Male Alcohol % (NFHS-5)": "alcohol",
}
HT_DEFAULT_PREDICTORS = [
    "Fertilizer (Urea+DAP, kg/ha)",
    "Computed Pesticide (kg/ha)",
    "CGWB Nitrate (>45 mg/L %)",
]


def ht_verdict(p):
    return "Significant: null hypothesis rejected" if p < HT_ALPHA else "Not significant: null hypothesis cannot be rejected"


def ht_compute_pair(d, x, y):
    """Return filtered dataframe and (n, r, p, rho, p_s) for a bivariate correlation test."""
    from scipy import stats
    sub = d[["State", x, y]].dropna()
    n = len(sub)
    if n < 5 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
        return sub, n, None, None, None, None
    r, p = stats.pearsonr(sub[x], sub[y])
    rho, p_s = stats.spearmanr(sub[x], sub[y])
    return sub, n, float(r), float(p), float(rho), float(p_s)


def ht_pair(d, x, y, xlabel, ylabel, title, null_text, caution_note=None):
    """One correlation test (Pearson + Spearman) with a scatter plot and a plain-language result."""
    sub, n, r, p, rho, p_s = ht_compute_pair(d, x, y)
    st.markdown(f"#### {title}")
    st.write(f"**Null hypothesis (H0):** {null_text}  \n**Alternative (H1):** there is a relationship.")
    if n < 5 or r is None:
        st.info(f"Only {n} states have varying paired values. At least 5 are needed (10 or more is better), so the test is skipped.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("States used (n)", n)
    c2.metric("Pearson r", f"{r:+.3f}", f"p = {p:.4f}", delta_color="off")
    c3.metric("Spearman rho", f"{rho:+.3f}", f"p = {p_s:.4f}", delta_color="off")
    fig, _ = scatter_with_fit(sub, x, y, xlabel, ylabel, title)
    show_chart(fig)
    (st.success if p < HT_ALPHA else st.info)(f"Pearson test: {ht_verdict(p)} (alpha = {HT_ALPHA}).")
    if r < 0:
        st.warning("The relationship is negative: when the first value is higher, the second tends to be lower.")
    if n < 10:
        msg = f"Small-sample caution (n = {n} < 10): limited statistical power; treat as exploratory evidence only."
        if caution_note:
            msg += f" {caution_note}"
        st.warning(msg)
    elif caution_note:
        st.info(caution_note)


def ht_build_scorecard(data, exclude_outliers=False):
    """Build a 5-second summary scorecard across all hypothesis pairs."""
    no_ks = data[~data["State"].isin(["Kerala", "Sikkim"])] if exclude_outliers else data
    suffix = " (excl. Kerala & Sikkim)" if exclude_outliers else ""
    specs = [
        ("H0a: Fertilizer (Urea+DAP) vs Pesticide", data, "fert", "pest",
         "Agronomic cascade: heavy N use aligns with higher spraying"),
        ("H0b: Fertilizer (NPK 2024-25) vs Yield", data, "npk", "yield25",
         "Food-security benefit: higher NPK aligns with higher yield"),
        ("H1a: Fertilizer (Urea+DAP) vs Nitrate", data, "fert", "nitrate",
         "Small n; arid/low-recharge states (Raj/Kar) confound state totals"),
        ("H1b: CGWB Nitrate vs Cancer Rate", data, "nitrate", "cancer",
         "Small n; state-level nitrate alone does not predict cancer rate"),
        (f"H2: Fertilizer (Urea+DAP) vs Cancer{suffix}", no_ks, "fert", "cancer",
         "Null holds at state level; ecological data != single-cause proof"),
        (f"H4: Computed Pesticide vs Cancer{suffix}", no_ks, "pest", "cancer",
         "p >= 0.05; ecological state data cannot isolate single-cause cancer"),
        ("H5a: Male Tobacco % vs Cancer Rate", data, "tobacco", "cancer",
         "n=6 small-sample caution; UP/Bihar (44-49% tobacco) vs Kerala/Punjab"),
        ("H5b: Male Alcohol % vs Cancer Rate", data, "alcohol", "cancer",
         "n=6 small-sample caution; positive direction, non-significant at p<0.05"),
    ]
    rows = []
    for label, frame, x, y, note in specs:
        _, n, r, p, rho, _ = ht_compute_pair(frame, x, y)
        if r is None:
            rows.append({
                "Hypothesis": label,
                "n (states)": n,
                "Pearson r": "n/a",
                "Spearman rho": "n/a",
                "p-value": "n/a",
                "Result (α = 0.05)": "Skipped (n < 5)",
                "Interpretation": note,
            })
        else:
            rows.append({
                "Hypothesis": label,
                "n (states)": n,
                "Pearson r": f"{r:+.3f}",
                "Spearman rho": f"{rho:+.3f}",
                "p-value": f"{p:.4f}",
                "Result (α = 0.05)": "Reject H0 (Significant)" if p < HT_ALPHA else "Fail to reject H0",
                "Interpretation": note,
            })
    return pd.DataFrame(rows)


def ht_regression(d):
    """Flexible multiple OLS regression with Adjusted R^2 and t-tests, using numpy and scipy only."""
    from scipy import stats
    st.markdown("#### H3: Multiple Regression — Controlling for Co-Factors Simultaneously")
    st.write(
        "**Model:** cancer rate = intercept + Σ(b_i × predictor_i)  \n"
        "**Null hypothesis (H0):** b_i = 0 for each predictor once the other selected predictors are held constant."
    )
    available = [label for label, col in HT_PREDICTORS.items() if col in d.columns and d[col].notna().sum() >= 5]
    defaults = [label for label in HT_DEFAULT_PREDICTORS if label in available]
    picked_labels = st.multiselect(
        "Select OLS predictors",
        options=available,
        default=defaults,
        key="ht_ols_predictors",
    )
    if not picked_labels:
        st.info("Select at least one predictor to run OLS regression.")
        return

    pred_cols = [HT_PREDICTORS[lbl] for lbl in picked_labels]
    dd = d[["State", "cancer"] + pred_cols].dropna()
    n = len(dd)
    k = len(pred_cols)
    min_n = k + 4
    if n < min_n:
        st.info(
            f"Only {n} states have complete values across all {k} selected predictors "
            f"(need n ≥ len(predictors) + 4 = {min_n}). Deselect sparser predictors to run."
        )
        return

    X = np.column_stack([np.ones(n), dd[pred_cols].to_numpy(dtype=float)])
    y = dd["cancer"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - X.shape[1]
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    sigma2 = sse / dof
    se = np.sqrt(np.maximum(np.diag(sigma2 * np.linalg.pinv(X.T @ X)), 0.0))
    tvals = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    pvals = 2 * (1 - stats.t.cdf(np.abs(tvals), dof))
    r2 = 1.0 - (sse / sst) if sst > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof

    c1, c2, c3 = st.columns(3)
    c1.metric("States used (n)", n)
    c2.metric("R-squared (R²)", f"{r2:.3f}")
    c3.metric("Adjusted R²", f"{adj_r2:.3f}")

    table = pd.DataFrame({
        "Term": ["Intercept"] + picked_labels,
        "Coefficient": beta.round(4),
        "Std. error": se.round(4),
        "t": tvals.round(2),
        "p-value": pvals.round(4),
        "Significant (α=0.05)": ["—" if i == 0 else ("Yes" if p < HT_ALPHA else "No") for i, p in enumerate(pvals)],
    })
    show_table(table)
    if adj_r2 < 0:
        st.info(
            f"Adjusted R² ({adj_r2:.3f}) is negative/near zero despite R² = {r2:.3f}, confirming that with n = {n} states "
            "the selected predictors do not meaningfully explain cross-state cancer variation once degrees of freedom are penalized."
        )
    else:
        sig_terms = [lbl for lbl, p in zip(picked_labels, pvals[1:]) if p < HT_ALPHA]
        if sig_terms:
            st.success("Significant predictor(s) at α = 0.05: " + ", ".join(sig_terms))
        else:
            st.info("No individual predictor is statistically significant at α = 0.05 after controlling for the others.")


def page_hypothesis():
    st.header("🧪 Hypothesis Test: Fertilizer, Pesticide, Nitrate, Yield & Cancer")
    st.write(
        "Runs live Pearson, Spearman & OLS tests immediately on startup using pre-loaded reconciled data for 16 benchmark states "
        "(Urea 2022-23, NPK 2024-25, Foodgrain Yield 2024-25, Computed Pesticide 2022-23, ICMR-NCRP Cancer Rate 2024, "
        "CGWB Nitrate >45 mg/L %, and NFHS-5 Tobacco/Alcohol %)."
    )
    st.warning("Ecological state-level tests show association only—not single-cause proof.")
    try:
        import scipy  # noqa: F401
    except ImportError:
        st.error("This page needs the scipy library. Install it once with: pip install scipy")
        return

    expo = load_expo_unified()
    data = expo[expo["State"] != "ALL INDIA"][[
        "State", "Urea_22_23", "DAP_22_23", "NPK_24_25", "Yield_24_25",
        "Computed_Pest_kgha", "Cancer_Rate_100k", "Male_Tobacco_Pct",
        "Male_Alcohol_Pct", "CGWB_Nitrate_Pct"
    ]].copy()
    data["fert"] = data["Urea_22_23"] + data["DAP_22_23"]
    data = data.rename(columns={
        "NPK_24_25": "npk",
        "Yield_24_25": "yield25",
        "Computed_Pest_kgha": "pest",
        "Cancer_Rate_100k": "cancer",
        "Male_Tobacco_Pct": "tobacco",
        "Male_Alcohol_Pct": "alcohol",
        "CGWB_Nitrate_Pct": "nitrate",
    })

    # Merge any additional state nitrate/fertilizer/yield data from the Excel workbook if available
    t = load_all(file_path)
    if "Fertilizer_Per_Hectare" in t and "Groundwater_Nitrate" in t:
        per_ha = t["Fertilizer_Per_Hectare"]
        per_ha = per_ha[~per_ha["State"].str.upper().eq("ALL INDIA")][
            ["State", "UreaPlusDAP_kg_ha_2022_23", "NPK_kg_ha_2024_25"]
        ].rename(columns={"UreaPlusDAP_kg_ha_2022_23": "fert_xl", "NPK_kg_ha_2024_25": "npk_xl"})
        gw = t["Groundwater_Nitrate"][["State", "Pct_samples_above_45mgL"]].rename(columns={"Pct_samples_above_45mgL": "nitrate_xl"})
        data = data.merge(per_ha, on="State", how="outer").merge(gw, on="State", how="outer")
        data["fert"] = data["fert"].fillna(data["fert_xl"])
        data["npk"] = data["npk"].fillna(data["npk_xl"])
        data["nitrate"] = data["nitrate"].fillna(data["nitrate_xl"])

    exclude_outliers_top = bool(st.session_state.get("ht_exclude_outliers", False))

    tab_score, tab_h0a, tab_h0b, tab_h1, tab_h24, tab_h5, tab_h3 = st.tabs([
        "5-Second Scorecard",
        "H0a: Fertilizer → Pesticide",
        "H0b: Fertilizer → Yield",
        "H1a & H1b: Nitrate Link",
        "H2 & H4: Cancer (Sensitivity)",
        "H5: Tobacco & Alcohol",
        "H3: Multiple Regression",
    ])

    with tab_score:
        st.subheader("5-Second Hypothesis Scorecard")
        if exclude_outliers_top:
            st.caption("Active filter: Excluding Kerala (likely ageing/registry effect) & Sikkim (small organic state) from H2 & H4.")
        show_table(ht_build_scorecard(data, exclude_outliers=exclude_outliers_top))
        with st.expander("How to read this page"):
            st.markdown(
                "- **Scorecard:** Summarizes the statistical verdict across all hypotheses at a glance.\n"
                "- **p-value:** Below 0.05 means the pattern is unlikely due to chance alone, so H0 is rejected.\n"
                "- **Pearson r & Spearman rho:** Linear vs. rank correlation from -1 to +1.\n"
                "- **Confounder Sensitivity Toggle (in H2 & H4 tab):** Excludes Kerala (likely ageing/screening effect, 170.3/100k) and Sikkim (small organic state, 80.7/100k) live.\n"
                "- **Adjusted R² (in H3 tab):** Penalizes R² for small sample sizes (n) and multiple predictors so small-n regressions are not overstated."
            )

    with tab_h0a:
        ht_pair(
            data, "fert", "pest",
            "Urea + DAP applied, 2022-23 (kg/ha)",
            "Computed Chemical Pesticide (kg/ha, 2022-23)",
            "H0a: Fertilizer intensity vs Chemical Pesticide intensity",
            "fertilizer intensity and pesticide intensity are unrelated.",
        )

    with tab_h0b:
        ht_pair(
            data, "npk", "yield25",
            "NPK applied, 2024-25 (kg/ha)",
            "Foodgrain Yield, 2024-25 (kg/ha)",
            "H0b: Fertilizer intensity (NPK) vs Foodgrain Yield (2024-25)",
            "fertilizer intensity and foodgrain yield are unrelated.",
            caution_note="Confirms the food-security benefit link alongside diminishing marginal returns in Punjab/Haryana.",
        )

    with tab_h1:
        ht_pair(
            data, "fert", "nitrate",
            "Urea + DAP applied, 2022-23 (kg/ha)",
            "Groundwater samples above 45 mg/L nitrate (%)",
            "H1a: Fertilizer per hectare vs unsafe groundwater nitrate",
            "fertilizer use and unsafe groundwater nitrate are unrelated.",
        )
        st.markdown("---")
        ht_pair(
            data, "nitrate", "cancer",
            "Groundwater samples above 45 mg/L nitrate (%)",
            "Cancer rate per 100,000 (2024)",
            "H1b: Unsafe groundwater nitrate vs cancer rate",
            "unsafe groundwater nitrate and cancer rate are unrelated.",
        )

    with tab_h24:
        exclude_outliers = st.checkbox(
            "Exclude Confounder Outliers (Kerala ageing/registry effect & Sikkim small organic state)",
            key="ht_exclude_outliers",
        )
        cancer_df = data[~data["State"].isin(["Kerala", "Sikkim"])] if exclude_outliers else data
        outlier_tag = " [Excl. Kerala & Sikkim]" if exclude_outliers else ""

        ht_pair(
            cancer_df, "fert", "cancer",
            "Urea + DAP applied, 2022-23 (kg/ha)",
            "Cancer rate per 100,000 (2024)",
            f"H2: Fertilizer per hectare vs cancer rate{outlier_tag}",
            "fertilizer use and cancer rate are unrelated.",
        )
        st.markdown("---")
        ht_pair(
            cancer_df, "pest", "cancer",
            "Computed Chemical Pesticide (kg/ha, 2022-23)",
            "Cancer rate per 100,000 (2024)",
            f"H4: Chemical Pesticide intensity vs cancer rate{outlier_tag}",
            "state pesticide intensity and cancer rate are unrelated.",
            caution_note="Toggle the confounder checkbox above to see how Kerala (170.3/100k, 0.20 kg/ha pesticide) and Sikkim shift r, rho, and p while ecological state data remains non-conclusive (p >= 0.05).",
        )

    with tab_h5:
        ht_pair(
            data, "tobacco", "cancer",
            "NFHS-5 Male Tobacco Use (%)",
            "Cancer rate per 100,000 (2024)",
            "H5a: NFHS-5 Male Tobacco (%) vs cancer rate",
            "male tobacco prevalence and state cancer rate are unrelated.",
            caution_note="Only 6 states have NFHS-5 tobacco data, and the sign is NEGATIVE (more tobacco, lower cancer rate). This must NOT be read as tobacco being protective: the cancer figures are modelled estimates (not counted cases), crude rather than age-adjusted, and states differ in age structure, screening and registry coverage (UP and Bihar: 44-49% tobacco; Punjab and Kerala: 13-17%). Treat it as a data limitation, not a finding.",
        )
        st.markdown("---")
        ht_pair(
            data, "alcohol", "cancer",
            "NFHS-5 Male Alcohol Use (%)",
            "Cancer rate per 100,000 (2024)",
            "H5b: NFHS-5 Male Alcohol (%) vs cancer rate",
            "male alcohol prevalence and state cancer rate are unrelated.",
            caution_note="Punjab (22.8%) & Kerala (19.9%) lead the 6-state NFHS-5 benchmark subset, reinforcing multi-factor confounding.",
        )

    with tab_h3:
        ht_regression(data)


# ---------------------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------------------
NAV_HOME = "🏠 Home"
NAV_PESTICIDE = "🧪 Pesticide, Toxicity & Bio-IPM"
NAV_MAP = "🗺️ India Agrochemical Map"
NAV_HEATMAP = "🔥 NPK Hotspot Heatmap"
NAV_QUALITY = "🩺 Food Quality, Cancer & MRL"
NAV_STATES = "⚔️ State Showdown"
NAV_AREA = "🌾 Land vs Fertilizer"
NAV_YIELD = "📈 Does Fertilizer Boost Yield?"
NAV_HYPO = "📊 Hypothesis Test"

SOURCES = [
    ("Chemical & Bio Pesticides by state (2014–19, incl. revised TN 1,901 & Raj 2,290 MT)",
     "Lok Sabha Starred Q.215 (3 Dec 2019), MoA&FW",
     "Lok Sabha reply 215", "https://eparlib.nic.in/bitstream/123456789/957558/1/AS215.pdf"),
    ("Chemical Pesticides (2019–25 MT technical grade)",
     "Dept. of Chemicals & Petrochemicals, Glance 2025 Table 5A & Parliament Replies",
     "Glance 2025 PDF", "https://chemicals.gov.in/sites/default/files/inline-files/Glance-2025_1.pdf"),
    ("Pesticide use per hectare (ICAR-NIAP Table 4.6, 2022-23)",
     "ICAR-NIAP Agricultural Development Report 2024",
     "ICAR-NIAP ADR 2024", "https://niap.res.in/pdf/publication/books/ADR%202024-25.pdf"),
    ("Total Cropped Area by State ('000 ha)",
     "Lok Sabha Unstarred Q.1254 (30 Jul 2024), MoA&FW",
     "Lok Sabha reply 1254", "https://eparlib.nic.in/bitstream/123456789/2978346/1/AU1254_upSJWD.pdf"),
    ("State-wise use of urea, DAP, MOP and NPK fertilizer (2018-19 to 2022-23)",
     "Lok Sabha Unstarred Question 2118 & 2284 (15 Dec 2023), Dept. of Fertilizers",
     "Lok Sabha reply 2284", "https://eparlib.nic.in/bitstream/123456789/2973369/1/AU2284.pdf"),
    ("Foodgrain yield and NPK per hectare by state (2004-05 to 2024-25)",
     "Reserve Bank of India, Handbook of Statistics on Indian States (Tables 84 & 88)",
     "RBI Handbook 2024-25",
     "https://website.rbi.org.in/web/rbi/-/press-releases/rbi-releases-handbook-of-statistics-on-indian-states-2024-25-"),
    ("Estimated Cancer Incidence (2022–24, 16 benchmark states + India)",
     "ICMR-NCRP via Lok Sabha Unstarred Q.3579 (13 Mar 2026)",
     "Lok Sabha reply 3579", "https://sansad.in/getFile/loksabhaquestions/annex/187/AU3579_bP0AP1.pdf?source=pqals"),
    ("Groundwater nitrate by state (share of samples above 45 mg/L). UP and Bihar use the official CGWB figures in the Lok Sabha replies of 13 Feb 2025; other states come from the project workbook",
     "Central Ground Water Board (CGWB), Ministry of Jal Shakti",
     "CGWB Report", "https://cgwb.gov.in"),
    ("Tobacco & alcohol confounders (NFHS-5, 2019–21) & CIBRC bans (2018 / 2023)",
     "MoHFW DHS / NFHS-5 & Directorate of Plant Protection (PPQS)",
     "PPQS Portal", "https://ppqs.gov.in"),
]


def goto(label):
    st.session_state["nav"] = label


def sources_table():
    lines = ["| Data used in this project | Where it came from | Link |", "|---|---|---|"]
    for what, where, link_text, url in SOURCES:
        link = f"[{link_text}]({url})" if url else "Compiled by the team"
        lines.append(f"| {what} | {where} | {link} |")
    return "\n".join(lines)


def page_home():
    st.header("🌾 Agrochemicals, Crop Yield & Public Health in India")
    st.write(
        "Reconciled dashboard combining **Fertilizer Use**, **Chemical & Bio-Pesticides**, **Foodgrain Yield**, "
        "**Food MRL & Groundwater Nitrate**, and **ICMR-NCRP Cancer Rates with Confounders**."
    )

    d = load_npk_dataset()
    expo = load_expo_unified()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("States on the map", len(d))
    c2.metric("Punjab / Haryana Pesticide", "0.617 / 0.621 kg/ha", "2.2x India avg (0.277 kg/ha)")
    top = d.loc[d["Total"].idxmax()]
    c3.metric("Heaviest NPK density", top["State"], f"{top['Total']:,.0f} kg/km²", delta_color="off")
    c4.metric("16-State Cancer Benchmarks", "136.7 vs 80.7 / 100k", "Punjab vs Sikkim (Kerala 170.3); estimated, crude rates")

    st.subheader("What can you explore?")
    cards = [
        (NAV_MAP, "Interactive India map for NPK density, pesticide intensity, bio-share & cancer rates."),
        (NAV_HEATMAP, "A heatmap of nitrogen, phosphorus and potassium use per square kilometre."),
        (NAV_PESTICIDE, "Volume vs intensity, 10-year trends, Urea→Pesticide cascade, CIBRC bans & Bio-IPM share."),
        (NAV_QUALITY, "16-state cancer rates, zero-baseline trend, NFHS-5 confounder heatmap & food MRL residues."),
        (NAV_STATES, "Which states harvest the most, use the most fertilizer, and show warning signs?"),
        (NAV_HYPO, "Live Pearson & Spearman statistical tests across fertilizer, pesticide, nitrate & cancer."),
    ]
    for row in (cards[:3], cards[3:]):
        cols = st.columns(3)
        for col, (label, text) in zip(cols, row):
            with col, st.container(border=True):
                st.markdown(f"**{label}**")
                st.write(text)
                st.button("Open", key="open_" + label, on_click=goto, args=(label,))

    st.subheader("Where the data came from")
    st.markdown(sources_table())


# --------------------------------
# SIDEBAR NAVIGATION
# --------------------------------
PAGES = {
    NAV_HOME: page_home,
    NAV_MAP: page_india_map,
    NAV_HEATMAP: page_heatmap,
    NAV_PESTICIDE: page_pesticide,
    NAV_QUALITY: page_quality,
    NAV_STATES: page_states,
    NAV_AREA: page_area,
    NAV_YIELD: page_yield,
    NAV_HYPO: page_hypothesis,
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
export_df = df.drop_duplicates() if not df.empty else load_expo_unified()
st.sidebar.download_button(
    label="Download Reconciled Matrix (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8"),
    file_name="agrochemical_reconciled_matrix.csv",
    mime="text/csv"
)
