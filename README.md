# Indian-Fertilizer-Explorer
# Indian Fertilizer Explorer

A data analytics dashboard for assessing fertilizer usage patterns and agricultural productivity across Indian states.

**Created by:** Mayank Dwivedi and Om Singh

## What it does

The dashboard puts fertilizer use, crop yield, groundwater nitrate and nutrient balance side by side for Indian states, using public government and research data. It has seven pages:

- **Home:** summary figures, page cards and a table of data sources with links
- **State Showdown:** yield, fertilizer use and warning signs by state
- **Land vs Fertilizer:** cropped area against total and per-hectare fertilizer use
- **Does Fertilizer Boost Yield?:** fertilizer per hectare against yield, with correlation
- **Food Quality & Health:** grain and soil quality, nutrient imbalance, groundwater nitrate and health studies
- **NPK Hotspot Heatmap:** nitrogen, phosphorus and potassium use per square kilometre
- **India Fertilizer Map:** bubble map of fertilizer density and exposure risk

## Built with

Python, pandas, NumPy, Plotly, Streamlit and openpyxl.

## How to run

1. Install Python 3.
2. Install the libraries:

   ```
   pip install -r requirements.txt
   ```

3. Put the Excel workbook `Fertilizer_Yield_Health_Datasets final.xlsx` in the same folder as the script (the script also accepts `Fertilizer_Yield_Health_Datasets.xlsx`).
4. Start the dashboard:

   ```
   streamlit run indian_fertilizer_explorer.py
   ```

The dashboard opens in your web browser.

## Data sources

Lok Sabha replies from the Department of Fertilizers, the RBI Handbook of Statistics on Indian States 2024-25, Central Ground Water Board reports and ICAR-NIAP Policy Brief 75. Full links are on the Home page of the dashboard.

## Limitations

- Cropped area is derived from fertilizer used divided by fertilizer per hectare, not measured.
- Crop quality data is national only.
- A correlation does not prove that fertilizer causes a change in yield.
- A warning sign means a state is above the all-India figure, not a measured amount of harm.
