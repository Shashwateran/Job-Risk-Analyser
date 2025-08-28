# app.py
# Practical AI Automation Risk by Occupation (US) — Streamlit app
# ----------------------------------------------------------------
# A project by Shashwat
#
# To run:
#   python -m venv .venv
#   source .venv/bin/activate  (Windows: .venv\Scripts\activate)
#   pip install streamlit pandas numpy openpyxl altair
#   streamlit run app.py

import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# --------------------------
# SETTINGS: file locations
# --------------------------
DATA_DIR = "data"

# Adjust these names if yours are different
BLS_FILE = os.path.join(DATA_DIR, "bls_table_1_2.xlsx")
ONET_FILE = os.path.join(DATA_DIR, "onet_db_29_3.xlsx")
AIOE_FILE = os.path.join(DATA_DIR, "AIOE_DataAppendix.xlsx")

# --------------------------
# Streamlit page config
# --------------------------
st.set_page_config(
    page_title="AI Automation Risk Analyzer",
    layout="wide"
)

# --- PERSONAL LINKS & STYLING ---
st.markdown("""
<style>
.social-links {
    position: absolute;
    top: 10px;
    right: 15px;
    display: flex;
    gap: 15px;
}
.social-links a {
    color: #888;
    font-size: 1.2rem;
    transition: color 0.2s;
}
.social-links a:hover {
    color: #FF4B4B;
}
.title-container {
    display: flex;
    align-items: baseline;
    gap: 15px;
}
.subtitle {
    font-size: 0.9rem;
    font-weight: 400;
    color: #888;
    margin-top: -10px;
}
/* Card Styles */
.card {
    background-color: #222;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    border: 1px solid #444;
    height: 100%;
}
.card-icon {
    font-size: 2.5rem;
    color: #FF4B4B;
    margin-bottom: 10px;
}
.card-title {
    font-size: 1.1rem;
    font-weight: 500;
    margin-bottom: 15px;
    height: 60px; /* Increased height to fit 3 lines */
    display: -webkit-box;
    -webkit-line-clamp: 3; /* Limit to 3 lines */
    -webkit-box-orient: vertical;
    overflow: hidden;
    text-overflow: ellipsis;
}
.card-risk {
    font-size: 2.2rem;
    font-weight: bold;
    color: #FF4B4B;
}
.card-risk small {
    font-size: 1.2rem;
}
.card-rank {
    font-size: 0.9rem;
    color: #888;
    margin-top: 5px;
}
</style>
<div class="social-links">
    <a href="https://www.linkedin.com/in/shashwat-a92a7032a/" target="_blank" title="LinkedIn"><i class="fab fa-linkedin"></i></a>
    <a href="https://github.com/Shashwateran?tab=repositories" target="_blank" title="GitHub"><i class="fab fa-github"></i></a>
    <a href="https://shashwateran.github.io/" target="_blank" title="Portfolio"><i class="fas fa-globe"></i></a>
</div>
""", unsafe_allow_html=True)
# Font Awesome for icons
st.markdown('<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.2.0/css/all.min.css"/>', unsafe_allow_html=True)


# --------------------------
# Main App Title
# --------------------------
st.markdown("""
<div class="title-container">
    <h1>AI Automation Risk Analyzer</h1>
    <p class="subtitle">A Project by Shashwat</p>
</div>
""", unsafe_allow_html=True)
st.caption("Sources: BLS Employment Projections, O*NET 29.3, AIOE (Felten–Raj–Seamans). Employment figures are in thousands.")


# --------------------------
# Helpers
# --------------------------
def clean_soc(code: str) -> str:
    """Normalize SOC codes to 'NN-NNNN'."""
    if pd.isna(code): return np.nan
    s = str(code).strip()
    s = re.sub(r"\.\d+$", "", s)
    digits = re.sub(r"[^\d]", "", s)
    if len(digits) >= 6: return f"{digits[:2]}-{digits[2:6]}"
    if re.match(r"^\d{2}-\d{4}$", s): return s
    return np.nan

def minmax(series: pd.Series) -> pd.Series:
    """Safe 0–1 min-max normalization."""
    s = pd.to_numeric(series, errors="coerce")
    lo, hi = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or lo == hi:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)

def get_job_icon(title: str) -> str:
    """Returns a Font Awesome icon class based on keywords in the job title."""
    title = title.lower()
    icon_map = {
        "medical": "fa-user-md", "nurse": "fa-user-nurse", "doctor": "fa-user-md", "surgeon": "fa-user-md",
        "teacher": "fa-chalkboard-teacher", "educator": "fa-chalkboard-teacher", "instructor": "fa-chalkboard-teacher",
        "engineer": "fa-cogs", "developer": "fa-code", "software": "fa-code", "programmer": "fa-code",
        "accountant": "fa-calculator", "financial": "fa-chart-line",
        "artist": "fa-paint-brush", "designer": "fa-drafting-compass",
        "driver": "fa-truck", "pilot": "fa-plane",
        "cook": "fa-utensils", "chef": "fa-utensils",
        "lawyer": "fa-gavel", "judge": "fa-gavel", "legal": "fa-gavel",
        "writer": "fa-pen-nib", "author": "fa-pen-nib", "editor": "fa-pen-nib",
        "cashier": "fa-cash-register", "clerk": "fa-file-alt",
        "analyst": "fa-search-dollar",
        "manager": "fa-user-tie",
        "scientist": "fa-flask"
    }
    for keyword, icon in icon_map.items():
        if keyword in title:
            return icon
    return "fa-briefcase" # Default icon

# --------------------------
# Load & clean data (simplified to load only necessary columns)
# --------------------------
@st.cache_data(show_spinner="Loading Occupational Data...")
def load_all_data():
    """Loads and merges all necessary data sources."""
    # --- BLS Data ---
    if not os.path.exists(BLS_FILE):
        st.error(f"BLS file not found: {BLS_FILE}"); st.stop()
    bls_df = pd.read_excel(BLS_FILE)
    bls_df.columns = [str(c).strip() for c in bls_df.columns]
    bls = bls_df[["soc_code", "2023 National Employment Matrix title", "Employment, 2023", "Employment, 2033"]].copy()
    bls.rename(columns={
        "soc_code": "soc_2018",
        "2023 National Employment Matrix title": "bls_title",
        "Employment, 2023": "emp_base",
        "Employment, 2033": "emp_proj"
    }, inplace=True)
    bls["soc_2018"] = bls["soc_2018"].apply(clean_soc)
    bls["emp_base"] = pd.to_numeric(bls["emp_base"], errors="coerce")
    bls["emp_proj"] = pd.to_numeric(bls["emp_proj"], errors="coerce")
    bls = bls.dropna(subset=["soc_2018"]).drop_duplicates(subset=["soc_2018"])
    bls["emp_growth_pct"] = (bls["emp_proj"] - bls["emp_base"]) / bls["emp_base"]

    # --- O*NET Data ---
    if not os.path.exists(ONET_FILE):
        st.error(f"O*NET bundle not found: {ONET_FILE}"); st.stop()
    xls = pd.ExcelFile(ONET_FILE)
    occ_sheet = next((s for s in xls.sheet_names if "Occupation" in s), xls.sheet_names[0])
    occ = xls.parse(occ_sheet, usecols=["soc_code", "O*NET-SOC Title"])
    occ.rename(columns={"soc_code": "onet_soc", "O*NET-SOC Title": "onet_title"}, inplace=True)
    occ["onet_soc"] = occ["onet_soc"].apply(clean_soc)
    
    def parse_sheet(sheet_regex, elements):
        sname = next((s for s in xls.sheet_names if re.search(sheet_regex, s, re.I)), None)
        if not sname: return pd.DataFrame()
        df = xls.parse(sname, usecols=["soc_code", "Element Name", "Scale Name", "Data Value"])
        df = df[df["Scale Name"].str.contains("Importance", na=False) & df["Element Name"].isin(elements)]
        pivot = df.pivot_table(index="soc_code", columns="Element Name", values="Data Value", aggfunc="mean").reset_index()
        pivot.rename(columns={"soc_code": "onet_soc"}, inplace=True)
        pivot["onet_soc"] = pivot["onet_soc"].apply(clean_soc)
        return pivot

    wc_vars = ["Physical Proximity", "Face-to-Face Discussions", "Consequence of Error"]
    ab_vars = ["Manual Dexterity"]
    wa_vars = ["Handling and Moving Objects"]
    
    onet_feats = occ
    for df_to_merge in [
        parse_sheet(r"Work Context", wc_vars),
        parse_sheet(r"Abilities", ab_vars),
        parse_sheet(r"Work Activities", wa_vars)
    ]:
        if not df_to_merge.empty:
            onet_feats = onet_feats.merge(df_to_merge, on="onet_soc", how="left")
    
    onet_feats.rename(columns={"onet_soc": "soc_2018"}, inplace=True)
    
    # --- CORRECTED AGGREGATION LOGIC ---
    # This ensures only the specific columns we care about are averaged.
    agg_cols = [
        "Physical Proximity", "Face-to-Face Discussions", "Consequence of Error",
        "Manual Dexterity", "Handling and Moving Objects"
    ]
    agg_funcs = {col: "mean" for col in agg_cols if col in onet_feats.columns}
    agg_funcs["onet_title"] = "first" # Take the first title for simplicity
    
    onet_soc = onet_feats.groupby("soc_2018", as_index=False).agg(agg_funcs)

    # --- AIOE Data ---
    if not os.path.exists(AIOE_FILE):
        st.error(f"AIOE file not found: {AIOE_FILE}"); st.stop()
    aioe = pd.read_excel(AIOE_FILE, usecols=["soc_code", "AIOE"])
    aioe.rename(columns={"soc_code": "soc_2018", "AIOE": "aioe_exposure"}, inplace=True)
    aioe["soc_2018"] = aioe["soc_2018"].apply(clean_soc)
    aioe = aioe.groupby("soc_2018", as_index=False).mean()

    # --- Merge ---
    merged = onet_soc.merge(aioe, on="soc_2018", how="left").merge(bls, on="soc_2018", how="left")
    merged["occupation_title"] = merged["bls_title"].fillna(merged["onet_title"])
    merged["soc_major"] = merged["soc_2018"].str.slice(0, 2)
    return merged.dropna(subset=["occupation_title"])

@st.cache_data
def calculate_score(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates the practical AI risk score."""
    feature_cols = ["Physical Proximity", "Face-to-Face Discussions", "Manual Dexterity", "Handling and Moving Objects", "Consequence of Error"]
    for col in feature_cols:
        if col not in df.columns: df[col] = 0
    df[feature_cols] = df[feature_cols].fillna(0)

    df['exposure_norm'] = minmax(df['aioe_exposure'])
    df['prox_norm'] = minmax(df['Physical Proximity'])
    df['face_norm'] = minmax(df['Face-to-Face Discussions'])
    df['manual_norm'] = minmax(df['Manual Dexterity'])
    df['handling_norm'] = minmax(df['Handling and Moving Objects'])
    df['consequence_norm'] = minmax(df['Consequence of Error'])
    
    growth = pd.to_numeric(df["emp_growth_pct"], errors="coerce").fillna(0.0)
    neg_growth = 1 - minmax(growth)

    w = {"exp": 0.60, "prox": 0.12, "face": 0.10, "manual": 0.08, "hand": 0.05, "cons": 0.05, "growth": 0.10}
    
    df['protective_score'] = (w['prox']*df['prox_norm'] + w['face']*df['face_norm'] + w['manual']*df['manual_norm'] + w['hand']*df['handling_norm'] + w['cons']*df['consequence_norm'])
    df['risk_raw'] = (w['exp'] * df['exposure_norm']) - df['protective_score'] + (w['growth'] * neg_growth)
    
    high_safety = df['consequence_norm'] >= df['consequence_norm'].quantile(0.90)
    cap = np.where(high_safety, 0.40, 1.00)
    df["ai_risk_score"] = np.clip(df["risk_raw"], 0, 1) * cap
    
    df["risk_percent"] = (df["ai_risk_score"] * 100).fillna(0).round(2)
    
    return df

# --- Main App Logic ---
full_data = load_all_data()
scored_data = calculate_score(full_data)

# --- UI: Sidebar Filters ---
st.sidebar.header("Filters")

# Create a mapping for user-friendly names
soc_major_map = {
    '11': 'Management', '13': 'Business & Financial', '15': 'Computer & Mathematical',
    '17': 'Architecture & Engineering', '19': 'Life, Physical, & Social Science',
    '21': 'Community & Social Service', '23': 'Legal', '25': 'Education & Library',
    '27': 'Arts, Design, & Media', '29': 'Healthcare Practitioners',
    '31': 'Healthcare Support', '33': 'Protective Service', '35': 'Food Service',
    '37': 'Building & Grounds Maintenance', '39': 'Personal Care & Service',
    '41': 'Sales', '43': 'Office & Admin Support', '45': 'Farming, Fishing, & Forestry',
    '47': 'Construction & Extraction', '49': 'Installation, Maintenance, & Repair',
    '51': 'Production', '53': 'Transportation & Material Moving'
}
scored_data['soc_major_name'] = scored_data['soc_major'].map(soc_major_map)
major_names = sorted(scored_data['soc_major_name'].dropna().unique())
sel_major_names = st.sidebar.multiselect("Filter by Occupation Group", options=major_names, default=[])

emp_min = int(scored_data["emp_base"].min()) if scored_data["emp_base"].notna().any() else 0
emp_max = int(scored_data["emp_base"].max()) if scored_data["emp_base"].notna().any() else 1000000
if emp_max < emp_min: emp_max = emp_min
emp_range = st.sidebar.slider("Filter by Employment Size (in thousands)", min_value=emp_min, max_value=emp_max, value=(emp_min, emp_max))

# Apply filters
filtered_data = scored_data.copy()
if sel_major_names:
    filtered_data = filtered_data[filtered_data["soc_major_name"].isin(sel_major_names)]
filtered_data = filtered_data[(filtered_data["emp_base"].fillna(0) >= emp_range[0]) & (filtered_data["emp_base"].fillna(0) <= emp_range[1])]


# --- UI: Search Bar ---
st.markdown("### Find Your Occupation's AI Risk")
job_list = [''] + sorted(filtered_data['occupation_title'].unique().tolist())
search_term = st.selectbox(
    "Select a job title to analyze its AI automation risk.",
    options=job_list,
    index=0,
    label_visibility="collapsed"
)

# --- UI: Job Detail View ---
if search_term:
    job = filtered_data[filtered_data['occupation_title'] == search_term].iloc[0]
    st.markdown(f"## Analysis for: **{job['occupation_title']}**")

    risk_percent = job['risk_percent']
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.metric("AI Automation Risk", f"{risk_percent:.2f}%")
        st.progress(int(risk_percent)) # Progress bar uses the integer part
        st.caption(f"Based on a combination of AI task exposure, protective factors like hands-on work, and projected job growth.")
    
    with col2:
        # Risk component chart
        risk_components = pd.DataFrame({
            'Component': ['AI Exposure', 'Protective Factors', 'Demand Pressure'],
            'Value': [job['exposure_norm'], -job['protective_score'], (1 - minmax(pd.Series([job['emp_growth_pct']])))[0]*0.1],
            'Color': ['#FF4B4B', '#1E88E5', '#29B6F6'] 
        })
        
        chart = alt.Chart(risk_components).mark_bar().encode(
            x=alt.X('Value:Q', title="Impact on Risk Score", axis=alt.Axis(format='%')),
            y=alt.Y('Component:N', sort=None, title=None),
            color=alt.Color('Component:N', scale=alt.Scale(domain=risk_components['Component'].tolist(), range=risk_components['Color'].tolist()), legend=None),
            tooltip=[alt.Tooltip('Component'), alt.Tooltip('Value', format='.2%')]
        ).properties(title="Breakdown of AI Risk Score")
        st.altair_chart(chart, use_container_width=True)

# --- UI: Homepage View (Top At-Risk Jobs) ---
else:
    st.markdown("---")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("### <i class='fas fa-robot'></i> Occupations with the Highest AI Automation Risk", unsafe_allow_html=True)
    with col2:
        top_n = st.number_input("Show Top:", min_value=5, max_value=20, value=5, step=1)

    top_risk_jobs = filtered_data.sort_values('risk_percent', ascending=False).head(top_n).reset_index()
    
    # --- VISUALIZATION 1: Grid of Cards ---
    num_columns = 5
    cols = st.columns(num_columns)
    for index, row in top_risk_jobs.iterrows():
        job_title = row['occupation_title']
        risk_percent = row['risk_percent']
        rank = index + 1
        icon = get_job_icon(job_title)
        
        with cols[index % num_columns]:
            st.markdown(f"""
            <div class="card">
                <div class="card-icon"><i class="fas {icon}"></i></div>
                <div class="card-title">{job_title}</div>
                <div class="card-risk">{risk_percent:.2f}<small>%</small></div>
                <div class="card-rank">Rank #{rank}</div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # --- VISUALIZATION 2: Exposure vs. Risk Scatter Plot ---
        st.markdown("#### AI Exposure vs. Final Risk Score")
        scatter_plot = alt.Chart(filtered_data).mark_circle(size=60, opacity=0.5, color='#1E88E5').encode(
            x=alt.X('aioe_exposure:Q', title='AI Exposure Score'),
            y=alt.Y('risk_percent:Q', title='Final Risk Score (%)', scale=alt.Scale(domain=[0, 100])),
            tooltip=[
                alt.Tooltip('occupation_title', title='Occupation'),
                alt.Tooltip('risk_percent', title='AI Risk (%)', format='.2f'),
                alt.Tooltip('aioe_exposure', title='AI Exposure', format='.2f')
            ]
        ).interactive()
        st.altair_chart(scatter_plot, use_container_width=True)

    with col2:
        # --- VISUALIZATION 3: Distribution of Risk Scores ---
        st.markdown("#### Distribution of AI Risk Scores")
        hist = alt.Chart(filtered_data).mark_bar(color='#1E88E5').encode(
            alt.X("risk_percent:Q", bin=alt.Bin(maxbins=20), title="AI Risk Score Bins (%)", scale=alt.Scale(domain=[0, 100])),
            alt.Y('count()', title="Number of Occupations"),
            tooltip=[alt.Tooltip('count()', title='Number of Jobs')]
        ).properties(height=300)
        st.altair_chart(hist, use_container_width=True)


# --- Footer and Download Section ---
st.markdown("---")
st.download_button(
    label="Download Full Dataset (CSV)",
    data=scored_data.to_csv(index=False),
    file_name="ai_automation_risk_by_occupation.csv",
    mime="text/csv",
)

with st.expander("Methodology"):
    st.markdown("""
    The AI Risk Score (0-100%) is calculated based on three core components:
    1.  **AI Exposure:** How much an occupation's tasks overlap with AI capabilities (Source: AIOE).
    2.  **Protective Factors:** Real-world constraints that make automation difficult, such as requiring hands-on work, face-to-face interaction, and high-stakes decision-making (Source: O*NET).
    3.  **Demand Pressure:** The projected growth or decline of an occupation. Declining fields face higher pressure from automation (Source: BLS).
    
    The final score is capped for safety-critical roles to maintain realistic outcomes.
    """)
