import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Thales Manufacturing Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# THEME / STYLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0d1117; }
    .main .block-container { padding-top: 1rem; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px;
    }
    [data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 12px !important; }
    [data-testid="stMetricValue"] { color: #e6edf3 !important; font-size: 24px !important; font-weight: 700 !important; }
    [data-testid="stMetricDelta"] { font-size: 12px !important; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { background-color: #161b22; border-bottom: 1px solid #30363d; gap: 4px; }
    .stTabs [data-baseweb="tab"] { background-color: transparent; color: #8b949e; border-radius: 6px 6px 0 0; padding: 10px 20px; font-weight: 500; }
    .stTabs [aria-selected="true"] { background-color: #1f2937; color: #58a6ff !important; border-bottom: 2px solid #58a6ff; }

    /* Headers */
    h1 { color: #e6edf3 !important; font-size: 28px !important; }
    h2 { color: #c9d1d9 !important; font-size: 20px !important; }
    h3 { color: #8b949e !important; font-size: 15px !important; }

    /* KPI badge */
    .kpi-card {
        background: linear-gradient(135deg, #1f2937 0%, #161b22 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 8px;
    }
    .kpi-value { font-size: 32px; font-weight: 800; color: #58a6ff; }
    .kpi-label { font-size: 12px; color: #8b949e; margin-top: 4px; letter-spacing: 0.05em; text-transform: uppercase; }
    .kpi-sub { font-size: 11px; color: #6e7681; margin-top: 2px; }

    /* Section separator */
    hr { border-color: #30363d !important; }

    /* Plotly charts dark overrides */
    .js-plotly-plot { border-radius: 10px; }

    /* Alert boxes */
    .alert-high { background-color: #1a1f35; border-left: 4px solid #f85149; padding: 12px; border-radius: 4px; margin: 4px 0; }
    .alert-med  { background-color: #1a1f35; border-left: 4px solid #d29922; padding: 12px; border-radius: 4px; margin: 4px 0; }
    .alert-low  { background-color: #1a1f35; border-left: 4px solid #3fb950; padding: 12px; border-radius: 4px; margin: 4px 0; }
    .alert-text { color: #c9d1d9; font-size: 13px; }

    /* Select / input widgets */
    .stSelectbox > div > div { background-color: #21262d; border-color: #30363d; color: #c9d1d9; }
    .stMultiSelect > div > div { background-color: #21262d; border-color: #30363d; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0d1117; }
    ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA LOADING & PREPARATION
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("Thales_Group_Manufacturing_1.csv")

    # Parse datetime
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Timestamp'],
                                    format='%d-%m-%Y %H:%M:%S', errors='coerce')
    df['Date_parsed'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    df['Hour'] = df['DateTime'].dt.hour
    df['Day']  = df['DateTime'].dt.day

    # Thresholds for sensor health
    THRESH = dict(
        temp_high=90, temp_low=20,
        vib_high=4.5,
        power_high=9.0,
        latency_high=40,
        packet_high=4.0,
        defect_high=8.0,
        error_high=10.0,
        speed_low=200
    )

    # Machine Health Index  (0-100, higher = healthier)
    # Normalize each sensor (inverted so higher = better health)
    df['_t_norm']  = 1 - ((df['Temperature_C'] - 20) / 80).clip(0, 1)
    df['_v_norm']  = 1 - (df['Vibration_Hz'] / 5.0).clip(0, 1)
    df['_p_norm']  = 1 - (df['Power_Consumption_kW'] / 10.0).clip(0, 1)
    df['_l_norm']  = 1 - (df['Network_Latency_ms'] / 50.0).clip(0, 1)
    df['_pk_norm'] = 1 - (df['Packet_Loss_%'] / 5.0).clip(0, 1)

    df['Machine_Health_Index'] = (
        df['_t_norm']  * 0.25 +
        df['_v_norm']  * 0.25 +
        df['_p_norm']  * 0.15 +
        df['_l_norm']  * 0.20 +
        df['_pk_norm'] * 0.15
    ) * 100

    # Defect Density Score  = defect_rate / (production_speed / 100)
    df['Defect_Density'] = df['Quality_Control_Defect_Rate_%'] / \
                           (df['Production_Speed_units_per_hr'] / 100).replace(0, np.nan)

    # Flags
    df['Flag_Temp']    = df['Temperature_C'] > THRESH['temp_high']
    df['Flag_Vib']     = df['Vibration_Hz']  > THRESH['vib_high']
    df['Flag_Power']   = df['Power_Consumption_kW'] > THRESH['power_high']
    df['Flag_Latency'] = df['Network_Latency_ms'] > THRESH['latency_high']
    df['Flag_Defect']  = df['Quality_Control_Defect_Rate_%'] > THRESH['defect_high']
    df['Flag_Error']   = df['Error_Rate_%']  > THRESH['error_high']
    df['Flag_Speed']   = df['Production_Speed_units_per_hr'] < THRESH['speed_low']
    df['Any_Flag']     = df[['Flag_Temp','Flag_Vib','Flag_Power',
                              'Flag_Latency','Flag_Defect','Flag_Error','Flag_Speed']].any(axis=1)

    return df, THRESH

df, THRESH = load_data()

PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(22,27,34,0.9)',
    font=dict(color='#c9d1d9', family='Inter, sans-serif', size=12),
    xaxis=dict(gridcolor='#21262d', linecolor='#30363d', showgrid=True),
    yaxis=dict(gridcolor='#21262d', linecolor='#30363d', showgrid=True),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(bgcolor='rgba(0,0,0,0)', bordercolor='#30363d'),
    colorway=['#58a6ff','#3fb950','#d29922','#f85149','#bc8cff','#79c0ff']
)
COLORS = dict(High='#3fb950', Medium='#d29922', Low='#f85149')
STATUS_ORDER = ['High', 'Medium', 'Low']

# ─────────────────────────────────────────────
# SIDEBAR – GLOBAL FILTERS
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏭 Thales Analytics")
    st.markdown("**Smart Manufacturing Intelligence**")
    st.markdown("---")

    # Date range
    min_date = df['Date_parsed'].min().date()
    max_date = df['Date_parsed'].max().date()
    date_range = st.date_input("📅 Date Range",
        value=(min_date, max_date),
        min_value=min_date, max_value=max_date)

    # Machine selector
    all_machines = sorted(df['Machine_ID'].unique())
    machine_sel = st.multiselect("🤖 Machine IDs",
        options=all_machines, default=all_machines,
        placeholder="All machines")
    if not machine_sel:
        machine_sel = all_machines

    # Operation mode
    all_modes = sorted(df['Operation_Mode'].unique())
    mode_sel = st.multiselect("⚙️ Operation Mode",
        options=all_modes, default=all_modes)
    if not mode_sel:
        mode_sel = all_modes

    # Efficiency filter
    eff_sel = st.multiselect("📊 Efficiency Status",
        options=STATUS_ORDER, default=STATUS_ORDER)
    if not eff_sel:
        eff_sel = STATUS_ORDER

    st.markdown("---")
    st.markdown("### ⚠️ Alert Thresholds")
    thresh_temp  = st.slider("Max Temp (°C)",   60, 120, THRESH['temp_high'])
    thresh_vib   = st.slider("Max Vibration (Hz)", 1.0, 6.0, THRESH['vib_high'], 0.1)
    thresh_error = st.slider("Max Error Rate (%)", 5.0, 15.0, THRESH['error_high'], 0.5)

    st.markdown("---")
    st.caption("Thales Group · 6G Smart Manufacturing\nData: Jan 2025 · 100K records · 50 machines")

# ─────────────────────────────────────────────
# APPLY FILTERS
# ─────────────────────────────────────────────
if len(date_range) == 2:
    d_start = pd.Timestamp(date_range[0])
    d_end   = pd.Timestamp(date_range[1])
else:
    d_start = df['Date_parsed'].min()
    d_end   = df['Date_parsed'].max()

fdf = df[
    (df['Date_parsed'] >= d_start) &
    (df['Date_parsed'] <= d_end)   &
    (df['Machine_ID'].isin(machine_sel)) &
    (df['Operation_Mode'].isin(mode_sel)) &
    (df['Efficiency_Status'].isin(eff_sel))
].copy()

if fdf.empty:
    st.warning("No data matches current filters. Adjust the sidebar selections.")
    st.stop()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style='display:flex; align-items:center; gap:12px; margin-bottom:8px;'>
    <span style='font-size:36px;'>🏭</span>
    <div>
        <h1 style='margin:0;'>Thales Manufacturing Intelligence</h1>
        <p style='color:#8b949e; margin:0; font-size:13px;'>
            6G-Enabled Smart Factory · Real-Time Sensor & Production Analytics
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# AUDIO GUIDE (FEMALE VOICE NARRATION)
# ─────────────────────────────────────────────
import os
AUDIO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_narration_female.mp3")
with st.expander("🔊 Listen: Audio Overview of this Dashboard (Female Voice Guide)", expanded=False):
    st.markdown("""
    <p style='color:#8b949e; font-size:13px; margin-bottom:8px;'>
        A spoken walkthrough of the key findings and how to navigate this dashboard (~3 min).
    </p>
    """, unsafe_allow_html=True)
    if os.path.exists(AUDIO_PATH):
        with open(AUDIO_PATH, "rb") as f:
            st.audio(f.read(), format="audio/mp3")
    else:
        st.warning("Audio file 'dashboard_narration_female.mp3' not found. "
                   "Place it in the same folder as app.py to enable narration.")

st.markdown("---")

# ─────────────────────────────────────────────
# GLOBAL KPI ROW
# ─────────────────────────────────────────────
eff_counts  = fdf['Efficiency_Status'].value_counts()
high_pct    = eff_counts.get('High',  0) / len(fdf) * 100
med_pct     = eff_counts.get('Medium',0) / len(fdf) * 100
low_pct     = eff_counts.get('Low',   0) / len(fdf) * 100
avg_health  = fdf['Machine_Health_Index'].mean()
avg_speed   = fdf['Production_Speed_units_per_hr'].mean()
avg_defect  = fdf['Quality_Control_Defect_Rate_%'].mean()
avg_error   = fdf['Error_Rate_%'].mean()
alert_count = fdf['Any_Flag'].sum()

k1,k2,k3,k4,k5,k6,k7 = st.columns(7)
with k1:
    st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value' style='color:#58a6ff'>{avg_health:.1f}</div>
        <div class='kpi-label'>Health Index</div>
        <div class='kpi-sub'>avg across machines</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value' style='color:#3fb950'>{high_pct:.1f}%</div>
        <div class='kpi-label'>High Efficiency</div>
        <div class='kpi-sub'>{eff_counts.get('High',0):,} records</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value' style='color:#d29922'>{med_pct:.1f}%</div>
        <div class='kpi-label'>Medium Efficiency</div>
        <div class='kpi-sub'>{eff_counts.get('Medium',0):,} records</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value' style='color:#f85149'>{low_pct:.1f}%</div>
        <div class='kpi-label'>Low Efficiency</div>
        <div class='kpi-sub'>{eff_counts.get('Low',0):,} records</div>
    </div>""", unsafe_allow_html=True)
with k5:
    st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value'>{avg_speed:.0f}</div>
        <div class='kpi-label'>Avg Speed</div>
        <div class='kpi-sub'>units / hr</div>
    </div>""", unsafe_allow_html=True)
with k6:
    st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value' style='color:#f85149'>{avg_defect:.2f}%</div>
        <div class='kpi-label'>Avg Defect Rate</div>
        <div class='kpi-sub'>quality check</div>
    </div>""", unsafe_allow_html=True)
with k7:
    st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value' style='color:#d29922'>{alert_count:,}</div>
        <div class='kpi-label'>Active Alerts</div>
        <div class='kpi-sub'>threshold breaches</div>
    </div>""", unsafe_allow_html=True)

st.markdown("")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Factory Overview",
    "🤖 Machine Health",
    "⚡ Production & Quality",
    "📊 Efficiency Diagnostics",
    "🔍 Cross-Metric Analysis"
])

# ══════════════════════════════════════════
# TAB 1 – FACTORY OVERVIEW
# ══════════════════════════════════════════
with tab1:
    st.markdown("## 🏠 Factory Health Overview")
    c1, c2 = st.columns([1, 1])

    # Efficiency donut
    with c1:
        st.markdown("### Efficiency Status Distribution")
        eff_df = fdf['Efficiency_Status'].value_counts().reset_index()
        eff_df.columns = ['Status', 'Count']
        eff_df['Pct'] = eff_df['Count'] / eff_df['Count'].sum() * 100
        fig = go.Figure(go.Pie(
            labels=eff_df['Status'], values=eff_df['Count'],
            hole=0.55,
            marker=dict(colors=[COLORS.get(s,'#58a6ff') for s in eff_df['Status']]),
            textinfo='label+percent',
            textfont=dict(color='#c9d1d9', size=13),
            hovertemplate='<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>'
        ))
        fig.add_annotation(text=f"<b>{len(fdf):,}</b><br><span style='font-size:11px'>Records</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='#e6edf3'), xref='paper', yref='paper')
        fig.update_layout(**PLOT_LAYOUT, height=320, showlegend=True,
                          legend=dict(orientation='h', y=-0.1))
        st.plotly_chart(fig, use_container_width=True)

    # Sensor averages radar
    with c2:
        st.markdown("### Average Sensor Metrics by Mode")
        radar_df = fdf.groupby('Operation_Mode').agg(
            Temp=('Temperature_C','mean'),
            Vibration=('Vibration_Hz','mean'),
            Power=('Power_Consumption_kW','mean'),
            Latency=('Network_Latency_ms','mean'),
            PacketLoss=('Packet_Loss_%','mean')
        ).reset_index()

        cats = ['Temperature', 'Vibration', 'Power', 'Latency', 'Packet Loss']
        fig2 = go.Figure()
        cols_r = ['#58a6ff','#3fb950','#d29922']
        for i, row in radar_df.iterrows():
            vals = [row['Temp']/100, row['Vibration']/5, row['Power']/10,
                    row['Latency']/50, row['PacketLoss']/5]
            vals += [vals[0]]
            fig2.add_trace(go.Scatterpolar(
                r=vals, theta=cats+[cats[0]],
                fill='toself', opacity=0.4,
                name=row['Operation_Mode'],
                line=dict(color=cols_r[i % len(cols_r)], width=2)
            ))
        fig2.update_layout(**PLOT_LAYOUT, height=320,
            polar=dict(
                bgcolor='rgba(22,27,34,0.9)',
                radialaxis=dict(visible=True, range=[0,1], color='#8b949e', gridcolor='#30363d'),
                angularaxis=dict(color='#8b949e', gridcolor='#30363d')
            ))
        st.plotly_chart(fig2, use_container_width=True)

    # Daily trends
    st.markdown("### Daily Sensor Trends")
    daily = fdf.groupby('Day').agg(
        Temp=('Temperature_C','mean'),
        Vibration=('Vibration_Hz','mean'),
        Power=('Power_Consumption_kW','mean'),
        Latency=('Network_Latency_ms','mean'),
        Speed=('Production_Speed_units_per_hr','mean'),
        Defect=('Quality_Control_Defect_Rate_%','mean'),
        Error=('Error_Rate_%','mean'),
        Health=('Machine_Health_Index','mean')
    ).reset_index()

    metric_choice = st.selectbox("Select metric to view daily trend:",
        ['Temperature_C (°C)', 'Vibration_Hz (Hz)', 'Power_Consumption_kW (kW)',
         'Network_Latency_ms (ms)', 'Production_Speed (u/hr)',
         'Defect_Rate (%)', 'Error_Rate (%)', 'Machine_Health_Index'],
        index=7)

    metric_map = {
        'Temperature_C (°C)': ('Temp','°C','#f85149'),
        'Vibration_Hz (Hz)': ('Vibration','Hz','#d29922'),
        'Power_Consumption_kW (kW)': ('Power','kW','#bc8cff'),
        'Network_Latency_ms (ms)': ('Latency','ms','#79c0ff'),
        'Production_Speed (u/hr)': ('Speed','u/hr','#3fb950'),
        'Defect_Rate (%)': ('Defect','%','#f85149'),
        'Error_Rate (%)': ('Error','%','#d29922'),
        'Machine_Health_Index': ('Health','pts','#58a6ff'),
    }
    col, unit, clr = metric_map[metric_choice]
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=daily['Day'], y=daily[col], mode='lines+markers',
        line=dict(color=clr, width=2.5),
        marker=dict(size=6, color=clr),
        fill='tozeroy', fillcolor=f'{clr}22',
        name=metric_choice
    ))
    fig3.update_layout(**PLOT_LAYOUT, height=280,
        xaxis_title='Day of Month', yaxis_title=unit,
        title=f"Daily Average – {metric_choice}")
    st.plotly_chart(fig3, use_container_width=True)

    # Alert summary
    st.markdown("### ⚠️ Alert Summary")
    flag_cols = {'Temperature':  'Flag_Temp',  'Vibration':  'Flag_Vib',
                 'Power':        'Flag_Power', 'Latency':    'Flag_Latency',
                 'Defect Rate':  'Flag_Defect','Error Rate': 'Flag_Error',
                 'Low Speed':    'Flag_Speed'}
    alert_data = {k: fdf[v].sum() for k, v in flag_cols.items()}
    alert_df = pd.DataFrame.from_dict(alert_data, orient='index', columns=['Count']).reset_index()
    alert_df.columns = ['Alert Type', 'Count']
    alert_df['% of Records'] = (alert_df['Count'] / len(fdf) * 100).round(2)
    alert_df = alert_df.sort_values('Count', ascending=False)

    fig_alert = go.Figure(go.Bar(
        x=alert_df['Alert Type'], y=alert_df['Count'],
        marker=dict(color=['#f85149' if c > len(fdf)*0.1 else '#d29922' if c > len(fdf)*0.05 else '#3fb950'
                           for c in alert_df['Count']]),
        text=alert_df['Count'].apply(lambda x: f'{x:,}'),
        textposition='outside', textfont=dict(color='#c9d1d9')
    ))
    fig_alert.update_layout(**PLOT_LAYOUT, height=280,
        xaxis_title='Alert Type', yaxis_title='Number of Alerts',
        title='Threshold Breach Counts by Sensor')
    st.plotly_chart(fig_alert, use_container_width=True)


# ══════════════════════════════════════════
# TAB 2 – MACHINE HEALTH
# ══════════════════════════════════════════
with tab2:
    st.markdown("## 🤖 Machine Health Dashboard")

    # Per-machine aggregation
    mach_df = fdf.groupby('Machine_ID').agg(
        Health=('Machine_Health_Index','mean'),
        Temp=('Temperature_C','mean'),
        Vib=('Vibration_Hz','mean'),
        Power=('Power_Consumption_kW','mean'),
        Latency=('Network_Latency_ms','mean'),
        Packet=('Packet_Loss_%','mean'),
        Speed=('Production_Speed_units_per_hr','mean'),
        Defect=('Quality_Control_Defect_Rate_%','mean'),
        Error=('Error_Rate_%','mean'),
        Maint=('Predictive_Maintenance_Score','mean'),
        Alerts=('Any_Flag','sum'),
        Records=('Machine_ID','count'),
        High_Pct=('Efficiency_Status', lambda x: (x=='High').mean()*100),
        Low_Pct=('Efficiency_Status',  lambda x: (x=='Low').mean()*100)
    ).reset_index().round(3)
    mach_df['Alert_Rate'] = (mach_df['Alerts'] / mach_df['Records'] * 100).round(2)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("### Machine Health Index (All Machines)")
        mach_sorted = mach_df.sort_values('Health')
        bar_colors = ['#f85149' if h < 40 else '#d29922' if h < 65 else '#3fb950'
                      for h in mach_sorted['Health']]
        fig_mhi = go.Figure(go.Bar(
            x=mach_sorted['Machine_ID'].astype(str),
            y=mach_sorted['Health'],
            marker=dict(color=bar_colors),
            text=mach_sorted['Health'].round(1),
            textposition='outside', textfont=dict(size=9, color='#8b949e'),
            hovertemplate='Machine %{x}<br>Health: %{y:.1f}<extra></extra>'
        ))
        fig_mhi.add_hline(y=65, line_dash='dash', line_color='#3fb950',
                          annotation_text='Good', annotation_font_color='#3fb950')
        fig_mhi.add_hline(y=40, line_dash='dash', line_color='#f85149',
                          annotation_text='Critical', annotation_font_color='#f85149')
        fig_mhi.update_layout(**PLOT_LAYOUT, height=340,
            xaxis_title='Machine ID', yaxis_title='Health Index (0-100)',
            xaxis=dict(tickangle=0, **PLOT_LAYOUT['xaxis']))
        st.plotly_chart(fig_mhi, use_container_width=True)

    with c2:
        st.markdown("### Top 5 At-Risk Machines")
        at_risk = mach_df.nsmallest(5, 'Health')[['Machine_ID','Health','Alert_Rate','Defect','Error']]
        for _, row in at_risk.iterrows():
            color = '#f85149' if row['Health'] < 40 else '#d29922'
            st.markdown(f"""
            <div class='alert-high' style='border-left-color:{color}'>
                <div class='alert-text'>
                    <b>Machine {int(row['Machine_ID'])}</b><br>
                    Health: {row['Health']:.1f} | Alerts: {row['Alert_Rate']:.1f}%<br>
                    Defect: {row['Defect']:.2f}% | Error: {row['Error']:.2f}%
                </div>
            </div>""", unsafe_allow_html=True)

    # Sensor heatmap per machine
    st.markdown("### Sensor Behaviour Heatmap (Normalized per Machine)")
    heat_cols = ['Temp','Vib','Power','Latency','Packet','Defect','Error']
    heat_norm = mach_df[['Machine_ID'] + heat_cols].copy()
    for c in heat_cols:
        heat_norm[c] = (heat_norm[c] - heat_norm[c].min()) / (heat_norm[c].max() - heat_norm[c].min())
    heat_norm = heat_norm.set_index('Machine_ID')

    fig_heat = go.Figure(go.Heatmap(
        z=heat_norm.values,
        x=['Temperature','Vibration','Power','Latency','Packet Loss','Defect Rate','Error Rate'],
        y=heat_norm.index.astype(str),
        colorscale=[[0,'#0d1117'],[0.4,'#1f4068'],[0.7,'#d29922'],[1,'#f85149']],
        colorbar=dict(title='Norm. Severity', titlefont=dict(color='#8b949e'),
                      tickfont=dict(color='#8b949e')),
        hovertemplate='Machine %{y}<br>%{x}: %{z:.2f}<extra></extra>'
    ))
    fig_heat.update_layout(**PLOT_LAYOUT, height=600,
        xaxis_title='Sensor Metric',
        yaxis=dict(title='Machine ID', autorange='reversed',
                   gridcolor='#21262d', linecolor='#30363d'),
        xaxis=dict(**PLOT_LAYOUT['xaxis']))
    st.plotly_chart(fig_heat, use_container_width=True)

    # Per-machine sensor detail
    st.markdown("### Machine-Level Sensor Deep-Dive")
    sel_machine = st.selectbox("Select Machine for detailed trend:",
        options=sorted(fdf['Machine_ID'].unique()))
    mf = fdf[fdf['Machine_ID'] == sel_machine].sort_values('DateTime')

    sensor_cols = ['Temperature_C','Vibration_Hz','Power_Consumption_kW',
                   'Network_Latency_ms','Packet_Loss_%']
    sensor_colors = ['#f85149','#d29922','#bc8cff','#58a6ff','#79c0ff']
    sensor_units  = ['°C','Hz','kW','ms','%']

    fig_sensor = make_subplots(rows=5, cols=1, shared_xaxes=True,
                               subplot_titles=sensor_cols, vertical_spacing=0.04)
    for i, (col, clr, unit) in enumerate(zip(sensor_cols, sensor_colors, sensor_units), 1):
        fig_sensor.add_trace(go.Scatter(
            x=mf['DateTime'], y=mf[col], mode='lines',
            line=dict(color=clr, width=1.2), name=f'{col} ({unit})',
            hovertemplate=f'%{{y:.2f}} {unit}<extra></extra>'
        ), row=i, col=1)

    fig_sensor.update_layout(
        **PLOT_LAYOUT, height=700,
        title=f'Machine {sel_machine} – Sensor Time Series',
        showlegend=False
    )
    for i in range(1, 6):
        fig_sensor.update_yaxes(gridcolor='#21262d', linecolor='#30363d', row=i, col=1)
        fig_sensor.update_xaxes(gridcolor='#21262d', linecolor='#30363d', row=i, col=1)
    st.plotly_chart(fig_sensor, use_container_width=True)

    # Scorecard for selected machine
    st.markdown(f"### Health Scorecard – Machine {sel_machine}")
    ms = mach_df[mach_df['Machine_ID'] == sel_machine].iloc[0]
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    metrics_sc = [
        ('Health Index', f"{ms['Health']:.1f}", 'pts'),
        ('Avg Temp', f"{ms['Temp']:.1f}", '°C'),
        ('Avg Vibration', f"{ms['Vib']:.3f}", 'Hz'),
        ('Defect Rate', f"{ms['Defect']:.2f}", '%'),
        ('Maintenance Score', f"{ms['Maint']:.3f}", '/1'),
    ]
    for col, (label, val, unit) in zip([sc1,sc2,sc3,sc4,sc5], metrics_sc):
        col.metric(label, f"{val} {unit}")


# ══════════════════════════════════════════
# TAB 3 – PRODUCTION & QUALITY
# ══════════════════════════════════════════
with tab3:
    st.markdown("## ⚡ Production Performance & Quality Analysis")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Production Speed Distribution")
        fig_hist = go.Figure()
        for mode, clr in zip(all_modes, ['#58a6ff','#3fb950','#d29922']):
            sub = fdf[fdf['Operation_Mode']==mode]['Production_Speed_units_per_hr']
            fig_hist.add_trace(go.Histogram(
                x=sub, name=mode, opacity=0.7,
                marker_color=clr, nbinsx=40,
                hovertemplate=f'{mode}: %{{y}} records<extra></extra>'
            ))
        fig_hist.update_layout(**PLOT_LAYOUT, height=320, barmode='overlay',
            xaxis_title='Production Speed (u/hr)', yaxis_title='Count',
            title='Speed Distribution by Operation Mode')
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        st.markdown("### Defect Rate Distribution by Mode")
        fig_box = go.Figure()
        for mode, clr in zip(all_modes, ['#58a6ff','#3fb950','#d29922']):
            sub = fdf[fdf['Operation_Mode']==mode]['Quality_Control_Defect_Rate_%']
            fig_box.add_trace(go.Box(
                y=sub, name=mode, marker_color=clr,
                line=dict(color=clr),
                boxmean=True
            ))
        fig_box.update_layout(**PLOT_LAYOUT, height=320,
            yaxis_title='Defect Rate (%)', title='Defect Rate Spread by Mode')
        st.plotly_chart(fig_box, use_container_width=True)

    # Production speed vs defect scatter
    st.markdown("### Production Speed vs Defect Rate")
    sample = fdf.sample(min(5000, len(fdf)), random_state=42)
    fig_sc = px.scatter(
        sample, x='Production_Speed_units_per_hr', y='Quality_Control_Defect_Rate_%',
        color='Efficiency_Status',
        color_discrete_map=COLORS,
        category_orders={'Efficiency_Status': STATUS_ORDER},
        opacity=0.5, size_max=6,
        hover_data=['Machine_ID','Operation_Mode']
    )
    fig_sc.update_layout(**PLOT_LAYOUT, height=350,
        xaxis_title='Production Speed (u/hr)',
        yaxis_title='Defect Rate (%)',
        title='Speed vs Quality – Coloured by Efficiency Status')
    st.plotly_chart(fig_sc, use_container_width=True)

    # Per-machine production & defect comparison
    st.markdown("### Machine-wise Production Speed & Defect Rate Comparison")
    mach_prod = fdf.groupby('Machine_ID').agg(
        Speed=('Production_Speed_units_per_hr','mean'),
        Defect=('Quality_Control_Defect_Rate_%','mean')
    ).reset_index().sort_values('Speed', ascending=False)

    fig_combo = make_subplots(specs=[[{"secondary_y": True}]])
    fig_combo.add_trace(go.Bar(
        x=mach_prod['Machine_ID'].astype(str),
        y=mach_prod['Speed'],
        name='Avg Speed (u/hr)',
        marker_color='#58a6ff', opacity=0.8
    ), secondary_y=False)
    fig_combo.add_trace(go.Scatter(
        x=mach_prod['Machine_ID'].astype(str),
        y=mach_prod['Defect'],
        name='Avg Defect Rate (%)',
        mode='lines+markers',
        line=dict(color='#f85149', width=2),
        marker=dict(size=5)
    ), secondary_y=True)
    fig_combo.update_layout(**PLOT_LAYOUT, height=340,
        title='Production Speed & Defect Rate per Machine',
        xaxis_title='Machine ID')
    fig_combo.update_yaxes(title_text="Speed (u/hr)", secondary_y=False,
                           gridcolor='#21262d', linecolor='#30363d')
    fig_combo.update_yaxes(title_text="Defect Rate (%)", secondary_y=True,
                           gridcolor='#21262d', linecolor='#30363d')
    st.plotly_chart(fig_combo, use_container_width=True)

    # Error rate by hour
    st.markdown("### Error Rate by Hour of Day")
    hourly = fdf.groupby(['Hour','Operation_Mode']).agg(
        Error=('Error_Rate_%','mean'),
        Speed=('Production_Speed_units_per_hr','mean')
    ).reset_index()

    fig_hr = px.line(hourly, x='Hour', y='Error', color='Operation_Mode',
                     color_discrete_map={'Active':'#58a6ff','Idle':'#3fb950','Maintenance':'#d29922'},
                     markers=True)
    fig_hr.update_layout(**PLOT_LAYOUT, height=300,
        xaxis_title='Hour of Day', yaxis_title='Avg Error Rate (%)',
        title='Hourly Error Rate by Operation Mode')
    st.plotly_chart(fig_hr, use_container_width=True)

    # Quality bottleneck table
    st.markdown("### 🚨 Quality Bottleneck Machines (Top 10 by Defect Rate)")
    bottleneck = fdf.groupby('Machine_ID').agg(
        Defect=('Quality_Control_Defect_Rate_%','mean'),
        Error=('Error_Rate_%','mean'),
        Speed=('Production_Speed_units_per_hr','mean'),
        Health=('Machine_Health_Index','mean')
    ).reset_index().nlargest(10,'Defect').round(3)
    bottleneck.columns = ['Machine ID','Avg Defect (%)','Avg Error (%)','Avg Speed (u/hr)','Health Index']
    st.dataframe(bottleneck.set_index('Machine ID'), use_container_width=True)


# ══════════════════════════════════════════
# TAB 4 – EFFICIENCY DIAGNOSTICS
# ══════════════════════════════════════════
with tab4:
    st.markdown("## 📊 Efficiency Diagnostics")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Efficiency by Operation Mode")
        eff_mode = fdf.groupby(['Operation_Mode','Efficiency_Status']).size().reset_index(name='Count')
        eff_mode['Total'] = eff_mode.groupby('Operation_Mode')['Count'].transform('sum')
        eff_mode['Pct'] = eff_mode['Count'] / eff_mode['Total'] * 100
        fig_em = px.bar(eff_mode, x='Operation_Mode', y='Pct', color='Efficiency_Status',
                        color_discrete_map=COLORS,
                        category_orders={'Efficiency_Status': STATUS_ORDER},
                        barmode='stack', text=eff_mode['Pct'].round(1).astype(str)+'%')
        fig_em.update_layout(**PLOT_LAYOUT, height=340,
            xaxis_title='Operation Mode', yaxis_title='Percentage (%)',
            title='Efficiency Distribution by Mode')
        st.plotly_chart(fig_em, use_container_width=True)

    with c2:
        st.markdown("### Efficiency Across Time (Daily)")
        eff_daily = fdf.groupby(['Day','Efficiency_Status']).size().reset_index(name='Count')
        eff_daily['Total'] = eff_daily.groupby('Day')['Count'].transform('sum')
        eff_daily['Pct'] = eff_daily['Count'] / eff_daily['Total'] * 100
        fig_ed = px.area(eff_daily, x='Day', y='Pct', color='Efficiency_Status',
                         color_discrete_map=COLORS,
                         category_orders={'Efficiency_Status': STATUS_ORDER})
        fig_ed.update_layout(**PLOT_LAYOUT, height=340,
            xaxis_title='Day of Month', yaxis_title='% Share',
            title='Daily Efficiency Composition')
        st.plotly_chart(fig_ed, use_container_width=True)

    # Machine efficiency heatmap
    st.markdown("### Machine × Efficiency Status Heatmap")
    eff_mach = fdf.groupby(['Machine_ID','Efficiency_Status']).size().unstack(fill_value=0)
    for s in STATUS_ORDER:
        if s not in eff_mach.columns:
            eff_mach[s] = 0
    eff_mach = eff_mach[STATUS_ORDER]
    eff_mach_pct = eff_mach.div(eff_mach.sum(axis=1), axis=0) * 100

    fig_emh = go.Figure(go.Heatmap(
        z=eff_mach_pct.values,
        x=STATUS_ORDER,
        y=eff_mach_pct.index.astype(str),
        colorscale=[[0,'#0d1117'],[0.5,'#1f4068'],[1,'#3fb950']],
        colorbar=dict(title='% Share', titlefont=dict(color='#8b949e'),
                      tickfont=dict(color='#8b949e')),
        hovertemplate='Machine %{y}<br>%{x}: %{z:.1f}%<extra></extra>'
    ))
    fig_emh.update_layout(**PLOT_LAYOUT, height=600,
        xaxis_title='Efficiency Status',
        yaxis=dict(title='Machine ID', autorange='reversed',
                   gridcolor='#21262d', linecolor='#30363d'))
    st.plotly_chart(fig_emh, use_container_width=True)

    # Sensor mean by efficiency
    st.markdown("### Average Sensor Values by Efficiency Status")
    eff_sensor = fdf.groupby('Efficiency_Status').agg(
        Temp=('Temperature_C','mean'),
        Vib=('Vibration_Hz','mean'),
        Power=('Power_Consumption_kW','mean'),
        Latency=('Network_Latency_ms','mean'),
        Packet=('Packet_Loss_%','mean'),
        Speed=('Production_Speed_units_per_hr','mean'),
        Defect=('Quality_Control_Defect_Rate_%','mean'),
        Error=('Error_Rate_%','mean')
    ).reset_index()

    sensor_pick = st.multiselect("Choose sensors to compare:",
        ['Temp','Vib','Power','Latency','Packet','Speed','Defect','Error'],
        default=['Temp','Vib','Defect','Error'])
    if sensor_pick:
        fig_sens = go.Figure()
        for s in STATUS_ORDER:
            row = eff_sensor[eff_sensor['Efficiency_Status']==s]
            if not row.empty:
                vals = row[sensor_pick].iloc[0].tolist()
                fig_sens.add_trace(go.Bar(
                    name=s, x=sensor_pick, y=vals,
                    marker_color=COLORS[s]
                ))
        fig_sens.update_layout(**PLOT_LAYOUT, height=320, barmode='group',
            xaxis_title='Sensor', yaxis_title='Average Value',
            title='Sensor Comparison across Efficiency Status')
        st.plotly_chart(fig_sens, use_container_width=True)

    # Predictive maintenance by efficiency
    st.markdown("### Predictive Maintenance Score vs Efficiency")
    fig_pm = go.Figure()
    for s, clr in COLORS.items():
        sub = fdf[fdf['Efficiency_Status']==s]['Predictive_Maintenance_Score']
        fig_pm.add_trace(go.Violin(y=sub, name=s, fillcolor=clr,
                                   line_color=clr, opacity=0.6, box_visible=True,
                                   meanline_visible=True))
    fig_pm.update_layout(**PLOT_LAYOUT, height=320,
        yaxis_title='Predictive Maintenance Score',
        title='Maintenance Score Distribution by Efficiency')
    st.plotly_chart(fig_pm, use_container_width=True)


# ══════════════════════════════════════════
# TAB 5 – CROSS-METRIC ANALYSIS
# ══════════════════════════════════════════
with tab5:
    st.markdown("## 🔍 Cross-Metric Diagnostics")

    st.markdown("### Temperature vs Defect Rate")
    c1, c2 = st.columns(2)
    with c1:
        sample5k = fdf.sample(min(5000, len(fdf)), random_state=1)
        fig_td = px.scatter(sample5k,
            x='Temperature_C', y='Quality_Control_Defect_Rate_%',
            color='Operation_Mode',
            color_discrete_map={'Active':'#58a6ff','Idle':'#3fb950','Maintenance':'#d29922'},
            opacity=0.5, trendline='lowess',
            trendline_color_override='white'
        )
        fig_td.update_layout(**PLOT_LAYOUT, height=320,
            xaxis_title='Temperature (°C)', yaxis_title='Defect Rate (%)',
            title='Temp → Defect Relationship')
        st.plotly_chart(fig_td, use_container_width=True)

    with c2:
        st.markdown("### Vibration vs Error Rate")
        fig_ve = px.scatter(sample5k,
            x='Vibration_Hz', y='Error_Rate_%',
            color='Efficiency_Status',
            color_discrete_map=COLORS,
            category_orders={'Efficiency_Status': STATUS_ORDER},
            opacity=0.5, trendline='lowess',
            trendline_color_override='white'
        )
        fig_ve.update_layout(**PLOT_LAYOUT, height=320,
            xaxis_title='Vibration (Hz)', yaxis_title='Error Rate (%)',
            title='Vibration → Error Rate Relationship')
        st.plotly_chart(fig_ve, use_container_width=True)

    st.markdown("### Power Consumption vs Efficiency Trade-offs")
    c3, c4 = st.columns(2)
    with c3:
        power_eff = fdf.groupby(['Machine_ID','Efficiency_Status']).agg(
            Power=('Power_Consumption_kW','mean'),
            Speed=('Production_Speed_units_per_hr','mean')
        ).reset_index()
        fig_pe = px.scatter(power_eff,
            x='Power', y='Speed', color='Efficiency_Status',
            color_discrete_map=COLORS,
            category_orders={'Efficiency_Status': STATUS_ORDER},
            symbol='Efficiency_Status', size_max=10,
            hover_data=['Machine_ID']
        )
        fig_pe.update_layout(**PLOT_LAYOUT, height=320,
            xaxis_title='Avg Power (kW)', yaxis_title='Avg Speed (u/hr)',
            title='Power vs Production Speed')
        st.plotly_chart(fig_pe, use_container_width=True)

    with c4:
        st.markdown("### Network Latency vs Packet Loss")
        fig_nl = px.density_contour(sample5k,
            x='Network_Latency_ms', y='Packet_Loss_%',
            color='Operation_Mode',
            color_discrete_map={'Active':'#58a6ff','Idle':'#3fb950','Maintenance':'#d29922'}
        )
        fig_nl.update_traces(contours_coloring="fill", contours_showlabels=True,
                             opacity=0.5)
        fig_nl.update_layout(**PLOT_LAYOUT, height=320,
            xaxis_title='Network Latency (ms)', yaxis_title='Packet Loss (%)',
            title='Latency vs Packet Loss Density')
        st.plotly_chart(fig_nl, use_container_width=True)

    # Correlation heatmap
    st.markdown("### Sensor Correlation Matrix")
    num_cols = ['Temperature_C','Vibration_Hz','Power_Consumption_kW',
                'Network_Latency_ms','Packet_Loss_%','Quality_Control_Defect_Rate_%',
                'Production_Speed_units_per_hr','Predictive_Maintenance_Score',
                'Error_Rate_%','Machine_Health_Index']
    corr = fdf[num_cols].corr().round(2)
    short = ['Temp','Vib','Power','Latency','Packet','Defect','Speed','Maint','Error','Health']

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=short, y=short,
        colorscale='RdBu', zmid=0, zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate='%{text}', textfont=dict(size=9, color='#e6edf3'),
        colorbar=dict(title='r', titlefont=dict(color='#8b949e'),
                      tickfont=dict(color='#8b949e'))
    ))
    fig_corr.update_layout(**PLOT_LAYOUT, height=480,
        title='Pearson Correlation – All Numerical Metrics',
        xaxis=dict(side='bottom', **PLOT_LAYOUT['xaxis']),
        yaxis=dict(autorange='reversed', **PLOT_LAYOUT['yaxis']))
    st.plotly_chart(fig_corr, use_container_width=True)

    # Composite efficiency bubble
    st.markdown("### Composite Efficiency Bubble (Machine-level)")
    fig_bubble = px.scatter(mach_df,
        x='Health', y='Speed',
        size='Defect', color='Low_Pct',
        color_continuous_scale='RdYlGn_r',
        hover_name='Machine_ID',
        hover_data={'Health': ':.1f', 'Speed': ':.0f', 'Defect': ':.2f',
                    'Low_Pct': ':.1f', 'Error': ':.2f'},
        size_max=30, labels={
            'Health':'Machine Health Index',
            'Speed':'Avg Speed (u/hr)',
            'Defect':'Defect Rate',
            'Low_Pct':'% Low Efficiency'
        }
    )
    fig_bubble.update_layout(**PLOT_LAYOUT, height=420,
        xaxis_title='Machine Health Index',
        yaxis_title='Avg Production Speed (u/hr)',
        title='Health × Speed × Defect Bubble (size=defect, color=% Low Eff.)',
        coloraxis_colorbar=dict(title='% Low Eff.',
                                titlefont=dict(color='#8b949e'),
                                tickfont=dict(color='#8b949e'))
    )
    st.plotly_chart(fig_bubble, use_container_width=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#6e7681; font-size:12px; padding: 12px 0;'>
    <b style='color:#8b949e;'>Thales Group · 6G Smart Manufacturing Intelligence Platform</b><br>
    Dataset: Jan 2025 · 100K sensor records · 50 machines · 3 operation modes<br>
    Built for operational excellence – from reactive handling to data-driven diagnostics
</div>
""", unsafe_allow_html=True)
