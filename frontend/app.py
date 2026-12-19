import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from datetime import datetime
from pathlib import Path
import json
import uuid
import base64
import io
import math
import wave

from backend.ai_engine import (
    analyze_report,
    detect,
    get_recommendations,
    MODEL_READY,
    MODEL_ERROR,
)

from backend.alerts import sms
from backend.routing import route
from backend.storage import load_reports, save_report


# ============================================================
# SOFTWARE ALARM
# ============================================================

def play_critical_alarm():
    """Play a short software alarm for a new HIGH/CRITICAL SIF result."""
    sample_rate = 22050
    duration = 4.2
    frames = bytearray()

    for i in range(int(sample_rate * duration)):
        t = i / sample_rate
        cycle = int(t / 0.20) % 2
        freq = 880 if cycle == 0 else 660
        envelope = 0.55 * (1.0 - 0.25 * ((t % 0.20) / 0.20))
        sample = int(32767 * envelope * math.sin(2 * math.pi * freq * t))
        frames += int(sample).to_bytes(2, byteorder="little", signed=True)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(frames)

    audio_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    st.markdown(
        f"<audio autoplay><source src=\"data:audio/wav;base64,{audio_b64}\" type=\"audio/wav\"></audio>",
        unsafe_allow_html=True
    )


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="OIL-SIF Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SITE LOCATIONS
# ============================================================

SITE_LOCATIONS = {
    "Unit A - Tank Farm": {
        "lat": 11.0168,
        "lon": 76.9558,
    },

    "Process Area": {
        "lat": 11.0180,
        "lon": 76.9572,
    },

    "Maintenance Area": {
        "lat": 11.0148,
        "lon": 76.9543,
    },

    "Workshop": {
        "lat": 11.0192,
        "lon": 76.9590,
    },

    "Warehouse": {
        "lat": 11.0135,
        "lon": 76.9528,
    },
}


# ============================================================
# HELPERS
# ============================================================

def clean_list(value):

    if value is None:
        return []

    if isinstance(value, list):

        return [
            str(x).strip()
            for x in value
            if str(x).strip()
        ]

    if isinstance(value, str):

        value = value.strip()

        if not value:
            return []

        return [value]

    return [str(value).strip()]


# ============================================================
# RISK VISUALIZATION HELPERS
# ============================================================

RISK_COLORS = {
    "LOW": "#39b87f",
    "MEDIUM": "#e4b84d",
    "HIGH": "#ee8b3a",
    "CRITICAL": "#ef4e4e",
}

SIF_COLORS = {
    "SIF Potential": "#ef4e4e",
    "Non-SIF": "#39b87f",
}


def _style_plot(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#dbe5ef"},
        margin=dict(l=35, r=25, t=35, b=45),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.055)", zerolinecolor="rgba(255,255,255,.055)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.055)", zerolinecolor="rgba(255,255,255,.055)")
    return fig


def render_risk_sif_heatmap(df, title="🌡️ Risk / SIF Heatmap"):
    st.markdown(f"### {title}")
    if df.empty or "risk" not in df.columns or "sif_prediction" not in df.columns:
        st.info("No analyzed risk data is available for the heatmap yet.")
        return

    heat = pd.crosstab(df["risk"].astype(str).str.upper(), df["sif_prediction"])
    heat = heat.reindex(index=["LOW", "MEDIUM", "HIGH", "CRITICAL"], columns=[0, 1], fill_value=0)
    heat.columns = ["Non-SIF", "SIF Potential"]

    # Use the risk category for color, while the cell text shows report count.
    z = [[1, 1], [2, 2], [3, 3], [4, 4]]
    text = [[int(heat.iloc[r, c]) for c in range(2)] for r in range(4)]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(heat.columns),
            y=list(heat.index),
            text=text,
            texttemplate="%{text}",
            textfont={"size": 17, "color": "white"},
            hovertemplate="Risk: %{y}<br>%{x}: %{text}<extra></extra>",
            colorscale=[
                [0.00, RISK_COLORS["LOW"]], [0.2499, RISK_COLORS["LOW"]],
                [0.25, RISK_COLORS["MEDIUM"]], [0.4999, RISK_COLORS["MEDIUM"]],
                [0.50, RISK_COLORS["HIGH"]], [0.7499, RISK_COLORS["HIGH"]],
                [0.75, RISK_COLORS["CRITICAL"]], [1.00, RISK_COLORS["CRITICAL"]],
            ],
            zmin=1, zmax=4,
            showscale=False,
            xgap=7, ygap=7,
        )
    )
    _style_plot(fig, 350)
    fig.update_layout(xaxis_title="Classification", yaxis_title="Risk level")
    st.plotly_chart(fig, width="stretch")


def render_location_risk_heatmap(df):
    st.markdown("### 📍 Location × Risk Heatmap")
    if df.empty or "risk" not in df.columns or "location" not in df.columns:
        st.info("No location risk data is available for the heatmap yet.")
        return

    counts = pd.crosstab(df["location"].astype(str), df["risk"].astype(str).str.upper())
    risk_order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    counts = counts.reindex(columns=risk_order, fill_value=0)
    if counts.empty:
        st.info("No location risk data is available for the heatmap yet.")
        return

    z = []
    text = []
    for loc in counts.index:
        z.append([risk_order.index(r) + 1 for r in risk_order])
        text.append([int(counts.loc[loc, r]) for r in risk_order])

    fig = go.Figure(
        data=go.Heatmap(
            z=z, x=risk_order, y=list(counts.index), text=text,
            texttemplate="%{text}", textfont={"size": 15, "color": "white"},
            hovertemplate="Location: %{y}<br>Risk: %{x}<br>Reports: %{text}<extra></extra>",
            colorscale=[
                [0.00, RISK_COLORS["LOW"]], [0.2499, RISK_COLORS["LOW"]],
                [0.25, RISK_COLORS["MEDIUM"]], [0.4999, RISK_COLORS["MEDIUM"]],
                [0.50, RISK_COLORS["HIGH"]], [0.7499, RISK_COLORS["HIGH"]],
                [0.75, RISK_COLORS["CRITICAL"]], [1.00, RISK_COLORS["CRITICAL"]],
            ],
            zmin=1, zmax=4, showscale=False, xgap=7, ygap=7,
        )
    )
    _style_plot(fig, max(350, 80 + 34 * len(counts.index)))
    st.plotly_chart(fig, width="stretch")


# ============================================================
# PERSISTENT HSE ACTION QUEUE
# ============================================================

# Additive layer: the existing report storage, analysis pipeline and UI remain intact.
# HIGH/CRITICAL SIF observations are copied into a small persistent action queue.
# They stay OPEN until the HSE manager records ACTION TAKEN.

ALERT_STORE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "sif_hse_action_queue.json"
)


def _ensure_alert_store():
    ALERT_STORE.parent.mkdir(parents=True, exist_ok=True)
    if not ALERT_STORE.exists():
        ALERT_STORE.write_text("[]", encoding="utf-8")


def load_hse_alerts():
    try:
        _ensure_alert_store()
        data = json.loads(ALERT_STORE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_hse_alerts(alerts):
    try:
        _ensure_alert_store()
        temp = ALERT_STORE.with_suffix(".tmp")
        temp.write_text(
            json.dumps(alerts, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temp.replace(ALERT_STORE)
        return True
    except Exception:
        return False


def register_open_alert(report_result):
    alerts = load_hse_alerts()
    alert = {
        "alert_id": uuid.uuid4().hex[:10].upper(),
        "created_at": report_result.get("time", datetime.now().isoformat(timespec="seconds")),
        "status": "OPEN",
        "action_taken_at": "",
        "action_taken_by": "",
        "report": report_result.get("report", ""),
        "location": report_result.get("location", "Unknown"),
        "risk": report_result.get("risk", "HIGH"),
        "score": report_result.get("score"),
        "sif_prediction": int(report_result.get("sif_prediction", 0)),
        "life_saving_rule": report_result.get("life_saving_rule", "Unknown"),
        "hazards": clean_list(report_result.get("hazards")),
        "missing_controls": clean_list(report_result.get("missing_controls")),
        "recommended_action": report_result.get("recommended_action", ""),
        "incident_status": report_result.get("incident_status", "UNKNOWN"),
        "confidence": report_result.get("confidence", 50),
        "incident_type": report_result.get("incident_type", "Unknown"),
    }
    alerts.append(alert)
    return save_hse_alerts(alerts), alert


def mark_alert_action_taken(alert_id, manager_name="HSE Manager"):
    alerts = load_hse_alerts()
    changed = False
    timestamp = datetime.now().isoformat(timespec="seconds")
    for alert in alerts:
        if str(alert.get("alert_id")) == str(alert_id):
            alert["status"] = "ACTION TAKEN"
            alert["action_taken_at"] = timestamp
            alert["action_taken_by"] = manager_name or "HSE Manager"
            changed = True
            break
    return changed and save_hse_alerts(alerts)


def open_hse_alerts():
    return [
        a for a in load_hse_alerts()
        if str(a.get("status", "OPEN")).upper() == "OPEN"
    ]


def semantic_status(result):

    if not result.get(
        "llm_available",
        False
    ):
        return "FALLBACK"

    lsr = result.get(
        "life_saving_rule",
        "Unknown"
    )

    hazards = clean_list(
        result.get("hazards")
    )

    controls = clean_list(
        result.get("missing_controls")
    )

    evidence = clean_list(
        result.get("evidence")
    )

    useful = 0

    if lsr != "Unknown":
        useful += 1

    if hazards:
        useful += 1

    if controls:
        useful += 1

    if evidence:
        useful += 1

    if useful >= 3:
        return "DETAILED"

    if useful >= 1:
        return "PARTIAL"

    return "LIMITED"


def calculate_risk(
    sif_prediction,
    lsr,
    hazards,
    missing_controls,
    evidence,
    fallback_matches,
):

    signals = 0

    if lsr != "Unknown":
        signals += 1

    if hazards:
        signals += 1

    if missing_controls:
        signals += 1

    if evidence:
        signals += 1

    if fallback_matches:
        signals += 1


    # --------------------------------------------------------
    # SIF cases
    # --------------------------------------------------------

    if sif_prediction == 1:

        if signals >= 4:
            return 95, "CRITICAL"

        if signals >= 2:
            return 85, "HIGH"

        return 70, "HIGH"


    # --------------------------------------------------------
    # Specific safety issue but not SIF
    # --------------------------------------------------------

    if (
        lsr != "Unknown"
        and signals >= 2
    ):

        return 50, "MEDIUM"


    # --------------------------------------------------------
    # No specific signal / vague report
    # --------------------------------------------------------

    return 20, "LOW"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

/* ---------- MAIN BACKGROUND ---------- */

.stApp {

    background:

        radial-gradient(
            circle at 5% 0%,
            rgba(34, 93, 145, 0.18),
            transparent 27%
        ),

        radial-gradient(
            circle at 96% 4%,
            rgba(182, 53, 45, 0.12),
            transparent 24%
        ),

        linear-gradient(
            135deg,
            #070b12 0%,
            #0b111b 50%,
            #070c13 100%
        );
}


.block-container {

    max-width: 1480px;

    padding-top: 2.7rem;

    padding-bottom: 3.5rem;
}


/* ---------- HEADER ---------- */

.hero-title {

    font-size: 46px;

    font-weight: 850;

    letter-spacing: -1.2px;

    line-height: 1.05;

    margin: 0;
}


.hero-subtitle {

    color: #91a0b0;

    font-size: 16px;

    line-height: 1.5;

    margin-top: 8px;

    margin-bottom: 22px;
}


.status {

    display: inline-block;

    padding: 6px 13px;

    margin-bottom: 14px;

    border-radius: 22px;

    background:
        rgba(47, 195, 129, 0.10);

    border:
        1px solid
        rgba(47, 195, 129, 0.25);

    color: #63d9a7;

    font-size: 11px;

    font-weight: 800;

    letter-spacing: 1px;
}


.status-fallback {

    display: inline-block;

    padding: 6px 13px;

    margin-bottom: 14px;

    border-radius: 22px;

    background:
        rgba(213, 166, 57, 0.10);

    border:
        1px solid
        rgba(213, 166, 57, 0.25);

    color: #dfbb63;

    font-size: 11px;

    font-weight: 800;

    letter-spacing: 1px;
}


.status-off {

    display: inline-block;

    padding: 6px 13px;

    margin-bottom: 14px;

    border-radius: 22px;

    background:
        rgba(220, 80, 60, 0.10);

    border:
        1px solid
        rgba(220, 80, 60, 0.24);

    color: #ef7c6d;

    font-size: 11px;

    font-weight: 800;

    letter-spacing: 1px;
}


/* ---------- SECTIONS ---------- */

.section-title {

    font-size: 23px;

    font-weight: 780;

    margin-top: 28px;

    margin-bottom: 14px;
}


/* ---------- PANELS ---------- */

.panel {

    background:
        rgba(14, 21, 31, 0.92);

    border:
        1px solid
        rgba(255,255,255,0.075);

    border-radius: 18px;

    padding: 22px;

    box-shadow:
        0 12px 35px
        rgba(0,0,0,0.22);
}


.insight-card {

    background:
        linear-gradient(
            145deg,
            rgba(18,25,36,0.96),
            rgba(12,18,28,0.92)
        );

    border:
        1px solid
        rgba(255,255,255,0.08);

    border-radius: 17px;

    padding: 20px;

    min-height: 145px;

    box-shadow:
        0 10px 28px
        rgba(0,0,0,0.18);
}


.insight-label {

    color: #7f92a8;

    font-size: 11px;

    letter-spacing: 0.7px;

    font-weight: 700;
}


/* ---------- CONTENT BOXES ---------- */

.evidence {

    background:
        rgba(220,85,65,0.075);

    border-left:
        4px solid #d95a4d;

    border-radius: 11px;

    padding: 15px;

    margin-bottom: 10px;
}


.action {

    background:
        rgba(65,140,215,0.075);

    border-left:
        4px solid #4d9cdb;

    border-radius: 11px;

    padding: 15px;

    margin-bottom: 10px;
}


.hazard {

    background:
        rgba(210,160,60,0.075);

    border-left:
        4px solid #d3a047;

    border-radius: 11px;

    padding: 15px;

    margin-bottom: 10px;
}


.safe {

    background:
        rgba(40,180,115,0.075);

    border:
        1px solid
        rgba(40,180,115,0.19);

    border-radius: 14px;

    padding: 18px;
}


.review {

    background:
        rgba(215,165,55,0.075);

    border:
        1px solid
        rgba(215,165,55,0.19);

    border-radius: 14px;

    padding: 18px;
}


.danger {

    background:
        rgba(190,55,50,0.10);

    border:
        1px solid
        rgba(220,80,65,0.22);

    border-radius: 14px;

    padding: 18px;
}


.muted {

    color: #7f8b9a;

    font-size: 13px;
}


/* ---------- FOOTER ---------- */

.footer {

    text-align: center;

    color: #667381;

    font-size: 12px;

    line-height: 1.6;

    padding-top: 26px;
}

</style>
""",
    unsafe_allow_html=True
)

# ============================================================
# VISUAL ELEVATION LAYER
# ============================================================

st.markdown(
    """
<style>
.result-hero {
    border-radius: 22px;
    padding: 26px 28px;
    margin: 18px 0 20px 0;
    background: linear-gradient(135deg, rgba(16,24,36,0.98), rgba(11,17,27,0.95));
    border: 1px solid rgba(255,255,255,0.10);
    box-shadow: 0 18px 50px rgba(0,0,0,0.28);
}
.result-hero-critical {
    border-color: rgba(235,82,72,0.55);
    background: radial-gradient(circle at 100% 0%, rgba(225,62,50,0.18), transparent 32%), linear-gradient(135deg, rgba(32,16,20,0.98), rgba(12,17,25,0.96));
}
.result-hero-safe {
    border-color: rgba(55,196,132,0.35);
    background: radial-gradient(circle at 100% 0%, rgba(45,190,125,0.12), transparent 32%), linear-gradient(135deg, rgba(13,29,24,0.98), rgba(11,19,26,0.96));
}
.result-hero-review {
    border-color: rgba(226,178,67,0.38);
    background: radial-gradient(circle at 100% 0%, rgba(220,175,57,0.12), transparent 32%), linear-gradient(135deg, rgba(31,28,18,0.98), rgba(12,18,25,0.96));
}
.result-kicker {
    color: #92a0b2;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1.3px;
    font-weight: 800;
}
.result-headline {
    font-size: 34px;
    line-height: 1.0;
    font-weight: 900;
    margin: 8px 0 8px 0;
    letter-spacing: -0.8px;
}
.result-subline {
    color: #b5c0ce;
    font-size: 14px;
    line-height: 1.55;
}
.stat-tile {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 15px;
    padding: 15px 16px;
    min-height: 92px;
}
.stat-label {
    color: #7f91a5;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    font-weight: 800;
}
.stat-value {
    color: #f1f5f9;
    font-size: 19px;
    font-weight: 850;
    margin-top: 8px;
    line-height: 1.15;
}
.stat-note {
    color: #8695a6;
    font-size: 11px;
    margin-top: 5px;
}
.decision-strip {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 14px;
}
.chip {
    display: inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.08);
    color: #c3cfdb;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.35px;
}
.chip-red {
    border-color: rgba(235,82,72,0.35);
    background: rgba(235,82,72,0.10);
    color: #ff9a90;
}
.chip-green {
    border-color: rgba(55,196,132,0.30);
    background: rgba(55,196,132,0.08);
    color: #82e3b8;
}
.chip-yellow {
    border-color: rgba(226,178,67,0.30);
    background: rgba(226,178,67,0.08);
    color: #ebcb78;
}
.evidence-quote {
    border: 1px solid rgba(255,255,255,0.075);
    border-left: 4px solid #5a9ee8;
    background: rgba(45,88,130,0.09);
    border-radius: 13px;
    padding: 15px 17px;
    margin: 8px 0;
    color: #dbe6f1;
    line-height: 1.55;
    font-size: 13px;
}
.action-hero {
    border: 1px solid rgba(77,156,219,0.28);
    background: linear-gradient(135deg, rgba(55,113,170,0.13), rgba(15,27,42,0.80));
    border-radius: 16px;
    padding: 19px;
    margin: 8px 0;
}
.historical-card {
    border: 1px solid rgba(185,133,255,0.28);
    background: linear-gradient(135deg, rgba(115,74,164,0.12), rgba(16,20,31,0.92));
    border-radius: 17px;
    padding: 20px;
    margin: 12px 0;
}
div.stButton > button {
    border-radius: 12px;
    min-height: 46px;
    font-weight: 800;
}
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.065);
    border-radius: 14px;
    padding: 10px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10,16,25,.98), rgba(7,11,17,.98));
    border-right: 1px solid rgba(255,255,255,.06);
}

[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    letter-spacing: .2px;
}

.heatmap-legend {
    display:flex; gap:8px; flex-wrap:wrap; margin:5px 0 15px;
}
.heatmap-legend span {
    padding:5px 9px; border-radius:999px; font-size:10px; font-weight:850;
    border:1px solid rgba(255,255,255,.08); color:#d9e2ec;
}

</style>
""",
    unsafe_allow_html=True
)



# ============================================================
# PREMIUM HSE CONTROL-ROOM VISUAL LAYER
# ============================================================

st.markdown(
    """
<style>
.sentinel-topbar{border:1px solid rgba(255,255,255,.08);background:linear-gradient(105deg,rgba(13,24,38,.94),rgba(18,15,27,.88));border-radius:20px;padding:17px 20px;margin:4px 0 18px;box-shadow:0 14px 42px rgba(0,0,0,.22);}
.sentinel-brand{font-size:12px;letter-spacing:1.5px;text-transform:uppercase;font-weight:900;color:#a9bbd0;}
.sentinel-caption{color:#718399;font-size:11px;margin-top:4px;}
.queue-shell{border:1px solid rgba(236,77,68,.28);background:linear-gradient(135deg,rgba(80,22,26,.22),rgba(11,17,25,.92));border-radius:22px;padding:20px;margin:10px 0 24px;box-shadow:0 18px 52px rgba(0,0,0,.20);}
.queue-title{font-size:21px;font-weight:900;letter-spacing:-.3px;}
.queue-subtitle{color:#9baabd;font-size:12px;margin-top:4px;margin-bottom:15px;}
.alert-card{border:1px solid rgba(255,255,255,.08);background:rgba(255,255,255,.035);border-radius:17px;padding:17px;margin:9px 0;}
.alert-card-critical{border-left:5px solid #e5534b;}
.alert-card-high{border-left:5px solid #e18b42;}
.alert-id{color:#8797aa;font-size:10px;letter-spacing:1px;font-weight:900;}
.alert-risk{font-size:24px;font-weight:950;line-height:1;margin-top:5px;}
.alert-report{color:#d6dee8;font-size:13px;line-height:1.55;margin-top:10px;}
.queue-note{border-radius:13px;padding:12px 14px;background:rgba(255,255,255,.025);border:1px solid rgba(255,255,255,.06);color:#aab8c8;font-size:11px;}
.hse-status-pill{display:inline-block;padding:6px 10px;border-radius:999px;background:rgba(229,83,75,.10);border:1px solid rgba(229,83,75,.28);color:#ffaaa2;font-size:10px;font-weight:900;letter-spacing:.8px;}
.manager-action{border:1px solid rgba(76,185,135,.24);background:rgba(46,154,108,.08);border-radius:13px;padding:11px 13px;color:#9ce3c2;font-size:11px;margin-top:8px;}
.signal-panel{border:1px solid rgba(65,160,220,.24);background:linear-gradient(135deg,rgba(24,54,78,.18),rgba(10,17,27,.92));border-radius:18px;padding:17px 18px;margin:12px 0 20px;box-shadow:0 14px 40px rgba(0,0,0,.18);}
.signal-head-row{display:flex;justify-content:space-between;gap:14px;align-items:center;flex-wrap:wrap;}
.signal-title{font-size:17px;font-weight:900;color:#edf4fb;margin-top:4px;}
.signal-score-badge{padding:7px 11px;border-radius:999px;border:1px solid rgba(87,179,231,.25);background:rgba(70,150,205,.09);color:#a7d9f4;font-size:10px;font-weight:900;letter-spacing:.7px;}
.signal-chip-row{display:flex;flex-wrap:wrap;gap:7px;margin-top:12px;}
.signal-chip{display:inline-block;padding:6px 9px;border-radius:999px;background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.08);color:#d9e6f1;font-size:10px;font-weight:850;}
.signal-evidence{color:#bdcbd9;font-size:11px;line-height:1.65;margin-top:11px;}
.signal-foot{color:#718399;font-size:10px;line-height:1.45;margin-top:11px;}
</style>
""",
    unsafe_allow_html=True
)

# ============================================================
# HEADER
# ============================================================

if MODEL_READY:

    st.markdown(
        '<div class="status">'
        '● SIF INTELLIGENCE ENGINE ONLINE'
        '</div>',
        unsafe_allow_html=True
    )

else:

    st.markdown(
        '<div class="status-off">'
        '● ML ENGINE ERROR'
        '</div>',
        unsafe_allow_html=True
    )

    st.error(
        MODEL_ERROR
    )


st.markdown(
    '<div class="hero-title">'
    '🛡️ OIL-SIF Sentinel'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-subtitle">'
    'Safety Intelligence & Early Serious Injury and '
    'Fatality Precursor Detection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="sentinel-topbar">
        <div class="sentinel-brand">OIL / HSSE COMMAND VIEW · SIF SENTINEL</div>
        <div class="sentinel-caption">Observe → Assess → Prioritize → Escalate → Close only after HSE action</div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🎛️ Operations")

    page = st.radio(
        "Navigate",
        [
            "Executive Overview",
            "Analyze Report",
            "Risk Heatmaps",
            "Incident Intelligence",
        ]
    )

    st.divider()

    st.subheader("📱 Responder Alert")

    phone = st.text_input(
        "Responder mobile",
        placeholder="+91XXXXXXXXXX"
    )

    st.caption(
        "SMS requires configured SMS API credentials."
    )

    st.divider()

    st.caption(
        "Core Machine Learning"
    )

    st.write(
        "TF-IDF + Linear SVM"
    )

    st.caption(
        "Natural Language Processing"
    )

    st.write(
        "NLP + Semantic Analysis"
    )

    st.caption(
        "Safety Intelligence"
    )

    st.write(
        "SIF + LSR + Risk + Evidence"
    )


# ============================================================
# LOAD REPORTS
# ============================================================

rows = load_reports()

if rows:

    saved_df = pd.DataFrame(
        rows
    )

else:

    saved_df = pd.DataFrame()


active_hse_alerts = open_hse_alerts()


if not saved_df.empty:

    if "sif_prediction" in saved_df.columns:

        saved_df[
            "sif_prediction"
        ] = (
            pd.to_numeric(
                saved_df[
                    "sif_prediction"
                ],
                errors="coerce"
            )
            .fillna(0)
            .astype(int)
        )

    if "score" in saved_df.columns:

        saved_df[
            "score"
        ] = (
            pd.to_numeric(
                saved_df[
                    "score"
                ],
                errors="coerce"
            )
            .fillna(0)
        )


# One-shot alarm flag for the current analysis.
if "alarm_pending" not in st.session_state:
    st.session_state.alarm_pending = False


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    st.markdown(
        '<div class="section-title">'
        'Executive Safety Overview'
        '</div>',
        unsafe_allow_html=True
    )

    # ========================================================
    # LIVE HSE ACTION QUEUE
    # ========================================================

    active_hse_alerts = open_hse_alerts()

    if active_hse_alerts:
        st.markdown(
            f"""
            <div class="queue-shell">
                <div class="hse-status-pill">● {len(active_hse_alerts)} OPEN HSE ACTION{'S' if len(active_hse_alerts) != 1 else ''}</div>
                <div class="queue-title" style="margin-top:10px;">🚨 Live Serious-Risk Action Queue</div>
                <div class="queue-subtitle">HIGH/CRITICAL SIF observations remain visible until the HSE manager records ACTION TAKEN.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for alert in active_hse_alerts:
            alert_risk = str(alert.get("risk", "HIGH")).upper()
            alert_score = alert.get("score")
            score_text = f"{int(alert_score)}/100" if alert_score not in (None, "", "nan") else "N/E"
            card_class = "alert-card-critical" if alert_risk == "CRITICAL" else "alert-card-high"
            hazards_text = ", ".join(clean_list(alert.get("hazards"))) or "Hazard details require HSE review"
            action_text = alert.get("recommended_action", "Immediate HSE review and control verification required.")
            st.markdown(
                f"""
                <div class="alert-card {card_class}">
                    <div class="alert-id">OPEN ALERT · {alert.get('alert_id','—')} · {alert.get('created_at','')}</div>
                    <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-end;flex-wrap:wrap;">
                        <div>
                            <div class="alert-risk">{alert_risk} <span style="font-size:14px;color:#8795a6;">· {score_text}</span></div>
                            <div style="color:#98a8ba;font-size:11px;margin-top:5px;">{alert.get('location','Unknown')} · {alert.get('life_saving_rule','Unknown')}</div>
                        </div>
                        <div style="color:#ffaaa2;font-size:11px;font-weight:900;">SIF POTENTIAL · YES</div>
                    </div>
                    <div class="alert-report"><b>Observer report:</b> {alert.get('report','')}</div>
                    <div class="queue-note" style="margin-top:10px;"><b>Hazard:</b> {hazards_text}</div>
                    <div class="manager-action"><b>Required HSE action:</b> {action_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            ac1, ac2 = st.columns([5, 1.5])
            with ac1:
                st.caption("OPEN · remains on the dashboard until explicitly closed by HSE.")
            with ac2:
                if st.button("✅ ACTION TAKEN", key=f"action_taken_{alert.get('alert_id')}", width="stretch"):
                    if mark_alert_action_taken(alert.get("alert_id"), "HSE Manager"):
                        st.success(f"Alert {alert.get('alert_id')} closed — ACTION TAKEN recorded.")
                        st.rerun()
                    else:
                        st.error("Could not update the HSE action queue.")
    else:
        st.markdown(
            """
            <div class="queue-shell" style="border-color:rgba(76,185,135,.20);background:linear-gradient(135deg,rgba(20,65,48,.14),rgba(11,17,25,.92));">
                <div class="hse-status-pill" style="background:rgba(76,185,135,.09);border-color:rgba(76,185,135,.22);color:#9ce3c2;">● ALL PRIORITY ACTIONS CLEARED</div>
                <div class="queue-title" style="margin-top:10px;">HSE Action Queue Clear</div>
                <div class="queue-subtitle" style="margin-bottom:0;">New HIGH/CRITICAL SIF observations will appear here automatically after analysis.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


    if saved_df.empty:

        st.markdown(
            """
            <div class="panel">

            <b>No saved safety intelligence yet.</b>

            <br><br>

            Analyze and save safety reports to populate
            this management view.

            </div>
            """,
            unsafe_allow_html=True
        )


    else:

        total = len(
            saved_df
        )

        sif_total = int(
            saved_df[
                "sif_prediction"
            ].sum()
        )

        critical_total = int(
            (
                saved_df["risk"]
                == "CRITICAL"
            ).sum()
        )

        high_total = int(
            (
                saved_df["risk"]
                == "HIGH"
            ).sum()
        )


        # ====================================================
        # KPI ROW
        # ====================================================

        a, b, c, d = st.columns(
            4
        )


        a.metric(
            "Reports Analyzed",
            total
        )

        b.metric(
            "SIF Potential",
            sif_total
        )

        c.metric(
            "Critical Risk",
            critical_total
        )

        d.metric(
            "High Risk",
            high_total
        )


        # ====================================================
        # MANAGEMENT ALERT
        # ====================================================

        if critical_total > 0:

            st.markdown(
                f"""
                <div class="danger">

                <b>
                🚨 MANAGEMENT ATTENTION REQUIRED
                </b>

                <br><br>

                {critical_total}
                critical safety report(s)
                require priority review.

                </div>
                """,
                unsafe_allow_html=True
            )


        # ====================================================
        # RISK CHARTS
        # ====================================================

        left, right = st.columns(
            2
        )


        with left:

            st.markdown(
                "### 📊 Risk Distribution"
            )

            risk_order = [
                "LOW",
                "MEDIUM",
                "HIGH",
                "CRITICAL"
            ]

            risk_counts = (
                saved_df[
                    "risk"
                ]
                .value_counts()
                .reindex(
                    risk_order,
                    fill_value=0
                )
                .reset_index()
            )

            risk_counts.columns = [
                "Risk",
                "Reports"
            ]

            fig = px.bar(
                risk_counts,
                x="Risk",
                y="Reports",
                text="Reports",
                category_orders={"Risk": risk_order},
                color="Risk",
                color_discrete_map=RISK_COLORS,
            )

            fig.update_layout(
                height=330,

                paper_bgcolor=
                    "rgba(0,0,0,0)",

                plot_bgcolor=
                    "rgba(0,0,0,0)",

                font={
                    "color":
                        "white"
                },

                showlegend=False,

                margin=dict(
                    l=20,
                    r=20,
                    t=20,
                    b=40
                )
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )


        with right:

            st.markdown(
                "### 🎯 SIF vs Non-SIF"
            )

            pie_df = pd.DataFrame(
                {
                    "Classification": [
                        "SIF Potential",
                        "Non-SIF"
                    ],

                    "Reports": [
                        sif_total,
                        total - sif_total
                    ],
                }
            )


            fig = px.pie(
                pie_df,
                names="Classification",
                values="Reports",
                hole=0.62,
                color="Classification",
                color_discrete_map=SIF_COLORS,
            )


            fig.update_layout(
                height=330,

                paper_bgcolor=
                    "rgba(0,0,0,0)",

                font={
                    "color":
                        "white"
                },

                margin=dict(
                    l=10,
                    r=10,
                    t=20,
                    b=20
                )
            )


            st.plotly_chart(
                fig,
                width="stretch"
            )


        # ====================================================
        # TREND
        # ====================================================

        st.markdown(
            "### 📈 Risk Trend"
        )


        trend = saved_df.copy()


        if "time" in trend.columns:

            trend[
                "time"
            ] = pd.to_datetime(
                trend[
                    "time"
                ],
                errors="coerce"
            )

            trend = trend.dropna(
                subset=["time"]
            )


        if not trend.empty:

            trend[
                "risk_value"
            ] = (
                trend[
                    "risk"
                ]
                .map(
                    {
                        "LOW": 1,
                        "MEDIUM": 2,
                        "HIGH": 3,
                        "CRITICAL": 4,
                    }
                )
                .fillna(1)
            )


            trend = trend.sort_values(
                "time"
            )


            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=trend["time"], y=trend["risk_value"], mode="lines+markers",
                line={"color":"#8391a3","width":2},
                marker={
                    "size":9,
                    "color":[RISK_COLORS.get(str(x).upper(), "#8391a3") for x in trend["risk"]],
                    "line":{"color":"rgba(255,255,255,.65)","width":1}
                },
                hovertemplate="%{x}<br>%{y}<extra></extra>"
            ))

            fig.update_yaxes(
                tickmode="array",
                tickvals=[1,2,3,4],
                ticktext=["LOW","MEDIUM","HIGH","CRITICAL"]
            )


            fig.update_layout(
                height=300,

                paper_bgcolor=
                    "rgba(0,0,0,0)",

                plot_bgcolor=
                    "rgba(0,0,0,0)",

                font={
                    "color":
                        "white"
                },

                yaxis_title=
                    "Risk Level",

                xaxis_title=
                    "Time"
            )


            st.plotly_chart(
                fig,
                width="stretch"
            )


        # ====================================================
        # LSR DISTRIBUTION
        # ====================================================

        if (
            "life_saving_rule"
            in saved_df.columns
        ):

            rules = saved_df[
                saved_df[
                    "life_saving_rule"
                ].notna()
            ][
                "life_saving_rule"
            ]


            rules = rules[
                rules != "Unknown"
            ]


            if not rules.empty:

                st.markdown(
                    "### 🛡️ Life-Saving Rule Distribution"
                )


                rule_counts = (
                    rules
                    .value_counts()
                    .reset_index()
                )


                rule_counts.columns = [
                    "Rule",
                    "Reports"
                ]


                fig = px.bar(
                    rule_counts,
                    x="Reports",
                    y="Rule",
                    orientation="h",
                    text="Reports"
                )


                fig.update_layout(
                    height=360,

                    paper_bgcolor=
                        "rgba(0,0,0,0)",

                    plot_bgcolor=
                        "rgba(0,0,0,0)",

                    font={
                        "color":
                            "white"
                    },

                    showlegend=False
                )


                st.plotly_chart(
                    fig,
                    width="stretch"
                )


        # ====================================================
        # MAP
        # ====================================================

        st.markdown(
            "### 📍 Incident Risk Map"
        )


        if (
            "lat" in saved_df.columns
            and "lon" in saved_df.columns
        ):

            map_df = saved_df[
                [
                    "lat",
                    "lon"
                ]
            ].copy()


            map_df[
                "lat"
            ] = pd.to_numeric(
                map_df["lat"],
                errors="coerce"
            )


            map_df[
                "lon"
            ] = pd.to_numeric(
                map_df["lon"],
                errors="coerce"
            )


            map_df = map_df.dropna()


            if not map_df.empty:

                st.map(
                    map_df,
                    width="stretch"
                )


        # ====================================================
        # HEATMAP
        # ====================================================

        render_risk_sif_heatmap(saved_df)



# ============================================================
# RISK HEATMAPS
# ============================================================

elif page == "Risk Heatmaps":

    st.markdown(
        '<div class="section-title">🌡️ Risk Heatmaps</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="panel"><b>OIL / HSSE Risk Intelligence</b><br>'
        '<span class="muted">Risk color is consistent across the command dashboard: '
        'green = LOW, amber = MEDIUM, orange = HIGH, red = CRITICAL.</span></div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="heatmap-legend">'
        '<span style="background:#39b87f22;border-color:#39b87f66;">LOW</span>'
        '<span style="background:#e4b84d22;border-color:#e4b84d66;">MEDIUM</span>'
        '<span style="background:#ee8b3a22;border-color:#ee8b3a66;">HIGH</span>'
        '<span style="background:#ef4e4e22;border-color:#ef4e4e66;">CRITICAL</span>'
        '</div>',
        unsafe_allow_html=True
    )

    if saved_df.empty:
        st.info("Analyze and save reports to populate the heatmaps.")
    else:
        render_risk_sif_heatmap(saved_df, "🔥 Overall Risk / SIF Heatmap")
        render_location_risk_heatmap(saved_df)

        if "time" in saved_df.columns:
            st.markdown("### 📈 Risk Trend")
            trend = saved_df.copy()
            trend["time"] = pd.to_datetime(trend["time"], errors="coerce")
            trend = trend.dropna(subset=["time"]).sort_values("time")
            if not trend.empty:
                trend["risk_value"] = trend["risk"].map({"LOW":1,"MEDIUM":2,"HIGH":3,"CRITICAL":4}).fillna(1)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=trend["time"], y=trend["risk_value"], mode="lines+markers",
                    line={"color":"#8391a3","width":2},
                    marker={
                        "size":9,
                        "color":[RISK_COLORS.get(str(x).upper(), "#8391a3") for x in trend["risk"]],
                        "line":{"color":"rgba(255,255,255,.65)","width":1}
                    },
                    hovertemplate="%{x}<br>Risk score level: %{y}<extra></extra>"
                ))
                _style_plot(fig, 320)
                fig.update_yaxes(tickmode="array", tickvals=[1,2,3,4], ticktext=["LOW","MEDIUM","HIGH","CRITICAL"], title="Risk Level")
                fig.update_xaxes(title="Time")
                st.plotly_chart(fig, width="stretch")


# ============================================================
# ANALYZE REPORT
# ============================================================

elif page == "Analyze Report":

    st.markdown(
        '<div class="section-title">'
        '🔍 Safety Report Analysis'
        '</div>',
        unsafe_allow_html=True
    )


    st.markdown(
        """
        <div class="panel">

        <b>
        Describe an incident, unsafe act,
        unsafe condition or near miss in your own words.
        </b>

        <br><br>

        <span class="muted">
        NLP + ML analyzes the narrative and extracts
        SIF potential, Life-Saving Rules, hazards,
        missing controls, evidence and recommended action.
        </span>

        </div>
        """,
        unsafe_allow_html=True
    )


    # ========================================================
    # REPORT INPUT
    # ========================================================

    report = st.text_area(
        "Safety Report",

        height=220,

        placeholder=(
            "Example:\n"
            "The electrician was working on a panel "
            "that was still live, but the electrical "
            "source had not been isolated before maintenance."
        ),

        label_visibility="collapsed"
    )


    location = st.selectbox(
        "Incident Location",
        list(
            SITE_LOCATIONS.keys()
        )
    )


    analyze_button = st.button(
        "🚨 ANALYZE REPORT",
        type="primary",
        width="stretch"
    )


    # ========================================================
    # ANALYSIS
    # ========================================================

    if analyze_button:

        if not report.strip():

            st.warning(
                "Please enter a safety report."
            )


        elif not MODEL_READY:

            st.error(
                f"ML model is not ready.\n\n"
                f"{MODEL_ERROR}"
            )


        else:

            with st.spinner(
                "Running NLP + SIF safety analysis..."
            ):

                try:

                    result = analyze_report(
                        report
                    )

                except Exception as e:

                    st.error(
                        f"Analysis failed: {e}"
                    )

                    result = None


            if result is not None:

                fallback_matches = detect(
                    report
                )


                sif_prediction = int(
                    result.get(
                        "sif_prediction",
                        0
                    )
                )


                ml_prediction = int(
                    result.get(
                        "ml_prediction",
                        sif_prediction
                    )
                )


                lsr = result.get(
                    "life_saving_rule",
                    "Unknown"
                )


                hazards = clean_list(
                    result.get(
                        "hazards"
                    )
                )


                missing_controls = clean_list(
                    result.get(
                        "missing_controls"
                    )
                )


                evidence = clean_list(
                    result.get(
                        "evidence"
                    )
                )


                explanation = str(
                    result.get(
                        "explanation",
                        ""
                    )
                ).strip()


                recommended_action = str(
                    result.get(
                        "recommended_action",
                        ""
                    )
                ).strip()


                # ------------------------------------------------
                # LSR FALLBACK
                # ------------------------------------------------

                if (
                    lsr == "Unknown"
                    and fallback_matches
                ):

                    lsr = fallback_matches[
                        0
                    ]["rule"]


                # ------------------------------------------------
                # RECOMMENDATION FALLBACK
                # ------------------------------------------------

                if (
                    not recommended_action
                    and fallback_matches
                ):

                    fallback_controls = (
                        get_recommendations(
                            fallback_matches
                        )
                    )


                    if fallback_controls:

                        recommended_action = (
                            fallback_controls[0]
                        )


                if not recommended_action:

                    recommended_action = (
                        "Have a competent HSE person "
                        "review the task and verify "
                        "the applicable safety controls "
                        "before work continues."
                    )


                # ------------------------------------------------
                # RISK
                # ------------------------------------------------

                score, risk = calculate_risk(
                    sif_prediction,
                    lsr,
                    hazards,
                    missing_controls,
                    evidence,
                    fallback_matches
                )

                # Use the refined backend's context-aware risk hint so
                # completed controls/vague reports cannot be re-promoted
                # by the legacy frontend signal counter.
                if result.get("risk_score_hint") is not None:
                    score = int(result.get("risk_score_hint", score))
                if result.get("risk_level_hint"):
                    risk = str(result.get("risk_level_hint"))

                # A pure historical case has no evidence establishing today's
                # operational risk. Do not display the legacy 0/20 score as if
                # it were a proven safe condition. The historical event's own
                # severity/priority is shown separately below.
                current_risk_not_established = (
                    result.get("current_risk_level") == "NOT ESTABLISHED"
                    or risk == "NOT ESTABLISHED"
                )
                if current_risk_not_established:
                    score = None
                    risk = "NOT ESTABLISHED"

                # ------------------------------------------------
                # SEMANTIC STATUS
                # ------------------------------------------------

                semantic_level = semantic_status(
                    result
                )


                # ------------------------------------------------
                # LOCATION
                # ------------------------------------------------

                coords = SITE_LOCATIONS[
                    location
                ]


                # ------------------------------------------------
                # FINAL RESULT
                # ------------------------------------------------

                final_result = {

                    "time":
                        datetime.now().isoformat(
                            timespec="seconds"
                        ),

                    "report":
                        report,

                    "location":
                        location,

                    "lat":
                        coords["lat"],

                    "lon":
                        coords["lon"],

                    "sif_prediction":
                        sif_prediction,

                    "ml_prediction":
                        ml_prediction,

                    "life_saving_rule":
                        lsr,

                    "hazards":
                        hazards,

                    "missing_controls":
                        missing_controls,

                    "evidence":
                        evidence,

                    "explanation":
                        explanation,

                    "recommended_action":
                        recommended_action,

                    "risk":
                        risk,

                    "score":
                        score,

                    "semantic_level":
                        semantic_level,

                    "incident_status":
                        result.get(
                            "incident_status",
                            "UNKNOWN"
                        ),

                    "incident_type":
                        result.get(
                            "incident_type",
                            "Unknown"
                        ),

                    "historical_incident":
                        result.get(
                            "historical_incident",
                            "No reliable match"
                        ),

                    "historical_match_confidence":
                        result.get(
                            "historical_match_confidence",
                            "NONE"
                        ),

                    "historical_severity":
                        result.get(
                            "historical_severity",
                            "Not established"
                        ),

                    "historical_factors":
                        clean_list(
                            result.get(
                                "historical_factors"
                            )
                        ),

                    "consequences":
                        clean_list(
                            result.get(
                                "consequences"
                            )
                        ),

                    "lessons_learned":
                        clean_list(
                            result.get(
                                "lessons_learned"
                            )
                        ),

                    "missing_information":
                        clean_list(
                            result.get(
                                "missing_information"
                            )
                        ),

                    "control_status":
                        result.get(
                            "control_status",
                            "NOT ESTABLISHED"
                        ),

                    "evidence_sufficiency":
                        result.get(
                            "evidence_sufficiency",
                            "LIMITED"
                        ),

                    "confidence":
                        result.get(
                            "confidence",
                            50
                        ),

                    "decision_basis":
                        result.get(
                            "decision_basis",
                            "ML BASELINE + SEMANTIC REVIEW"
                        ),

                    "context_hits":
                        clean_list(
                            result.get(
                                "context_hits"
                            )
                        ),

                    "risk_score_hint":
                        result.get(
                            "risk_score_hint"
                        ),

                    "risk_level_hint":
                        result.get(
                            "risk_level_hint"
                        ),

                    "current_risk_score":
                        result.get(
                            "current_risk_score"
                        ),

                    "current_risk_level":
                        result.get(
                            "current_risk_level"
                        ),

                    "historical_risk_score":
                        result.get(
                            "historical_risk_score"
                        ),

                    "historical_risk_level":
                        result.get(
                            "historical_risk_level"
                        ),

                    "llm_available":
                        result.get(
                            "llm_available",
                            False
                        ),

                    "llm_error":
                        result.get(
                            "llm_error",
                            ""
                        ),

                    "hazard_families":
                        clean_list(
                            result.get(
                                "hazard_families"
                            )
                        ),

                    "hazard_signal_score":
                        result.get(
                            "hazard_signal_score",
                            0
                        ),

                    "hazard_signal_evidence":
                        clean_list(
                            result.get(
                                "hazard_signal_evidence"
                            )
                        ),

                    "natural_language_screening":
                        result.get(
                            "natural_language_screening",
                            "STANDARD"
                        ),
                }


                st.session_state.result = (
                    final_result
                )

                # Additive: persist every new HIGH/CRITICAL SIF observation
                # in the HSE action queue without changing existing save logic.
                if sif_prediction == 1 and risk in {"HIGH", "CRITICAL"}:
                    ok_queue, queued_alert = register_open_alert(final_result)
                    st.session_state["last_alert_id"] = queued_alert.get("alert_id")
                    st.session_state["last_alert_registered"] = bool(ok_queue)

                # Trigger only for SIF + HIGH/CRITICAL.
                st.session_state.alarm_pending = (
                    sif_prediction == 1
                    and risk in {"HIGH", "CRITICAL"}
                )


    # ========================================================
    # RESULT
    # ========================================================

    if "result" in st.session_state:

        r = st.session_state.result

        if st.session_state.get("alarm_pending", False):
            play_critical_alarm()
            st.session_state.alarm_pending = False


        sif = r[
            "sif_prediction"
        ]


        ml = r[
            "ml_prediction"
        ]


        lsr = r[
            "life_saving_rule"
        ]


        risk = r[
            "risk"
        ]


        score = r[
            "score"
        ]


        hazards = clean_list(
            r.get(
                "hazards"
            )
        )


        missing_controls = clean_list(
            r.get(
                "missing_controls"
            )
        )


        evidence = clean_list(
            r.get(
                "evidence"
            )
        )


        explanation = r.get(
            "explanation",
            ""
        )


        recommended_action = r.get(
            "recommended_action",
            ""
        )


        semantic_level = r.get(
            "semantic_level",
            "LIMITED"
        )

        incident_status = r.get(
            "incident_status",
            "UNKNOWN"
        )
        control_status = r.get(
            "control_status",
            "NOT ESTABLISHED"
        )
        evidence_sufficiency = r.get(
            "evidence_sufficiency",
            "LIMITED"
        )
        confidence = int(
            r.get(
                "confidence",
                50
            )
        )
        decision_basis = r.get(
            "decision_basis",
            "ML BASELINE + SEMANTIC REVIEW"
        )
        historical_incident = r.get(
            "historical_incident",
            "No reliable match"
        )
        historical_confidence = r.get(
            "historical_match_confidence",
            "NONE"
        )

        # V5 broad-input interpretation panel. This is additive: it exposes
        # what the safety reasoner actually found in ordinary observer text.
        input_interpretation = r.get("input_interpretation", {}) or {}
        interpreted_families = clean_list(input_interpretation.get("hazard_families"))
        positive_controls = clean_list(input_interpretation.get("positive_controls"))
        failed_controls = clean_list(input_interpretation.get("failed_controls"))

        if interpreted_families or positive_controls or failed_controls or historical_incident != "No reliable match":
            st.markdown(
                f"""
                <div class="insight-card" style="margin-bottom:14px;">
                  <div class="insight-label">NATURAL-LANGUAGE INTERPRETATION</div>
                  <div style="margin-top:8px;font-size:12px;color:#b9c7d8;">
                    <b>Hazard families:</b> {" · ".join(interpreted_families) if interpreted_families else "None established"}<br>
                    <b>Controls stated present:</b> {" · ".join(positive_controls[:5]) if positive_controls else "None established"}<br>
                    <b>Controls reported failed/missing:</b> {" · ".join(failed_controls[:5]) if failed_controls else "None stated"}
                  </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        if incident_status == "HISTORICAL INCIDENT":
            hero_class = "result-hero-review"
            headline = "HISTORICAL CASE + SAFETY ASSESSMENT"
            subline = (
                "Historical incident intelligence is shown alongside a separate "
                "assessment of current operational risk."
            )
        elif sif == 1 and risk in {"HIGH", "CRITICAL"}:
            hero_class = "result-hero-critical"
            headline = (
                "CRITICAL SIF POTENTIAL"
                if risk == "CRITICAL"
                else "HIGH SIF POTENTIAL"
            )
            subline = (
                "High-consequence safety evidence detected. "
                "Immediate HSE review is recommended."
            )
        elif incident_status == "NEAR MISS":
            hero_class = "result-hero-review"
            headline = "NEAR MISS IDENTIFIED"
            subline = (
                "The report indicates an event that nearly resulted in harm. "
                "Review the failed or missing controls."
            )
        elif sif == 0 and control_status == "PRESENT":
            hero_class = "result-hero-safe"
            headline = "CONTROLLED / NO SIF ESTABLISHED"
            subline = (
                "The report describes a completed safety control without "
                "evidence of current SIF exposure."
            )
        elif evidence_sufficiency == "LIMITED":
            hero_class = "result-hero-review"
            headline = "INSUFFICIENT EVIDENCE"
            subline = (
                "The available narrative is too limited for a reliable "
                "high-consequence classification."
            )
        else:
            hero_class = "result-hero-safe"
            headline = "NO SIF POTENTIAL ESTABLISHED"
            subline = (
                "No high-consequence SIF condition has been established "
                "from the available evidence."
            )

        chip_class = (
            "chip-red"
            if control_status == "MISSING / INADEQUATE"
            else "chip-green"
            if control_status == "PRESENT"
            else "chip-yellow"
        )

        st.markdown(
            f"""
            <div class="result-hero {hero_class}">
                <div class="result-kicker">
                    OIL-SIF SENTINEL · FINAL SAFETY ASSESSMENT
                </div>
                <div class="result-headline">{headline}</div>
                <div class="result-subline">{subline}</div>
                <div class="decision-strip">
                    <span class="chip">STATUS: {incident_status}</span>
                    <span class="chip {chip_class}">CONTROL: {control_status}</span>
                    <span class="chip">EVIDENCE: {evidence_sufficiency}</span>
                    <span class="chip">CONFIDENCE: {confidence}%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        k1, k2, k3, k4 = st.columns(4)

        with k1:
            st.markdown(
                f"""
                <div class="stat-tile">
                    <div class="stat-label">Current Risk Priority</div>
                    <div class="stat-value">
                        {"N/E" if score is None else f"{score}/100"}
                    </div>
                    <div class="stat-note">{risk}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with k2:
            st.markdown(
                f"""
                <div class="stat-tile">
                    <div class="stat-label">Incident Type</div>
                    <div class="stat-value" style="font-size:16px;">
                        {r.get("incident_type", "Unknown")}
                    </div>
                    <div class="stat-note">Event classification</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with k3:
            st.markdown(
                f"""
                <div class="stat-tile">
                    <div class="stat-label">Life-Saving Rule</div>
                    <div class="stat-value" style="font-size:15px;">
                        {lsr}
                    </div>
                    <div class="stat-note">Safety control domain</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with k4:
            st.markdown(
                f"""
                <div class="stat-tile">
                    <div class="stat-label">Decision Basis</div>
                    <div class="stat-value" style="font-size:13px;">
                        {decision_basis}
                    </div>
                    <div class="stat-note">Decision trace</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        if historical_incident != "No reliable match":
            hist_label = historical_incident
            hist_score = r.get("historical_risk_score")
            hist_level = r.get("historical_risk_level", "NOT ESTABLISHED")
            hist_score_text = (
                f"{int(hist_score)}/100"
                if hist_score is not None
                else "NOT ESTABLISHED"
            )
            current_text = (
                "NOT ESTABLISHED"
                if risk == "NOT ESTABLISHED"
                else f"{risk} · {score}/100"
            )
            st.markdown(
                f"""
                <div class="historical-card">
                    <div class="result-kicker">HISTORICAL INCIDENT INTELLIGENCE</div>
                    <div style="font-size:24px; font-weight:850; margin-top:7px;">
                        {hist_label}
                    </div>
                    <div style="color:#c2b0da; margin-top:6px;">
                        Match confidence: <b>{historical_confidence}</b>
                        &nbsp;·&nbsp;
                        Historical severity: <b>{r.get("historical_severity", "Not established")}</b>
                    </div>
                    <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:12px;">
                        <div class="stat-tile" style="flex:1; min-width:220px;">
                            <div class="stat-label">Described Historical Event Risk</div>
                            <div class="stat-value">{hist_score_text}</div>
                            <div class="stat-note">{hist_level} historical significance</div>
                        </div>
                        <div class="stat-tile" style="flex:1; min-width:220px;">
                            <div class="stat-label">Current Operational Risk</div>
                            <div class="stat-value" style="font-size:18px;">{current_text}</div>
                            <div class="stat-note">Based only on current evidence in this report</div>
                        </div>
                    </div>
                    <div style="color:#c8c1d4; margin-top:12px; line-height:1.55;">
                        Historical matching provides case-study context, severity,
                        contributing factors and lessons. It never cancels the
                        officer's current observation or forces a zero-risk result.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

                # ====================================================
        # NATURAL-LANGUAGE SAFETY SIGNALS
        # ====================================================

        hazard_families_ui = clean_list(
            r.get(
                "hazard_families"
            )
        )
        hazard_signal_score_ui = int(
            r.get(
                "hazard_signal_score",
                0
            ) or 0
        )

        if hazard_families_ui or hazard_signal_score_ui > 0:
            signal_rows = "".join(
                f'<span class="signal-chip">{family}</span>'
                for family in hazard_families_ui[:8]
            )
            signal_evidence_ui = clean_list(
                r.get(
                    "hazard_signal_evidence"
                )
            )
            evidence_preview = "<br>".join(
                f"• {item}" for item in signal_evidence_ui[:5]
            )
            st.markdown(
                f"""
                <div class="signal-panel">
                    <div class="signal-head-row">
                        <div>
                            <div class="result-kicker">NATURAL-LANGUAGE SAFETY SCREEN</div>
                            <div class="signal-title">Context captured from the observer's own wording</div>
                        </div>
                        <div class="signal-score-badge">SIGNAL SCORE · {hazard_signal_score_ui}</div>
                    </div>
                    <div class="signal-chip-row">{signal_rows or '<span class="signal-chip">No specific hazard family established</span>'}</div>
                    <div class="signal-evidence">{evidence_preview or 'No additional signal evidence recorded.'}</div>
                    <div class="signal-foot">The screening layer is designed to understand short, imperfect field language without requiring a predefined sentence.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ====================================================
        # HSE QUEUE CONFIRMATION
        # ====================================================

        if sif == 1 and risk in {"HIGH", "CRITICAL"} and st.session_state.get("last_alert_registered", False):
            st.markdown(
                f"""
                <div class="danger" style="margin:14px 0 18px 0;">
                    <div style="font-size:18px;font-weight:900;">🚨 HSE ACTION REQUIRED · ALERT {st.session_state.get('last_alert_id','—')}</div>
                    <div style="margin-top:6px;color:#c9d2dd;line-height:1.5;">
                        This {risk} SIF observation has been placed in the persistent HSE Action Queue.
                        It remains on the management dashboard until <b>ACTION TAKEN</b> is recorded.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ====================================================
        # THREAT ASSESSMENT
        # ====================================================

        st.markdown(
            "### 🎯 Threat Assessment"
        )


        a, b, c, d = st.columns(
            4
        )


        with a:

            if risk == "NOT ESTABLISHED":

                st.info(
                    "🕘 CURRENT SIF ASSESSMENT\n\n"
                    "NOT ESTABLISHED"
                )

            elif sif == 1:

                st.error(
                    "🚨 SIF POTENTIAL\n\n"
                    "DETECTED"
                )

            else:

                st.success(
                    "✅ SIF POTENTIAL\n\n"
                    "NOT DETECTED"
                )


        with b:

            if lsr != "Unknown":

                st.info(
                    "🛡️ LIFE-SAVING RULE\n\n"
                    f"{lsr}"
                )

            else:

                st.info(
                    "🛡️ LIFE-SAVING RULE\n\n"
                    "REVIEW REQUIRED"
                )


        with c:

            if risk == "NOT ESTABLISHED":

                st.info(
                    "⚪ CURRENT PRIORITY\n\n"
                    "NOT ESTABLISHED"
                )

            elif risk == "CRITICAL":

                st.error(
                    "🔴 PRIORITY\n\n"
                    "CRITICAL"
                )

            elif risk == "HIGH":

                st.error(
                    "🟠 PRIORITY\n\n"
                    "HIGH"
                )

            elif risk == "MEDIUM":

                st.warning(
                    "🟡 PRIORITY\n\n"
                    "MEDIUM"
                )

            else:

                st.success(
                    "🟢 PRIORITY\n\n"
                    "LOW"
                )


        with d:

            st.metric(
                "Current Risk Priority",
                "N/E" if score is None else f"{score}/100"
            )


        # ====================================================
        # SOFTWARE ALARM ALERT
        # ====================================================

        if sif == 1 and risk in {"HIGH", "CRITICAL"}:
            st.markdown(
                f"""
                <div class=\"danger\" style=\"text-align:center; margin:12px 0 18px 0;\">
                    <div style=\"font-size:30px; line-height:1.2;\">🚨 &nbsp;🔊</div>
                    <div style=\"font-size:18px; font-weight:800; margin-top:6px;\">SAFETY ALARM ACTIVE</div>
                    <div style=\"margin-top:6px; color:#c8d2df;\">
                        SIF potential detected with <b>{risk}</b> priority ({score}/100).
                        Immediate HSE review is recommended.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


        # ====================================================
        # NLP STATUS
        # ====================================================

        if semantic_level == "DETAILED":

            st.success(
                "🧠 NLP & Semantic Analysis: DETAILED"
            )

        elif semantic_level == "PARTIAL":

            st.info(
                "🧠 NLP & Semantic Analysis: PARTIAL"
            )

        elif semantic_level == "LIMITED":

            st.warning(
                "🧠 NLP & Semantic Analysis: "
                "LIMITED — insufficient detail for "
                "a specific interpretation."
            )

        else:

            st.warning(
                "🧠 NLP & Semantic Analysis: "
                "FALLBACK ACTIVE — core SIF screening "
                "and safety rules remain active."
            )


        # ====================================================
        # ANALYSIS LAYERS
        # ====================================================

        st.markdown(
            "### 🧠 Analysis Layers"
        )


        x1, x2, x3 = st.columns(
            3
        )


        with x1:

            st.markdown(
                f"""
                <div class="insight-card">

                <div class="insight-label">
                ML BASELINE
                </div>

                <br>

                <h3>
                {
                    "SIF DETECTED"
                    if ml == 1
                    else
                    "NON-SIF"
                }
                </h3>

                <br>

                <span class="muted">
                Initial TF-IDF + Linear SVM result
                </span>

                </div>
                """,
                unsafe_allow_html=True
            )


        with x2:

            nlp_title = {
                "DETAILED":
                    "DETAILED",

                "PARTIAL":
                    "PARTIAL",

                "LIMITED":
                    "LIMITED",

                "FALLBACK":
                    "FALLBACK",
            }.get(
                semantic_level,
                "FALLBACK"
            )


            nlp_description = {

                "DETAILED":
                    "Natural-language interpretation",

                "PARTIAL":
                    "Some semantic safety information",

                "LIMITED":
                    "Insufficient report detail",

                "FALLBACK":
                    "Deterministic safety layer active",
            }.get(
                semantic_level,
                "Deterministic safety layer active"
            )


            st.markdown(
                f"""
                <div class="insight-card">

                <div class="insight-label">
                NLP & SEMANTIC ANALYSIS
                </div>

                <br>

                <h3>
                {nlp_title}
                </h3>

                <br>

                <span class="muted">
                {nlp_description}
                </span>

                </div>
                """,
                unsafe_allow_html=True
            )


        with x3:

            final_text = (
                "CURRENT SIF REVIEW REQUIRED"
                if sif == 1
                else
                "CURRENT SIF NOT ESTABLISHED"
                if risk == "NOT ESTABLISHED"
                else
                "NO SIF FLAG"
            )


            st.markdown(
                f"""
                <div class="insight-card">

                <div class="insight-label">
                FINAL SAFETY DECISION
                </div>

                <br>

                <h3>
                {final_text}
                </h3>

                <br>

                <span class="muted">
                Hybrid assessment · Priority: {risk}
                </span>

                </div>
                """,
                unsafe_allow_html=True
            )


        # ====================================================
        # RISK GAUGE
        # ====================================================

        st.markdown(
            "### 📊 Current Risk Priority"
        )

        if risk == "NOT ESTABLISHED":
            st.info(
                "Current operational risk is not established from the historical case description alone. "
                "See the Historical Incident Intelligence panel for the described event's severity and risk significance."
            )
        else:
            gauge = go.Figure(
                go.Indicator(

                    mode="gauge+number",

                    value=score,

                    number={
                        "suffix": "/100",
                        "font": {
                            "size": 32
                        }
                    },

                    title={
                        "text":
                            "Management Priority"
                    },

                    gauge={

                        "axis": {
                            "range": [
                                0,
                                100
                            ]
                        },

                        "bar": {
                            "color":
                                "#d95b4d"
                        },

                        "bgcolor":
                            "#111722",

                        "borderwidth":
                            1,

                        "bordercolor":
                            "#2c3644",

                        "steps": [

                            {
                                "range": [
                                    0,
                                    40
                                ],

                                "color":
                                    "#12221d"
                            },

                            {
                                "range": [
                                    40,
                                    70
                                ],

                                "color":
                                    "#2b2418"
                            },

                            {
                                "range": [
                                    70,
                                    100
                                ],

                                "color":
                                    "#2a1818"
                            },
                        ],
                    },
                )
            )


            gauge.update_layout(
                height=290,

                margin=dict(
                    l=25,
                    r=25,
                    t=55,
                    b=10
                ),

                paper_bgcolor=
                    "rgba(0,0,0,0)",

                font={
                    "color":
                        "white"
                }
            )


            st.plotly_chart(
                gauge,
                width="stretch"
            )

        # ====================================================
        # HAZARDS
        # ====================================================

        if hazards:

            st.markdown(
                "### ⚠️ Detected Hazards"
            )


            for hazard in hazards:

                st.markdown(
                    f"""
                    <div class="hazard">

                    ⚠️ {hazard}

                    </div>
                    """,
                    unsafe_allow_html=True
                )


        # ====================================================
        # MISSING CONTROLS
        # ====================================================

        if missing_controls:

            st.markdown(
                "### 🚧 Missing / Inadequate Controls"
            )


            for control in missing_controls:

                st.markdown(
                    f"""
                    <div class="evidence">

                    • {control}

                    </div>
                    """,
                    unsafe_allow_html=True
                )


        # ====================================================
        # EVIDENCE
        # ====================================================

        if evidence:

            st.markdown(
                "### 🔎 Evidence"
            )


            for item in evidence:

                st.markdown(
                    f"""
                    <div class="evidence-quote">

                    <b>Evidence:</b> {item}

                    </div>
                    """,
                    unsafe_allow_html=True
                )


        # ====================================================
        # EXPLANATION + ACTION
        # ====================================================

        if explanation:

            st.markdown(
                "### 🧠 Why was it flagged?"
            )


            st.markdown(
                f"""
                <div class="panel">

                {explanation}

                </div>
                """,
                unsafe_allow_html=True
            )


        st.markdown(
            "### 💡 Recommended Action"
        )


        st.markdown(
            f"""
            <div class="action">

            {recommended_action}

            </div>
            """,
            unsafe_allow_html=True
        )


        # ====================================================
        # LOCATION
        # ====================================================

        # ====================================================
        # INFORMATION QUALITY / HISTORICAL INSIGHTS
        # ====================================================

        missing_information = clean_list(
            r.get("missing_information")
        )

        if missing_information:
            st.markdown(
                "### 🧩 Information Needed for Stronger Assessment"
            )
            for item in missing_information:
                st.markdown(
                    f"""
                    <div class="review" style="margin-bottom:8px;">
                        <b>• {item}</b>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        historical_factors = clean_list(
            r.get("historical_factors")
        )
        consequences = clean_list(
            r.get("consequences")
        )
        lessons_learned = clean_list(
            r.get("lessons_learned")
        )

        if historical_incident != "No reliable match":
            if historical_factors:
                st.markdown("### 🧾 Contributing Factors")
                for item in historical_factors:
                    st.markdown(
                        f"""
                        <div class="historical-card"
                             style="padding:12px 15px; margin:7px 0;">
                            • {item}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            if consequences:
                st.markdown("### 💥 Consequences / Impact")
                for item in consequences:
                    st.markdown(
                        f"""
                        <div class="danger" style="margin:7px 0;">
                            • {item}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            if lessons_learned:
                st.markdown("### 🎓 Lessons & Prevention")
                for item in lessons_learned:
                    st.markdown(
                        f"""
                        <div class="action-hero">
                            • {item}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

        # ====================================================
        # LOCATION
        # ====================================================
        st.markdown(
            "### 📍 Incident Location"
        )


        st.write(
            f"**{r['location']}** — "
            f"{r['lat']:.6f}, "
            f"{r['lon']:.6f}"
        )


        st.link_button(
            "🧭 OPEN ROUTE TO LOCATION",
            route(
                r["lat"],
                r["lon"]
            )
        )


        # ====================================================
        # ALERT + SAVE
        # ====================================================

        alert_col, save_col = st.columns(
            2
        )


        with alert_col:

            if phone:

                if st.button(
                    "📱 SEND SIF ALERT",
                    width="stretch"
                ):

                    message = (

                        f"SIF ALERT | "
                        f"{risk} | "
                        f"{r['location']} | "
                        f"SIF="
                        f"{'YES' if sif == 1 else 'NO'} | "
                        f"Priority="
                        f"{score}/100"
                    )


                    ok, msg = sms(
                        message,
                        phone
                    )


                    if ok:

                        st.success(
                            msg
                        )

                    else:

                        st.error(
                            msg
                        )


            else:

                st.info(
                    "Enter a responder number "
                    "in the sidebar to enable SMS."
                )


        with save_col:

            if st.button(
                "💾 SAVE ANALYSIS",
                width="stretch"
            ):

                save_report(
                    r
                )


                st.success(
                    "Analysis saved successfully."
                )


        # ====================================================
        # REPORT
        # ====================================================

        with st.expander(
            "📄 View submitted report"
        ):

            st.write(
                r["report"]
            )


        # ====================================================
        # TECHNICAL STATUS
        # ====================================================

        if not r.get(
            "llm_available",
            False
        ):

            llm_error = r.get(
                "llm_error",
                ""
            )

            if llm_error:

                # OpenRouter free-model exhaustion is an optional service-layer
                # limitation. Keep it informative rather than presenting the
                # entire safety analysis as broken.
                is_quota_issue = any(
                    marker in llm_error.lower()
                    for marker in (
                        "quota",
                        "rate limit",
                        "free-models-per-day",
                        "optional semantic llm",
                    )
                )

                with st.expander(
                    "Semantic AI layer status"
                ):
                    if is_quota_issue:
                        st.info(
                            "Optional semantic LLM is temporarily unavailable "
                            "because the OpenRouter free-model quota/rate limit was reached. "
                            "The local deterministic safety-intelligence layer is still active "
                            "for SIF detection, historical matching, controls, evidence, risk and recommendations."
                        )
                    else:
                        st.warning(llm_error)


# ============================================================
# INCIDENT INTELLIGENCE
# ============================================================

else:

    st.markdown(
        '<div class="section-title">'
        '📋 Incident Intelligence'
        '</div>',
        unsafe_allow_html=True
    )


    if saved_df.empty:

        st.info(
            "No saved reports yet."
        )


    else:

        # ====================================================
        # FILTERS
        # ====================================================

        f1, f2 = st.columns(
            2
        )


        with f1:

            selected_risk = st.multiselect(
                "Risk Level",
                [
                    "LOW",
                    "MEDIUM",
                    "HIGH",
                    "CRITICAL"
                ]
            )


        with f2:

            selected_sif = st.selectbox(
                "SIF Status",
                [
                    "All",
                    "SIF Potential",
                    "Non-SIF"
                ]
            )


        filtered = saved_df.copy()


        if selected_risk:

            filtered = filtered[
                filtered["risk"].isin(
                    selected_risk
                )
            ]


        if selected_sif == "SIF Potential":

            filtered = filtered[
                filtered[
                    "sif_prediction"
                ] == 1
            ]


        elif selected_sif == "Non-SIF":

            filtered = filtered[
                filtered[
                    "sif_prediction"
                ] == 0
            ]


        # ====================================================
        # KPIs
        # ====================================================

        a, b, c = st.columns(
            3
        )


        a.metric(
            "Visible Reports",
            len(filtered)
        )


        b.metric(
            "SIF Potential",

            int(
                filtered[
                    "sif_prediction"
                ].sum()
            )
            if not filtered.empty
            else 0
        )


        c.metric(
            "Critical Reports",

            int(
                (
                    filtered[
                        "risk"
                    ]
                    == "CRITICAL"
                ).sum()
            )
            if not filtered.empty
            else 0
        )


        # =================================================
        # HSE ACTION HISTORY
        # =================================================

        resolved_alerts = [
            a for a in load_hse_alerts()
            if str(a.get("status", "")).upper() == "ACTION TAKEN"
        ]

        if resolved_alerts:
            with st.expander(f"✅ HSE Action History · {len(resolved_alerts)} resolved", expanded=False):
                audit_rows = []
                for a in reversed(resolved_alerts[-25:]):
                    audit_rows.append({
                        "Alert ID": a.get("alert_id", ""),
                        "Risk": a.get("risk", ""),
                        "Score": a.get("score", ""),
                        "Location": a.get("location", ""),
                        "Status": a.get("status", "ACTION TAKEN"),
                        "Closed At": a.get("action_taken_at", ""),
                        "Closed By": a.get("action_taken_by", "HSE Manager"),
                    })
                st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)


        if not filtered.empty:

            # =================================================
            # TABLE
            # =================================================

            columns = [
                "time",
                "location",
                "risk",
                "score",
                "sif_prediction",
                "life_saving_rule"
            ]


            available = [
                col
                for col in columns
                if col in filtered.columns
            ]


            table = filtered[
                available
            ].copy()


            if (
                "sif_prediction"
                in table.columns
            ):

                table["SIF"] = (
                    table[
                        "sif_prediction"
                    ]
                    .map(
                        {
                            0: "NO",
                            1: "YES"
                        }
                    )
                )


                table = table.drop(
                    columns=[
                        "sif_prediction"
                    ]
                )


            st.dataframe(
                table,
                width="stretch",
                hide_index=True
            )


            # =================================================
            # HEATMAP
            # =================================================

            render_risk_sif_heatmap(filtered)


            # =================================================
            # LSR DISTRIBUTION
            # =================================================

            if (
                "life_saving_rule"
                in filtered.columns
            ):

                rules = filtered[
                    filtered[
                        "life_saving_rule"
                    ].notna()
                ][
                    "life_saving_rule"
                ]


                rules = rules[
                    rules != "Unknown"
                ]


                if not rules.empty:

                    st.markdown(
                        "### 🛡️ "
                        "Life-Saving Rule Distribution"
                    )


                    rule_counts = (
                        rules
                        .value_counts()
                        .reset_index()
                    )


                    rule_counts.columns = [
                        "Rule",
                        "Reports"
                    ]


                    fig = px.bar(
                        rule_counts,
                        x="Reports",
                        y="Rule",
                        orientation="h",
                        text="Reports"
                    )


                    fig.update_layout(
                        height=350,

                        paper_bgcolor=
                            "rgba(0,0,0,0)",

                        plot_bgcolor=
                            "rgba(0,0,0,0)",

                        font={
                            "color":
                                "white"
                        },

                        showlegend=False
                    )


                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )


            # =================================================
            # LOCATION MAP
            # =================================================

            if (
                "lat" in filtered.columns
                and "lon" in filtered.columns
            ):

                st.markdown(
                    "### 📍 Report Locations"
                )


                map_df = filtered[
                    [
                        "lat",
                        "lon"
                    ]
                ].copy()


                map_df[
                    "lat"
                ] = pd.to_numeric(
                    map_df[
                        "lat"
                    ],
                    errors="coerce"
                )


                map_df[
                    "lon"
                ] = pd.to_numeric(
                    map_df[
                        "lon"
                    ],
                    errors="coerce"
                )


                map_df = map_df.dropna()


                if not map_df.empty:

                    st.map(
                        map_df,
                        width="stretch"
                    )


        else:

            st.warning(
                "No reports match the selected filters."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">

    <b>OIL-SIF Sentinel — SIH26165</b>

    <br><br>

    AI-assisted screening for early identification
    of potential Serious Injury & Fatality precursors.

    <br><br>

    The trained ML classifier provides the primary
    SIF screening. NLP adds semantic interpretation
    of free-form safety narratives.

    <br><br>

    Risk Priority is a management-prioritization
    indicator, not an accident probability.

    <br><br>

    AI output supports HSE decision-making and does
    not replace site procedures or competent-person
    verification.

    </div>
    """,
    unsafe_allow_html=True
)