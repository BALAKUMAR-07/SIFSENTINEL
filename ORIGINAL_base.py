import os, json
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:
    from twilio.rest import Client
    TWILIO_OK = True
except Exception:
    TWILIO_OK = False

st.set_page_config(page_title="SIF Sentinel AI", page_icon="🛡️", layout="wide")
DATA = Path("data"); DATA.mkdir(exist_ok=True)
DB = DATA / "reports.json"

TRAIN = [
("confined space without gas testing and no standby person","confined_space"),
("entered tank without atmospheric testing","confined_space"),
("working at height without harness near an unprotected edge","height"),
("roof work without fall protection","height"),
("energized electrical panel opened without isolation","electrical"),
("live electrical work without lockout tagout","electrical"),
("crane lifted suspended load over workers","lifting"),
("no exclusion zone under suspended load","lifting"),
("vehicle reversing without a spotter near pedestrians","vehicle"),
("forklift operating near pedestrians without segregation","vehicle"),
("flammable vapor near welding hot work","fire"),
("gas leak close to an ignition source","fire"),
("toxic chemical fumes without respiratory protection","chemical"),
("chemical leak in process area","chemical"),
("high pressure line damaged and not isolated","pressure"),
("compressed gas cylinder unsecured","pressure"),
("machine guard removed while equipment was moving","machinery"),
("worker reached into rotating machinery","machinery"),
("oil spill caused slippery walking surface","slip"),
("cables across a walkway created a trip hazard","slip"),
]
LABELS = {
"confined_space":"Confined Space","height":"Working at Height","electrical":"Electrical / LOTO",
"lifting":"Lifting / Suspended Load","vehicle":"Vehicle / Mobile Equipment","fire":"Fire / Explosion",
"chemical":"Hazardous Substance","pressure":"Pressure / Stored Energy","machinery":"Machinery / Moving Parts","slip":"Slip / Trip"
}
SIF = {
"confined_space":["confined space","without gas testing","no gas test","oxygen deficiency","toxic gas","no standby"],
"height":["working at height","without harness","no harness","unprotected edge","fall protection"],
"electrical":["energized","live electrical","without isolation","lockout tagout","loto"],
"lifting":["suspended load","over workers","no exclusion zone","load above personnel"],
"vehicle":["reversing","no spotter","near pedestrians","poor segregation"],
"fire":["flammable vapor","gas leak","hot work","ignition source"],
"chemical":["toxic chemical","chemical fumes","chemical leak"],
"pressure":["high pressure","stored energy","pressure line","compressed gas"],
"machinery":["machine guard removed","rotating machinery","moving machinery","reached into"],
}
RECS = {
"confined_space":["Stop entry until controls are verified.","Perform atmospheric testing before and during entry.","Verify ventilation, attendant and rescue arrangements."],
"height":["Stop exposed work.","Restore guardrails or approved fall protection.","Inspect harness and anchor points."],
"electrical":["Stop work and isolate the energy source.","Apply LOTO and verify zero energy.","Use qualified personnel and suitable PPE."],
"lifting":["Stop the lift if people are in the drop zone.","Barricade the exclusion zone.","Verify rigging, equipment and load path."],
"vehicle":["Stop movement if segregation is inadequate.","Separate pedestrians and vehicles.","Use a trained spotter where required."],
"fire":["Stop hot work and remove ignition sources.","Control/isolate the release.","Verify atmosphere and hot-work controls before restart."],
"chemical":["Stop exposure and isolate the source when safe.","Check SDS and exposure controls.","Use suitable engineering controls and PPE."],
"pressure":["Keep people away from stored-energy exposure.","Isolate/depressurize and verify zero energy.","Use competent personnel."],
"machinery":["Stop and prevent unexpected restart.","Restore guarding and isolate before intervention.","Verify interlocks and emergency stops."]
}
def model():
    x=[a for a,b in TRAIN]; y=[b for a,b in TRAIN]
    m=Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2))),("clf",LogisticRegression(max_iter=2000))])
    m.fit(x,y); return m
M=model()

def detect(text):
    t=text.lower(); out=[]
    for cat, phrases in SIF.items():
        hits=[p for p in phrases if p in t]
        if hits: out.append((cat,hits))
    return out

def route(lat,lon):
    return f"https://www.google.com/maps/dir/?api=1&destination={lat},{lon}&travelmode=driving"

def sms(body,to):
    if not TWILIO_OK: return False,"Install Twilio with: py -m pip install twilio"
    sid=os.getenv("TWILIO_ACCOUNT_SID"); token=os.getenv("TWILIO_AUTH_TOKEN"); sender=os.getenv("TWILIO_FROM_NUMBER")
    if not all([sid,token,sender]): return False,"Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN and TWILIO_FROM_NUMBER."
    try:
        msg=Client(sid,token).messages.create(body=body,from_=sender,to=to)
        return True,f"SMS sent: {msg.sid}"
    except Exception as e: return False,str(e)

st.title("🛡️ SIF Sentinel AI")
st.write("AI Safety Report → SIF Detection → Risk → Dangerous Location → Route → SMS")
st.caption("SIH26165 prototype: AI assists safety teams; site emergency procedures and competent-person verification remain authoritative.")

with st.sidebar:
    st.header("Alert Settings")
    phone=st.text_input("Responder mobile (+91...)", placeholder="+91XXXXXXXXXX")
    st.info("Real SMS needs Twilio credentials. The app still works without them.")

report=st.text_area("Safety Report",height=180,placeholder="Worker entered a confined space without gas testing. Ventilation was poor and no standby person was present.")
c1,c2,c3,c4=st.columns(4)
with c1: location=st.text_input("Dangerous location","Unit A - Tank Farm")
with c2: lat=st.number_input("Latitude",value=11.0168,format="%.6f")
with c3: lon=st.number_input("Longitude",value=76.9558,format="%.6f")
with c4: likelihood=st.slider("Likelihood",1,5,4)

if st.button("🚨 ANALYZE WITH AI",type="primary",use_container_width=True):
    if not report.strip(): st.warning("Enter a report.")
    else:
        pred=M.predict([report])[0]
        sif=detect(report)
        score=max(1,3*likelihood + (10 if sif else 0))
        risk="CRITICAL" if score>=20 else "HIGH" if score>=12 else "MEDIUM" if score>=6 else "LOW"
        result={"time":datetime.now().isoformat(timespec="seconds"),"report":report,"location":location,"lat":lat,"lon":lon,"pred":pred,"sif":sif,"score":score,"risk":risk}
        st.session_state.result=result

if "result" in st.session_state:
    r=st.session_state.result
    a,b,c,d=st.columns(4)
    a.metric("SIF Precursors",len(r["sif"]))
    b.metric("Risk",r["risk"])
    c.metric("Risk Score",r["score"])
    d.metric("AI Hazard",LABELS[r["pred"]])
    if r["sif"]:
        st.error("🚨 SIF PRECURSOR DETECTED — escalate and verify on site immediately.")
        for cat,hits in r["sif"]:
            st.markdown(f"**{LABELS[cat]}** — evidence: `{', '.join(hits)}`")
    else:
        st.warning("No SIF rule triggered by this prototype. This does not prove the area is safe.")
    st.subheader("📍 Dangerous Location")
    st.write(f"**{r['location']}** — {r['lat']:.6f}, {r['lon']:.6f}")
    st.link_button("🧭 OPEN ROUTE TO DANGEROUS LOCATION",route(r["lat"],r["lon"]))
    st.subheader("💡 Recommended Controls")
    cats=[x[0] for x in r["sif"]]
    controls=[]
    for cat in cats: controls += RECS.get(cat,[])
    for x in dict.fromkeys(controls or ["Verify the finding against the site's applicable permit, isolation and emergency controls."]): st.write("• "+x)
    body=f"SIF ALERT | {r['risk']} | {r['location']} | SIF={len(r['sif'])} | Route: {route(r['lat'],r['lon'])}"
    st.subheader("📱 SMS Alert")
    if st.button("SEND SMS TO RESPONDER",disabled=not bool(phone)):
        ok,msg=sms(body,phone); (st.success if ok else st.error)(msg)
    if st.button("💾 SAVE REPORT"):
        rows=json.loads(DB.read_text()) if DB.exists() else []
        rows.append(r); DB.write_text(json.dumps(rows,indent=2)); st.success("Saved.")

st.divider()
st.subheader("📊 Saved Safety Intelligence")
rows=json.loads(DB.read_text()) if DB.exists() else []
if rows:
    df=pd.DataFrame(rows)
    st.dataframe(df[["time","location","risk","score","pred"]],use_container_width=True,hide_index=True)
    fig=px.bar(df,x="risk",title="Risk Distribution")
    st.plotly_chart(fig,use_container_width=True)
else:
    st.info("Save an analysis to populate the dashboard.")
