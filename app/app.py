import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Q-SLEEP | Quantum AI",
    page_icon="⚛️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ============================================================
# LEFT NAVIGATION
# ============================================================

st.sidebar.markdown("""
<div style="
    padding: 10px 5px 20px 5px;
    text-align: center;
">
    <div style="font-size: 30px;">⚛️</div>
    <div style="
        font-size: 20px;
        font-weight: 800;
        letter-spacing: 1px;
    ">
        Q-SLEEP
    </div>
    <div style="
        font-size: 11px;
        color: #94a3b8;
        margin-top: 3px;
    ">
        QUANTUM AI
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "<div style='font-size:11px; color:#94a3b8; "
    "font-weight:700; letter-spacing:1px;'>NAVIGATION</div>",
    unsafe_allow_html=True
)

nav = st.sidebar.radio(
    "Go to",
    [
        "🏠 Assessment",
        "🤖 AI + Quantum",
        "📊 Explainability",
        "🩺 Health Context",
        "💬 Copilot",
        "🔮 What-If",
        "ℹ️ About"
    ],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
    font-size: 11px;
    color: #64748b;
    text-align: center;
    line-height: 1.5;
">
    <b>Q-SLEEP v1.0</b><br>
    Hybrid AI + Quantum<br>
    Sleep Intelligence
</div>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

CLASSICAL_MODEL_PATH = os.path.join(MODELS_DIR, "best_classical_model.pkl")
CLASSICAL_SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
QUANTUM_CLASSIFIER_PATH = os.path.join(MODELS_DIR, "quantum_classifier.pkl")
QUANTUM_ENCODER_PATH = os.path.join(MODELS_DIR, "quantum_label_encoder.pkl")
QUANTUM_SCALER_PATH = os.path.join(MODELS_DIR, "quantum_scaler.pkl")
VQC_WEIGHTS_PATH = os.path.join(MODELS_DIR, "vqc_weights.npy")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from quantum.qc_model import predict_sleep_risk
    quantum_function_available = True
    quantum_import_error = ""
except Exception as e:
    quantum_function_available = False
    quantum_import_error = str(e)

st.markdown("""
<style>
.block-container{max-width:980px;padding-top:1.4rem;padding-bottom:3rem}
[data-testid="stAppViewContainer"]{background:radial-gradient(circle at 15% 5%,rgba(99,102,241,.14),transparent 30%),radial-gradient(circle at 90% 15%,rgba(6,182,212,.10),transparent 25%)}
.hero{padding:1.5rem 1.35rem;border-radius:26px;border:1px solid rgba(139,92,246,.28);background:linear-gradient(135deg,rgba(76,29,149,.28),rgba(30,41,59,.45),rgba(8,145,178,.12));margin-bottom:1.2rem}
.hero-title{font-size:clamp(2.2rem,8vw,4rem);font-weight:900;letter-spacing:-2px;line-height:1}
.gradient{background:linear-gradient(90deg,#a78bfa,#818cf8,#22d3ee);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero-sub{color:#aab1c0;font-size:1rem;line-height:1.5;margin-top:.55rem}
.badges{display:flex;flex-wrap:wrap;gap:7px;margin-top:1rem}
.badge{border:1px solid rgba(139,92,246,.35);background:rgba(139,92,246,.10);border-radius:999px;padding:5px 10px;font-size:.76rem}
.section{margin-top:1.5rem;margin-bottom:.55rem;font-size:1.35rem;font-weight:800}
.muted{color:#9ca3af;font-size:.9rem}
.result{text-align:center;padding:2rem 1rem;border-radius:26px;border:1px solid rgba(139,92,246,.4);background:linear-gradient(145deg,rgba(124,58,237,.22),rgba(37,99,235,.12));margin:1rem 0}
.result-label{color:#a5b4fc;letter-spacing:1.5px;font-size:.75rem;font-weight:800}
.result-value{font-size:clamp(2.2rem,10vw,3.8rem);font-weight:900;margin:.5rem 0}
.engine{min-height:155px;padding:1.2rem;border-radius:20px;border:1px solid rgba(128,128,128,.20);background:rgba(128,128,128,.055)}
.engine-title{font-size:1.05rem;font-weight:800;margin-bottom:.45rem}
.engine-text{color:#a5adbb;font-size:.86rem;line-height:1.55}
.tip{padding:.9rem 1rem;border-left:3px solid #8b5cf6;border-radius:12px;background:rgba(139,92,246,.07);margin:.45rem 0}
.footer{text-align:center;color:#7c8494;font-size:.78rem;padding-top:.8rem}
@media(max-width:640px){.block-container{padding-left:.75rem;padding-right:.75rem;padding-top:.8rem}.hero{padding:1.2rem 1rem;border-radius:20px}.engine{min-height:auto;margin-bottom:.7rem}.stButton>button{min-height:48px;border-radius:14px;font-weight:800}}
</style>
""", unsafe_allow_html=True)

if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "classical_prediction" not in st.session_state:
    st.session_state.classical_prediction = None
if "quantum_prediction" not in st.session_state:
    st.session_state.quantum_prediction = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "scenario_result" not in st.session_state:
    st.session_state.scenario_result = None

st.markdown("""
<div class="hero">
<div class="hero-title">⚛️ <span class="gradient">Q-SLEEP</span></div>
<div class="hero-sub">Hybrid Quantum–AI Lifestyle Intelligence<br>Predict • Explain • Simulate • Understand</div>
<div class="badges">
<span class="badge">🤖 Classical AI</span>
<span class="badge">⚛️ 4-Qubit VQC</span>
<span class="badge">🧠 Explainable</span>
<span class="badge">🔄 What-If</span>
</div>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    result = {"classical_model":None,"classical_scaler":None,
              "quantum_classifier":None,"quantum_encoder":None,
              "quantum_scaler":None,"vqc_weights":None,"errors":[]}
    for name,path in [
        ("classical_model",CLASSICAL_MODEL_PATH),
        ("classical_scaler",CLASSICAL_SCALER_PATH),
        ("quantum_classifier",QUANTUM_CLASSIFIER_PATH),
        ("quantum_encoder",QUANTUM_ENCODER_PATH),
        ("quantum_scaler",QUANTUM_SCALER_PATH)]:
        try:
            result[name] = joblib.load(path)
        except Exception as e:
            result["errors"].append(f"{name}: {e}")
    try:
        result["vqc_weights"] = np.load(VQC_WEIGHTS_PATH)
    except Exception as e:
        result["errors"].append(f"vqc_weights: {e}")
    return result

models = load_models()
classical_model = models["classical_model"]
classical_scaler = models["classical_scaler"]

st.markdown('<div class="section">🧑‍💻 Today\'s Lifestyle Profile</div>', unsafe_allow_html=True)
st.markdown('<div class="muted">Enter a typical day. Q-SLEEP combines your profile with its trained classical and quantum pipeline.</div>', unsafe_allow_html=True)

c1,c2 = st.columns(2)
with c1:
    age = st.number_input("Age",18,100,22,1)
    sleep_duration = st.number_input("Sleep Duration (hours)",1.0,15.0,7.0,0.5)
    stress_level = st.slider("Stress Level",1,10,5)
    daily_steps = st.number_input("Daily Steps",0,50000,7000,500)
with c2:
    heart_rate = st.number_input("Heart Rate (BPM)",40,180,72,1)
    physical_activity = st.number_input("Physical Activity Level",0,100,60,1)
    bmi_category = st.selectbox("BMI Category",["Normal","Normal Weight","Overweight","Obese"])
    gender = st.selectbox("Gender",["Female","Male"])

FEATURE_IMPORTANCE = {
    "Stress Level":0.280481,"Sleep Duration":0.240308,"Heart Rate":0.141072,
    "Age":0.131647,"Daily Steps":0.068217,"Physical Activity Level":0.067993,
    "BMI Category_Normal":0.030828,"BMI Category_Overweight":0.027928,
    "BMI Category_Obese":0.006597,"BMI Category_Normal Weight":0.004929,
}

def classical_prediction():
    if classical_model is None:
        return None
    try:
        bmi = {
            "BMI Category_Normal":int(bmi_category=="Normal"),
            "BMI Category_Overweight":int(bmi_category=="Overweight"),
            "BMI Category_Obese":int(bmi_category=="Obese"),
            "BMI Category_Normal Weight":int(bmi_category=="Normal Weight")
        }
        features=np.array([[stress_level,sleep_duration,heart_rate,age,daily_steps,
                            physical_activity,bmi["BMI Category_Normal"],
                            bmi["BMI Category_Overweight"],bmi["BMI Category_Obese"],
                            bmi["BMI Category_Normal Weight"]]],dtype=float)
        if classical_scaler is not None:
            features=classical_scaler.transform(features)
        pred=classical_model.predict(features)[0]
        if isinstance(pred,(int,np.integer,float,np.floating)):
            return {0:"Poor",1:"Moderate",2:"Good"}.get(int(pred),str(pred))
        return str(pred)
    except Exception as e:
        return f"Error: {e}"

st.write("")
analyze=st.button("⚡ ANALYZE MY SLEEP PROFILE",type="primary",use_container_width=True)

if analyze:
    st.session_state.scenario_result=None
    payload={"Stress Level":stress_level,"Sleep Duration":sleep_duration,"Heart Rate":heart_rate,"Age":age}

    with st.status("🤖 Q-SLEEP analysis in progress...",expanded=True):
        st.write("👁️ Reading lifestyle profile")
        st.write("📊 Evaluating high-impact features")
        st.write("⚛️ Preparing 4-qubit quantum representation")
        st.write("🔮 Running hybrid prediction")
        st.write("💡 Building personalized interpretation")

    classical_result=classical_prediction()
    quantum_result=None
    quantum_error=None

    if quantum_function_available:
        try:
            quantum_result=predict_sleep_risk(payload)
        except Exception as e:
            quantum_error=str(e)
    else:
        quantum_error=quantum_import_error

    if quantum_result is not None:
        final_prediction=str(quantum_result).strip().title()
    elif classical_result and not str(classical_result).startswith("Error"):
        final_prediction=str(classical_result).strip().title()
    else:
        final_prediction="Unavailable"

    st.session_state.classical_prediction=classical_result
    st.session_state.quantum_prediction=quantum_result
    st.session_state.prediction=final_prediction

    st.markdown(f"""
<div class="result">
<div class="result-label">Q-SLEEP HYBRID SLEEP ASSESSMENT</div>
<div class="result-value">{final_prediction}</div>
<div>⚛️ Powered by Classical AI + 4-Qubit VQC</div>
</div>
""",unsafe_allow_html=True)

    if quantum_error:
        st.warning("Quantum execution was unavailable for this run, so Q-SLEEP used the available classical result.")

    st.markdown('<div class="section">🔬 Hybrid Intelligence Engine</div>',unsafe_allow_html=True)
    e1,e2=st.columns(2)
    with e1:
        st.markdown(f"""
<div class="engine"><div class="engine-title">🤖 Classical AI Engine</div>
<div class="engine-text">Full lifestyle feature space<br>Feature scaling + trained classifier<br><br>
<b>Assessment:</b> {classical_result or "Unavailable"}</div></div>
""",unsafe_allow_html=True)
    with e2:
        st.markdown(f"""
<div class="engine"><div class="engine-title">⚛️ Quantum VQC Engine</div>
<div class="engine-text">4 high-impact features → 4 qubits<br>Angle encoding + RY/RZ + CNOT<br><br>
<b>Assessment:</b> {str(quantum_result).title() if quantum_result is not None else "Unavailable"}</div></div>
""",unsafe_allow_html=True)

    st.markdown('<div class="section">📌 Profile Snapshot</div>',unsafe_allow_html=True)
    m1,m2,m3,m4=st.columns(4)
    m1.metric("Sleep",f"{sleep_duration:.1f} h")
    m2.metric("Stress",f"{stress_level}/10")
    m3.metric("Heart Rate",f"{heart_rate} BPM")
    m4.metric("Steps",f"{daily_steps:,}")

    st.markdown('<div class="section">🧠 Why did the model reach this result?</div>',unsafe_allow_html=True)
    st.caption("Current trained-model feature importance.")
    df=pd.DataFrame({"Feature":list(FEATURE_IMPORTANCE),"Importance":list(FEATURE_IMPORTANCE.values())}).sort_values("Importance",ascending=False).head(6)
    for _,row in df.iterrows():
        st.write(f"**{row['Feature']}** • {row['Importance']:.1%}")
        st.progress(min(float(row["Importance"])/0.30,1.0))
    st.info("Stress Level and Sleep Duration are the strongest contributors in the current trained feature analysis.")

    st.markdown('<div class="section">🩺 Lifestyle Health Context</div>',unsafe_allow_html=True)
    st.caption("Educational interpretation of values used by Q-SLEEP — not a diagnosis.")
    tips=[]
    if sleep_duration<7:
        tips.append("😴 Sleep duration is on the lower side. A consistent sleep schedule and adequate rest may support recovery.")
    elif sleep_duration<=9:
        tips.append("😴 Your reported sleep duration is within a commonly recommended range for many adults.")
    else:
        tips.append("😴 Your reported sleep duration is relatively high; consistency and how rested you feel are also important.")
    if stress_level>=8:
        tips.append("🧠 Stress is relatively high on the Q-SLEEP scale and is also the model's highest-importance feature.")
    elif stress_level>=5:
        tips.append("🧠 Stress is in the moderate range on the Q-SLEEP scale. Consider a regular wind-down routine.")
    else:
        tips.append("🧠 Your reported stress is relatively low on the Q-SLEEP scale.")
    if daily_steps<5000:
        tips.append("🚶 Daily movement is relatively low. Gradually adding regular walking can support an active routine.")
    else:
        tips.append("🚶 Your profile includes regular daily movement; consistency matters more than sudden increases.")
    if physical_activity<40:
        tips.append("🏃 Physical activity is relatively low in the entered profile. Build activity gradually and sustainably.")
    for tip in tips:
        st.markdown(f'<div class="tip">{tip}</div>',unsafe_allow_html=True)
    st.caption("Heart rate and BMI are contextual variables here and should not be interpreted in isolation.")

    st.markdown('<div class="section">⚛️ How the Quantum Layer Works</div>',unsafe_allow_html=True)
    with st.expander("Show Q-SLEEP quantum pipeline"):
        st.markdown("""**Stress Level • Sleep Duration • Heart Rate • Age**  
↓  
**Feature scaling**  
↓  
**Angle encoding**  
↓  
**4-qubit Variational Quantum Circuit**  
↓  
**RY + RZ rotations**  
↓  
**CNOT entanglement**  
↓  
**Pauli-Z measurements**  
↓  
**Quantum features → Quantum classifier → Sleep-risk assessment**""")
        q1,q2,q3,q4=st.columns(4)
        q1.metric("Qubits","4"); q2.metric("VQC Layers","2")
        q3.metric("Encoding","Angle"); q4.metric("Entanglement","CNOT")

# ---------------------------------------------------------
# SINGLE COPILOT
# ---------------------------------------------------------
st.markdown('<div class="section">💬 Q-SLEEP Copilot</div>',unsafe_allow_html=True)
st.markdown('<div class="muted">Ask about your result, sleep, stress, activity, feature importance, What-If or the quantum model.</div>',unsafe_allow_html=True)

for role,message in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(message)

def copilot_response(query):
    q=query.lower().strip()
    prediction=st.session_state.get("prediction")

    if prediction is None:
        return "### 👋 Welcome to Q-SLEEP Copilot\n\nRun **⚡ Analyze My Sleep Profile** first. Then I can explain your result, sleep, stress, activity, feature importance, What-If scenarios and the quantum component."

    if any(x in q for x in ["quantum","vqc","qubit","circuit"]):
        return "### ⚛️ Quantum component\n\nQ-SLEEP uses a **4-qubit Variational Quantum Circuit**. The selected high-impact inputs are **Stress Level, Sleep Duration, Heart Rate and Age**. They are angle-encoded, processed with variational RY/RZ rotations and CNOT entanglement, then measured to create quantum features for the trained classifier."

    if any(x in q for x in ["feature","important","influence","contributor"]):
        return "### 📊 Main contributors\n\n**Stress Level — 28.0%**  \n**Sleep Duration — 24.0%**  \n**Heart Rate — 14.1%**  \n**Age — 13.2%**  \n\nDaily Steps and Physical Activity Level also contribute."

    if "stress" in q:
        level="high" if stress_level>=8 else "moderate" if stress_level>=5 else "relatively low"
        return f"### 🧠 Stress & sleep\n\nYour entered stress level is **{stress_level}/10**, which is **{level}** on the Q-SLEEP scale.\n\nStress Level is the highest-importance feature in the current trained feature analysis. A consistent wind-down routine, regular movement and relaxation breaks may support a healthier routine."

    if "sleep" in q or "tired" in q or "rest" in q:
        return f"### 😴 Sleep context\n\nYou entered **{sleep_duration:.1f} hours** of sleep and your Q-SLEEP assessment is **{prediction}**.\n\nFocus on consistent sleep/wake timing, adequate sleep duration, regular activity and a relaxing pre-sleep routine."

    if "heart" in q or "bpm" in q:
        return f"### ❤️ Heart-rate context\n\nYou entered **{heart_rate} BPM**. Heart rate is one of the physiological features used by Q-SLEEP, but it should not be interpreted in isolation. Activity, stress, sleep and individual context can affect it."

    if "step" in q or "activity" in q or "exercise" in q:
        return f"### 🚶 Activity & recovery\n\nYour profile has **{daily_steps:,} daily steps** and a physical activity level of **{physical_activity}/100**.\n\nRegular movement can support a healthy lifestyle and recovery. Use What-If below to experiment with different scenarios."

    if "bmi" in q or "weight" in q:
        return f"### ⚖️ BMI context\n\nYou selected **{bmi_category}**. BMI is used as one contextual lifestyle variable in this prototype; it is not a diagnosis and does not describe complete individual health on its own."

    if any(x in q for x in ["improve","recommend","suggest","better","what should"]):
        return f"### 💡 Improvement priorities\n\n1. **Sleep:** work toward a consistent sleep schedule.  \n2. **Stress:** your current level is {stress_level}/10. Build a wind-down routine.  \n3. **Activity:** your current steps are {daily_steps:,}. Keep movement regular.  \n4. **Experiment:** use the What-If Simulator to compare alternative profiles."

    if "what if" in q or "scenario" in q or "simulate" in q:
        return "### 🔄 What-If Simulator\n\nUse the simulator below to test an alternative sleep, stress, heart-rate and activity profile. The result is a **model-based scenario**, not a guaranteed real-world outcome."

    if any(x in q for x in ["diabetes","cancer","hypertension","diagnose","disease","medical"]):
        return "### 🩺 Health context\n\nQ-SLEEP is a **sleep and lifestyle assessment prototype**. It does not contain dedicated models for diagnosing diabetes, cancer, hypertension or cardiovascular disease. For medical symptoms or concerns, consult a qualified healthcare professional."

    if any(x in q for x in ["hello","hi","hey","help"]):
        return f"### 👋 Hello!\n\nYour current Q-SLEEP assessment is **{prediction}**.\n\nTry asking: Why did I get this result? How does stress affect my result? What are the most important features? Explain the quantum model. How can I improve my sleep?"

    if "why" in q or "result" in q or "risk" in q:
        return f"### 🔎 Understanding your result\n\nYour current assessment is **{prediction}**.\n\nThe strongest contributors in the trained feature analysis are **Stress Level, Sleep Duration, Heart Rate and Age**. The result comes from the model's combined feature pattern rather than a single measurement."

    return f"### 🤖 Q-SLEEP Copilot\n\nYour current assessment is **{prediction}**.\n\nI can explain **sleep, stress, heart rate, activity, BMI, feature importance, classical AI, quantum/VQC, recommendations and What-If scenarios**."

user_query=st.chat_input("Ask Q-SLEEP anything about your sleep or lifestyle...")
if user_query:
    st.session_state.chat_history.append(("user",user_query))
    with st.chat_message("user"):
        st.markdown(user_query)
    answer=copilot_response(user_query)
    st.session_state.chat_history.append(("assistant",answer))
    with st.chat_message("assistant"):
        st.markdown(answer)

# ---------------------------------------------------------
# WHAT-IF
# ---------------------------------------------------------
st.markdown('<div class="section">🔄 What-If Lifestyle Simulator</div>',unsafe_allow_html=True)
st.markdown('<div class="muted">Explore how a different lifestyle profile is classified by the same quantum model.</div>',unsafe_allow_html=True)

with st.expander("Open What-If Simulator"):
    w1,w2=st.columns(2)
    with w1:
        scenario_sleep=st.number_input("Scenario Sleep (hours)",1.0,15.0,8.0,0.5,key="whatif_sleep")
        scenario_stress=st.slider("Scenario Stress",1,10,4,key="whatif_stress")
    with w2:
        scenario_steps=st.number_input("Scenario Daily Steps",0,50000,9000,500,key="whatif_steps")
        scenario_heart=st.number_input("Scenario Heart Rate",40,180,70,1,key="whatif_heart")

    simulate=st.button("🔄 RUN WHAT-IF SIMULATION",type="primary",use_container_width=True)
    if simulate:
        if not quantum_function_available:
            st.error("Quantum prediction function is unavailable.")
        else:
            try:
                p={"Stress Level":scenario_stress,"Sleep Duration":scenario_sleep,"Heart Rate":scenario_heart,"Age":age}
                st.session_state.scenario_result=predict_sleep_risk(p)
            except Exception as e:
                st.error(f"Simulation error: {e}")

    if st.session_state.scenario_result is not None:
        st.success(f"🔮 **Scenario prediction: {str(st.session_state.scenario_result).title()}**")
        if st.session_state.prediction:
            st.caption(f"Current assessment: {st.session_state.prediction} • Scenario: {str(st.session_state.scenario_result).title()}")
        st.info("This is a model-based What-If simulation. It does not guarantee a real-world health outcome.")

# ---------------------------------------------------------
# ABOUT + TECH STATUS
# ---------------------------------------------------------
st.markdown('<div class="section">ℹ️ About Q-SLEEP</div>',unsafe_allow_html=True)
with st.expander("About the project"):
    st.markdown("""### Q-SLEEP
Q-SLEEP is a **hybrid Quantum–AI lifestyle intelligence prototype** for sleep-quality risk assessment.

**Core components**
- Classical machine-learning prediction
- 4-qubit Variational Quantum Circuit
- High-impact feature analysis
- Personalized lifestyle interpretation
- Natural-language Q-SLEEP Copilot
- What-If lifestyle simulation

**Hybrid pipeline**

**Lifestyle Profile → Classical Feature Processing → High-Impact Features → Quantum VQC → Quantum Features → Classifier → Assessment**

The system is intended for academic/research demonstration and decision-support exploration. **It is not a medical diagnostic system.**""")

with st.expander("Technical status"):
    if models["errors"]:
        for error in models["errors"]:
            st.warning(error)
    else:
        st.success("Model files loaded successfully.")
    st.write("Quantum module:", "Available" if quantum_function_available else "Unavailable")
    st.write("Models directory:", MODELS_DIR)

st.divider()
st.markdown('<div class="footer">⚛️ Q-SLEEP • Hybrid Quantum–AI Lifestyle Intelligence<br>Academic / research prototype • Predictions are not medical diagnoses</div>',unsafe_allow_html=True)
