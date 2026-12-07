import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))

from recommendations import generate_recommendations
from what_if import generate_scenarios
from health_insights import analyze_health

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Q-SLEEP | Quantum AI Copilot",
    page_icon="⚛️",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")
QUANTUM_DIR = os.path.join(BASE_DIR, "quantum")

CLASSICAL_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "best_classical_model.pkl"
)

CLASSICAL_SCALER_PATH = os.path.join(
    MODELS_DIR,
    "scaler.pkl"
)

QUANTUM_CLASSIFIER_PATH = os.path.join(
    MODELS_DIR,
    "quantum_classifier.pkl"
)

QUANTUM_ENCODER_PATH = os.path.join(
    MODELS_DIR,
    "quantum_label_encoder.pkl"
)

QUANTUM_SCALER_PATH = os.path.join(
    MODELS_DIR,
    "quantum_scaler.pkl"
)

VQC_WEIGHTS_PATH = os.path.join(
    MODELS_DIR,
    "vqc_weights.npy"
)


# =========================================================
# QUANTUM MODULE IMPORT
# =========================================================

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from quantum.qc_model import predict_sleep_risk
    quantum_function_available = True
except Exception as e:
    quantum_function_available = False
    quantum_import_error = str(e)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
<style>

.block-container {
    max-width: 900px;
    padding-top: 1.5rem;
    padding-left: 1rem;
    padding-right: 1rem;
    padding-bottom: 3rem;
}

/* Main title */

/* Main title - responsive */

.q-header {
    display: flex;
    align-items: center;
    gap: 14px;
    width: 100%;
    overflow: visible;
}

.q-logo {
    flex-shrink: 0;
}

.q-title {
    min-width: 0;
    font-size: clamp(2rem, 7vw, 3rem);
}

.q-gradient {
    background: linear-gradient(
        90deg,
        #8b5cf6,
        #6366f1,
        #06b6d4
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.q-subtitle {
    margin-top: 8px;
    color: #9ca3af;
    font-size: clamp(0.85rem, 2.5vw, 1rem);
    line-height: 1.4;
}

/* Small badge */

.badge {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(139,92,246,0.12);
    border: 1px solid rgba(139,92,246,0.30);
    color: #c4b5fd;
    font-size: 0.78rem;
    margin-top: 15px;
}

/* Cards */

.q-card {
    padding: 1.3rem;
    border-radius: 20px;
    border: 1px solid rgba(128,128,128,0.20);
    background: rgba(128,128,128,0.06);
    margin-top: 1rem;
    margin-bottom: 1rem;
}

/* Prediction */

.prediction-card {
    padding: 2rem 1rem;
    text-align: center;
    border-radius: 24px;
    border: 1px solid rgba(139,92,246,0.35);
    background: linear-gradient(
        145deg,
        rgba(124,58,237,0.20),
        rgba(37,99,235,0.10)
    );
    margin-top: 1.2rem;
    margin-bottom: 1.2rem;
}

.prediction-label {
    font-size: 0.8rem;
    letter-spacing: 1px;
    color: #9ca3af;
}

.prediction-value {
    font-size: 3rem;
    font-weight: 850;
    margin: 10px 0;
}

/* Section headings */

.section-title {
    font-size: 1.35rem;
    font-weight: 750;
    margin-top: 1.5rem;
    margin-bottom: 0.6rem;
}

/* Metrics */

.metric-card {
    padding: 1rem;
    border-radius: 16px;
    border: 1px solid rgba(128,128,128,0.18);
    background: rgba(128,128,128,0.05);
    text-align: center;
}

/* Copilot */

.copilot {
    padding: 1.2rem;
    border-left: 4px solid #8b5cf6;
    border-radius: 12px;
    background: rgba(139,92,246,0.08);
    margin: 10px 0;
}

/* Buttons */

.stButton > button {
    width: 100%;
    min-height: 48px;
    border-radius: 14px;
    font-weight: 750;
}

/* Mobile */

@media (max-width: 640px) {

    .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
        padding-top: 1rem;
    }

    .q-title {
        font-size: 2.25rem;
    }

    .q-subtitle {
        font-size: 0.9rem;
    }

    .q-card {
        padding: 1rem;
        border-radius: 17px;
    }

    .prediction-card {
        padding: 1.5rem 0.8rem;
    }

    .prediction-value {
        font-size: 2.4rem;
    }

    .stNumberInput input,
    .stSelectbox input {
        font-size: 16px;
    }
}

.assistant-heading {
    font-size: 1.35rem;
    font-weight: 750;
    color: #172554;
    margin-top: 10px;
}

.assistant-subtitle {
    color: #8b92a1;
    font-size: 0.95rem;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    border-radius: 18px;
}

[data-testid="stChatMessage"] {
    border-radius: 16px;
}

</style>
""",
    unsafe_allow_html=True
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
<div class="q-title">
    ⚛️ <span class="q-gradient">Q-SLEEP</span>
</div>

<div class="q-subtitle">
    Hybrid Quantum–AI Lifestyle Intelligence Copilot
</div>

<div class="badge">
    AI + 4-Qubit VQC • Personalized • What-If Simulation
</div>
""",
    unsafe_allow_html=True
)


st.write("")


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    classical_model = None
    classical_scaler = None
    quantum_classifier = None
    quantum_encoder = None
    quantum_scaler = None
    vqc_weights = None

    errors = []

    try:
        classical_model = joblib.load(CLASSICAL_MODEL_PATH)
    except Exception as e:
        errors.append(f"Classical model: {e}")

    try:
        classical_scaler = joblib.load(CLASSICAL_SCALER_PATH)
    except Exception as e:
        errors.append(f"Classical scaler: {e}")

    try:
        quantum_classifier = joblib.load(
            QUANTUM_CLASSIFIER_PATH
        )
    except Exception as e:
        errors.append(f"Quantum classifier: {e}")

    try:
        quantum_encoder = joblib.load(
            QUANTUM_ENCODER_PATH
        )
    except Exception as e:
        errors.append(f"Quantum encoder: {e}")

    try:
        quantum_scaler = joblib.load(
            QUANTUM_SCALER_PATH
        )
    except Exception as e:
        errors.append(f"Quantum scaler: {e}")

    try:
        vqc_weights = np.load(
            VQC_WEIGHTS_PATH
        )
    except Exception as e:
        errors.append(f"VQC weights: {e}")

    return (
        classical_model,
        classical_scaler,
        quantum_classifier,
        quantum_encoder,
        quantum_scaler,
        vqc_weights,
        errors
    )


(
    classical_model,
    classical_scaler,
    quantum_classifier,
    quantum_encoder,
    quantum_scaler,
    vqc_weights,
    model_errors
) = load_models()


# =========================================================
# INPUT SECTION
# =========================================================

st.markdown(
    '<div class="section-title">🧑‍💻 Today\'s Lifestyle Profile</div>',
    unsafe_allow_html=True
)

st.caption(
    "Enter a typical day's lifestyle information. "
    "Q-SLEEP will analyze the profile using the AI + quantum pipeline."
)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=10,
        max_value=100,
        value=23,
        step=1
    )

    stress_level = st.slider(
        "Stress Level (1–10)",
        min_value=1,
        max_value=10,
        value=5
    )

    sleep_duration = st.number_input(
        "Sleep Duration (hours)",
        min_value=1.0,
        max_value=16.0,
        value=7.0,
        step=0.5
    )

with col2:
    heart_rate = st.number_input(
        "Heart Rate (BPM)",
        min_value=30,
        max_value=200,
        value=75,
        step=1
    )

    daily_steps = st.number_input(
        "Daily Steps",
        min_value=0,
        max_value=50000,
        value=7000,
        step=500
    )

    physical_activity = st.slider(
        "Physical Activity Level (0–100)",
        min_value=0,
        max_value=100,
        value=50
    )

bmi_category = st.selectbox(
    "BMI Category",
    [
        "Normal",
        "Normal Weight",
        "Overweight",
        "Obese"
    ]
)


# =========================================================
# Q-SLEEP COPILOT
# =========================================================

st.markdown(
    '<div class="section-title">💬 Q-SLEEP Copilot</div>',
    unsafe_allow_html=True
)

st.caption(
    "Ask Q-SLEEP anything about your sleep assessment, lifestyle, "
    "stress, activity, health context or quantum analysis."
)


# =========================================================
# STORE LATEST PREDICTION
# =========================================================

if "prediction" not in st.session_state:
    st.session_state.prediction = None


# =========================================================
# CHAT HISTORY
# =========================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Display previous messages
for role, message in st.session_state.chat_history:

    with st.chat_message(role):
        st.markdown(message)


# =========================================================
# CHAT INPUT
# =========================================================

user_query = st.chat_input(
    "Ask Q-SLEEP anything about your sleep or lifestyle..."
)


# =========================================================
# PROCESS USER QUESTION
# =========================================================

if user_query:

    # -----------------------------------------------------
    # Save user message
    # -----------------------------------------------------

    st.session_state.chat_history.append(
        ("user", user_query)
    )

    with st.chat_message("user"):
        st.markdown(user_query)


    # -----------------------------------------------------
    # Normalize question
    # -----------------------------------------------------

    query = user_query.lower().strip()


    # -----------------------------------------------------
    # Get latest prediction safely
    # -----------------------------------------------------

    current_prediction = st.session_state.get(
        "prediction",
        None
    )


    # =====================================================
    # NO ASSESSMENT YET
    # =====================================================

    if current_prediction is None:

        response = """
### 👋 Welcome to Q-SLEEP Copilot

I can help you understand your Q-SLEEP assessment, but I need
your assessment first.

Please enter your lifestyle information above and click:

**⚡ Analyze My Sleep Profile**

Once the analysis is complete, you can ask me questions such as:

- Why is my sleep risk moderate?
- How does my stress affect my sleep?
- Is my sleep duration enough?
- What factors influenced my result?
- How does the quantum model work?
- What can I do to improve my sleep?
- What happens if I change my lifestyle?
"""

    # =====================================================
    # WHY IS MY RISK / SLEEP RESULT?
    # =====================================================

    elif (
        ("why" in query and ("risk" in query or "sleep" in query))
        or "why did i get" in query
        or "why this result" in query
    ):

        response = f"""
### 🔎 Understanding your Q-SLEEP result

Your current assessment is:

## **{current_prediction}**

The Q-SLEEP model evaluates multiple lifestyle and
physiological factors.

### Your current profile

- **Stress Level:** {stress_level}/10
- **Sleep Duration:** {sleep_duration:.1f} hours
- **Heart Rate:** {heart_rate} BPM
- **Age:** {age}
- **Daily Steps:** {daily_steps:,}
- **Physical Activity:** {physical_activity}/100
- **BMI Category:** {bmi_category}

In the current feature analysis, **Stress Level** and
**Sleep Duration** are among the strongest contributors.

You can use **What-If Simulation** to explore how changing
your lifestyle values affects the model's assessment.

> Q-SLEEP provides a model-based sleep and lifestyle assessment.
> It is not a medical diagnosis.
"""


    # =====================================================
    # STRESS
    # =====================================================

    elif "stress" in query:

        if stress_level >= 8:

            stress_comment = (
                "Your reported stress level is relatively high "
                "within the 1–10 scale used by Q-SLEEP."
            )

        elif stress_level >= 5:

            stress_comment = (
                "Your reported stress level is in the moderate "
                "range of the Q-SLEEP lifestyle scale."
            )

        else:

            stress_comment = (
                "Your reported stress level is relatively low "
                "within the Q-SLEEP lifestyle scale."
            )


        response = f"""
### 🧠 Stress & Sleep

Your reported stress level is **{stress_level}/10**.

{stress_comment}

Stress Level is one of the highest-impact features in the
current Q-SLEEP feature analysis.

Higher perceived stress can make relaxation and healthy
sleep routines more difficult.

### What you can try

- Maintain a consistent sleep and wake schedule.
- Take short movement or breathing breaks during the day.
- Create a wind-down routine before bedtime.
- Use **What-If Simulation** to explore a lower stress scenario.

Your current Q-SLEEP assessment is **{current_prediction}**.
"""


    # =====================================================
    # SLEEP DURATION
    # =====================================================

    elif (
        "sleep duration" in query
        or "hours of sleep" in query
        or "enough sleep" in query
        or "sleep enough" in query
    ):

        if sleep_duration < 7:

            sleep_comment = (
                f"You reported {sleep_duration:.1f} hours of sleep. "
                "This is below the amount generally recommended for "
                "most adults."
            )

        elif sleep_duration <= 9:

            sleep_comment = (
                f"You reported {sleep_duration:.1f} hours of sleep. "
                "This falls within a commonly recommended adult sleep range."
            )

        else:

            sleep_comment = (
                f"You reported {sleep_duration:.1f} hours of sleep. "
                "Your reported duration is relatively high, so consistency "
                "and sleep quality are also worth considering."
            )


        response = f"""
### 😴 Sleep Duration

{sleep_comment}

Your current Q-SLEEP assessment is **{current_prediction}**.

### Practical steps

- Keep a consistent sleep and wake time.
- Create a relaxing pre-sleep routine.
- Reduce stimulating activities close to bedtime.
- Track how your sleep duration relates to your daytime energy.

You can also test another sleep duration using
**What-If Simulation**.
"""


    # =====================================================
    # HEART RATE
    # =====================================================

    elif (
        "heart rate" in query
        or "heart" in query
        or "bpm" in query
    ):

        response = f"""
### ❤️ Heart Rate Context

Your reported heart rate is **{heart_rate} BPM**.

Heart rate is one of the physiological features considered
by the Q-SLEEP model.

However, heart rate should not be interpreted in isolation.
Factors such as activity, stress, sleep, fitness and individual
context can affect it.

### In Q-SLEEP

Heart Rate contributes to the model's assessment together with
other lifestyle features.

Your current Q-SLEEP assessment is **{current_prediction}**.

If you have persistent concerns about your heart rate, discuss
them with a qualified healthcare professional.
"""


    # =====================================================
    # ACTIVITY / STEPS
    # =====================================================

    elif (
        "steps" in query
        or "activity" in query
        or "exercise" in query
        or "physical" in query
    ):

        response = f"""
### 🚶 Activity & Recovery

Your current profile contains:

**Daily Steps:** {daily_steps:,}  
**Physical Activity Level:** {physical_activity}/100

Regular physical activity is an important part of a healthy
lifestyle and can support sleep and recovery.

### Practical approach

- Build activity gradually rather than making sudden changes.
- Break up long periods of sitting.
- Maintain regular movement throughout the week.
- Use What-If Simulation to explore different activity levels.

Your current Q-SLEEP assessment is **{current_prediction}**.
"""


    # =====================================================
    # BMI
    # =====================================================

    elif "bmi" in query or "weight" in query:

        response = f"""
### ⚖️ BMI Context

Your selected BMI category is **{bmi_category}**.

BMI is one contextual lifestyle variable in the Q-SLEEP
profile. It should not be interpreted as a diagnosis or as
a complete measure of individual health.

Q-SLEEP combines this information with sleep, stress,
activity and physiological features.

Your current assessment is **{current_prediction}**.
"""


    # =====================================================
    # IMPROVEMENT / RECOMMENDATIONS
    # =====================================================

    elif (
        "improve" in query
        or "recommend" in query
        or "suggest" in query
        or "what should i do" in query
        or "how can i" in query
    ):

        response = f"""
### 💡 Improving your sleep profile

Your current Q-SLEEP assessment is **{current_prediction}**.

Based on your entered profile:

**Sleep:** {sleep_duration:.1f} hours  
**Stress:** {stress_level}/10  
**Heart Rate:** {heart_rate} BPM  
**Daily Steps:** {daily_steps:,}

### Start with these priorities

**1. 😴 Sleep consistency**  
Keep your sleep and wake times as consistent as possible.

**2. 🧠 Stress management**  
Use short relaxation, breathing or movement breaks during the day.

**3. 🚶 Regular activity**  
Maintain regular physical movement and avoid long periods of inactivity.

**4. 📱 Healthy sleep routine**  
Create a calmer environment and reduce stimulating activities
before bedtime.

For experimentation, use **What-If Simulation** to see how
changing individual lifestyle factors affects the model.
"""


    # =====================================================
    # WHAT-IF
    # =====================================================

    elif (
        "what if" in query
        or "scenario" in query
        or "change" in query
        or "simulate" in query
    ):

        response = """
### 🔄 Try a What-If scenario

Q-SLEEP can explore hypothetical lifestyle changes.

For example:

> What happens if I sleep 8 hours?

> What happens if my stress decreases?

> What if I increase my activity?

Use the **What-If Lifestyle Simulator** below to compare
a modified lifestyle profile with your current assessment.

The result represents a model-based scenario, not a guaranteed
real-world medical outcome.
"""


    # =====================================================
    # QUANTUM
    # =====================================================

    elif (
        "quantum" in query
        or "vqc" in query
        or "qubit" in query
    ):

        response = """
### ⚛️ How the Quantum Component Works

Q-SLEEP uses a **4-qubit Variational Quantum Circuit (VQC)**.

The quantum layer receives the four selected high-impact
features:

- **Stress Level**
- **Sleep Duration**
- **Heart Rate**
- **Age**

These values are transformed into quantum representations
using **angle encoding**.

The circuit then applies:

- Variational RY rotations
- RZ rotations
- CNOT-based entanglement
- Pauli-Z measurements

The resulting quantum features participate in the
hybrid Q-SLEEP prediction pipeline.

### In simple terms

**Lifestyle Data → Classical Feature Processing → Quantum Circuit
→ Quantum Features → Hybrid Prediction**
"""


    # =====================================================
    # AI / CLASSICAL MODEL
    # =====================================================

    elif (
        "ai" in query
        or "machine learning" in query
        or "classical" in query
        or "model" in query
    ):

        response = f"""
### 🤖 Classical AI Component

The classical part of Q-SLEEP analyzes lifestyle and
physiological features to generate the sleep assessment.

Important features include:

- Stress Level
- Sleep Duration
- Heart Rate
- Age
- Daily Steps
- Physical Activity Level
- BMI Category

Q-SLEEP also uses feature importance to make the model's
decision process more transparent.

Your current assessment is **{current_prediction}**.
"""


    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================

    elif (
        "feature" in query
        or "important" in query
        or "influence" in query
        or "contribute" in query
    ):

        response = """
### 📊 What influences the prediction?

The current Q-SLEEP feature analysis identifies these
as important contributors:

**Stress Level — 28.0%**  
**Sleep Duration — 24.0%**  
**Heart Rate — 14.1%**  
**Age — 13.2%**

Other contributing features include Daily Steps,
Physical Activity Level and BMI-related features.

This feature analysis helps explain why Q-SLEEP does not
rely on a single lifestyle measurement.
"""


    # =====================================================
    # HEALTH / MEDICAL QUESTIONS
    # =====================================================

    elif (
        "disease" in query
        or "diabetes" in query
        or "cancer" in query
        or "hypertension" in query
        or "heart disease" in query
        or "medical" in query
        or "diagnose" in query
    ):

        response = """
### 🩺 Health context

Q-SLEEP is designed for **sleep and lifestyle assessment**.

The current model was trained on sleep and lifestyle data.
It does **not** contain a dedicated diabetes, cancer,
hypertension or cardiovascular-disease prediction model.

Therefore, Q-SLEEP cannot diagnose those conditions.

It can help you understand lifestyle factors such as:

- Sleep duration
- Stress
- Physical activity
- Heart rate
- Daily steps
- BMI category

For medical symptoms or concerns, a qualified healthcare
professional should provide the appropriate evaluation.
"""


    # =====================================================
    # GENERAL SLEEP QUESTIONS
    # =====================================================

    elif (
        "sleep" in query
        or "tired" in query
        or "insomnia" in query
        or "rest" in query
    ):

        response = f"""
### 😴 Your Sleep Context

Your current sleep duration is **{sleep_duration:.1f} hours**.

Your Q-SLEEP assessment is **{current_prediction}**.

For healthier sleep habits, focus on:

- Consistent sleep and wake times
- Adequate sleep duration
- Regular daytime activity
- Stress management
- A relaxing pre-sleep routine

You can also experiment with your lifestyle using
**What-If Simulation**.
"""


    # =====================================================
    # GREETING
    # =====================================================

    elif (
        "hello" in query
        or "hi" in query
        or "hey" in query
        or "help" in query
    ):

        response = f"""
### 👋 Hello!

I'm **Q-SLEEP Copilot**.

Your current assessment is **{current_prediction}**.

You can ask me naturally about your current profile.

For example:

> Why did I get this result?

> Is my stress affecting my sleep?

> Is my sleep duration enough?

> What factors influence my prediction?

> How can I improve my sleep?

> Explain the quantum component.

> What happens if I change my lifestyle?
"""


    # =====================================================
    # FALLBACK
    # =====================================================

    else:

        response = f"""
### 🤖 Q-SLEEP Copilot

I understand that you're asking about:

**"{user_query}"**

I can currently help you interpret your **Q-SLEEP sleep
and lifestyle assessment**.

Your current assessment is **{current_prediction}**.

Try asking me about:

- 😴 Sleep duration
- 🧠 Stress
- ❤️ Heart rate
- 🚶 Activity and daily steps
- ⚖️ BMI
- 📊 Feature importance
- 🤖 Classical AI
- ⚛️ Quantum / VQC
- 🔄 What-If scenarios
- 💡 Ways to improve your sleep

You can ask naturally rather than using a specific command.
"""


    # =====================================================
    # SAVE ASSISTANT RESPONSE
    # =====================================================

    st.session_state.chat_history.append(
        ("assistant", response)
    )

    with st.chat_message("assistant"):
        st.markdown(response)
# =========================================================
# PREVENTIVE HEALTH SNAPSHOT
# =========================================================

st.markdown(
    '<div class="section-title">🩺 Preventive Health Snapshot</div>',
    unsafe_allow_html=True
)

st.caption(
    "Optional health markers provide educational screening indicators. "
    "They are separate from the trained Q-SLEEP sleep classifier."
)

enable_health = st.toggle(
    "Enable additional health screening",
    value=False
)

if enable_health:

    st.markdown("### Additional Health Markers")

    col1, col2 = st.columns(2)

    with col1:
        systolic_bp = st.number_input(
            "Systolic Blood Pressure (mmHg)",
            min_value=80,
            max_value=220,
            value=120,
            step=1
        )

        fasting_glucose = st.number_input(
            "Fasting Glucose (mg/dL)",
            min_value=50.0,
            max_value=300.0,
            value=90.0,
            step=1.0
        )

    with col2:
        diastolic_bp = st.number_input(
            "Diastolic Blood Pressure (mmHg)",
            min_value=40,
            max_value=140,
            value=80,
            step=1
        )

        hba1c = st.number_input(
            "HbA1c (%)",
            min_value=3.0,
            max_value=15.0,
            value=5.4,
            step=0.1
        )

else:
    systolic_bp = None
    diastolic_bp = None
    fasting_glucose = None
    hba1c = None

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

FEATURE_IMPORTANCE = {
    "Stress Level": 0.280481,
    "Sleep Duration": 0.240308,
    "Heart Rate": 0.141072,
    "Age": 0.131647,
    "Daily Steps": 0.068217,
    "Physical Activity Level": 0.067993,
    "BMI Category_Normal": 0.030828,
    "BMI Category_Overweight": 0.027928,
    "BMI Category_Obese": 0.006597,
    "BMI Category_Normal Weight": 0.004929
}


# =========================================================
# COPILOT RECOMMENDATION ENGINE
# =========================================================

def generate_recommendations(
    stress,
    sleep,
    steps,
    heart,
    activity,
    prediction
):

    recommendations = []

    if stress >= 7:
        recommendations.append(
            "🧘 Your stress level is high. "
            "Try a short relaxation routine, breathing exercise, "
            "or screen-free wind-down period before sleep."
        )

    if sleep < 6:
        recommendations.append(
            "🌙 Your sleep duration is below 6 hours. "
            "Gradually target at least 7 hours of sleep."
        )

    elif sleep < 7:
        recommendations.append(
            "🌙 Increasing your sleep duration toward 7–8 hours "
            "could improve your predicted sleep profile."
        )

    if steps < 5000:
        recommendations.append(
            "🚶 Your daily steps are relatively low. "
            "Consider adding a short walk during the day."
        )

    if heart > 90:
        recommendations.append(
            "❤️ Your entered heart rate is relatively high. "
            "Consider monitoring it alongside your activity and stress."
        )

    if activity < 40:
        recommendations.append(
            "🏃 Increasing regular physical activity may support "
            "a healthier lifestyle pattern."
        )

    if not recommendations:
        recommendations.append(
            "✨ Your lifestyle profile looks relatively balanced. "
            "Maintain consistent sleep, activity and stress-management habits."
        )

    return recommendations


# =========================================================
# CLASSICAL AI PREDICTION
# =========================================================

def classical_prediction():

    if classical_model is None:
        return None

    try:
        bmi_features = {
            "BMI Category_Normal": 1 if bmi_category == "Normal" else 0,
            "BMI Category_Normal Weight": 1 if bmi_category == "Normal Weight" else 0,
            "BMI Category_Obese": 1 if bmi_category == "Obese" else 0,
            "BMI Category_Overweight": 1 if bmi_category == "Overweight" else 0
        }

        # Exact feature order from the trained scaler
        features = np.array([[
            age,
            sleep_duration,
            physical_activity,
            stress_level,
            heart_rate,
            daily_steps,
            bmi_features["BMI Category_Normal"],
            bmi_features["BMI Category_Normal Weight"],
            bmi_features["BMI Category_Obese"],
            bmi_features["BMI Category_Overweight"]
        ]], dtype=float)

        if classical_scaler is not None:
            features_scaled = classical_scaler.transform(features)
        else:
            features_scaled = features

        prediction = classical_model.predict(features_scaled)[0]

        return str(prediction)

    except Exception as e:
        return f"Error: {e}"


# =========================================================
# MAIN ANALYSIS BUTTON
# =========================================================

st.write("")

analyze = st.button(
    "⚡ ANALYZE MY SLEEP PROFILE",
    type="primary"
)


if analyze:

    # -----------------------------------------------------
    # AGENT WORKFLOW
    # -----------------------------------------------------

    with st.status(
        "🤖 Q-SLEEP Copilot is analyzing...",
        expanded=True
    ):

        st.write(
            "👁️ Observing your lifestyle profile..."
        )

        st.write(
            "📊 Evaluating high-impact lifestyle features..."
        )

        st.write(
            "⚛️ Preparing the quantum feature transformation..."
        )

        st.write(
            "🔮 Running the hybrid prediction pipeline..."
        )

        st.write(
            "🧠 Generating personalized recommendations..."
        )

    # -----------------------------------------------------
    # PAYLOAD
    # -----------------------------------------------------

    payload = {
        "Stress Level": stress_level,
        "Sleep Duration": sleep_duration,
        "Heart Rate": heart_rate,
        "Age": age
    }

    # -----------------------------------------------------
    # QUANTUM PREDICTION
    # -----------------------------------------------------

    quantum_prediction = None
    quantum_error = None

    if quantum_function_available:

        try:

            quantum_prediction = predict_sleep_risk(
                payload
            )

        except Exception as e:

            quantum_error = str(e)

    else:

        quantum_error = quantum_import_error


    # -----------------------------------------------------
    # CLASSICAL PREDICTION
    # -----------------------------------------------------

    classical_result = classical_prediction()


    # -----------------------------------------------------
    # SHOW QUANTUM RESULT
    # -----------------------------------------------------

    if quantum_prediction is not None:

        prediction_text = str(
            quantum_prediction
        ).upper()

        st.markdown(
            f"""
            <div class="prediction-card">

                <div class="prediction-label">
                    QUANTUM–AI SLEEP ASSESSMENT
                </div>

                <div class="prediction-value">
                    {prediction_text}
                </div>

                <div>
                    ⚛️ 4-qubit Variational Quantum Circuit
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.warning(
            "Quantum prediction could not be executed."
        )

        if quantum_error:
            st.code(
                quantum_error
            )

        prediction_text = (
            classical_result
            if classical_result
            else "Unavailable"
        )


    st.session_state["prediction"] = prediction_text

    # =====================================================
    # PREDICTION COMPARISON
    # =====================================================

    st.markdown(
        '<div class="section-title">🔬 Hybrid Model View</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Classical AI",
            classical_result
            if classical_result
            else "Unavailable"
        )

    with c2:

        st.metric(
            "Quantum AI",
            str(quantum_prediction)
            if quantum_prediction
            else "Unavailable"
        )


    # =====================================================
    # WHY THIS RESULT?
    # =====================================================

    st.markdown(
        '<div class="section-title">🧠 Why this result?</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Feature importance from the trained AI model."
    )

    importance_df = pd.DataFrame(
        {
            "Feature": list(
                FEATURE_IMPORTANCE.keys()
            ),
            "Importance": list(
                FEATURE_IMPORTANCE.values()
            )
        }
    )

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    top_features = importance_df.head(6)

    for _, row in top_features.iterrows():

        feature = row["Feature"]
        score = row["Importance"]

        st.write(
            f"**{feature}** — {score:.3f}"
        )

        st.progress(
            min(
                int(score / 0.30 * 100),
                100
            )
        )


    st.info(
        "Stress Level and Sleep Duration are the two strongest "
        "features in the trained model. This means lifestyle "
        "changes affecting these variables can have a strong "
        "impact on the prediction."
    )


    # =====================================================
    # COPILOT
    # =====================================================

    st.markdown(
        '<div class="section-title">🤖 Q-SLEEP Copilot</div>',
        unsafe_allow_html=True
    )

    recommendations = generate_recommendations(
        stress_level,
        sleep_duration,
        daily_steps,
        heart_rate,
        physical_activity,
        prediction_text
    )

    for recommendation in recommendations:

        st.markdown(
            f"""
            <div class="copilot">
                {recommendation}
            </div>
            """,
            unsafe_allow_html=True
        )


    # =====================================================
    # PERSONALIZED SUMMARY
    # =====================================================

    st.markdown(
        '<div class="section-title">📋 Your Daily Summary</div>',
        unsafe_allow_html=True
    )

    summary = (
        f"Your current profile records "
        f"{sleep_duration:.1f} hours of sleep, "
        f"a stress level of {stress_level}/10, "
        f"{daily_steps:,} daily steps and "
        f"a heart rate of {heart_rate} BPM. "
    )

    if quantum_prediction is not None:

        summary += (
            f"The quantum-AI model predicts a "
            f"**{str(quantum_prediction)}** sleep-risk category."
        )

    else:

        summary += (
            "The quantum prediction is currently unavailable."
        )

    st.write(summary)


# =========================================================
# WHAT-IF SIMULATOR
# =========================================================

st.markdown(
    '<div class="section-title">🔄 What-If Lifestyle Simulator</div>',
    unsafe_allow_html=True
)

st.caption(
    "Ask: What happens if I change my habits?"
)


with st.expander(
    "Open What-If Simulator"
):

    st.write(
        "Create an alternative lifestyle scenario "
        "and compare the prediction."
    )

    col1, col2 = st.columns(2)

    with col1:

        scenario_sleep = st.number_input(
            "Scenario Sleep (hours)",
            min_value=1.0,
            max_value=15.0,
            value=8.0,
            step=0.5,
            key="scenario_sleep"
        )

        scenario_stress = st.slider(
            "Scenario Stress",
            min_value=1,
            max_value=10,
            value=4,
            key="scenario_stress"
        )

    with col2:

        scenario_steps = st.number_input(
            "Scenario Daily Steps",
            min_value=0,
            max_value=50000,
            value=9000,
            step=500,
            key="scenario_steps"
        )

        scenario_heart = st.number_input(
            "Scenario Heart Rate",
            min_value=40,
            max_value=180,
            value=70,
            step=1,
            key="scenario_heart"
        )


    simulate = st.button(
        "🔄 RUN WHAT-IF SIMULATION",
        type="primary"
    )

if simulate:

    scenario_payload = {
        "Stress Level": scenario_stress,
        "Sleep Duration": scenario_sleep,
        "Heart Rate": scenario_heart,
        "Age": age
    }

    if quantum_function_available:

        try:
            scenario_prediction = predict_sleep_risk(
                scenario_payload
            )

            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-label">
                        🔄 WHAT-IF SIMULATION RESULT
                    </div>

                    <div class="prediction-value">
                        {scenario_prediction}
                    </div>

                    <div class="prediction-description">
                        This is the predicted sleep-risk category
                        for your alternative lifestyle scenario.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:
            st.error(f"Simulation error: {e}")

    else:
        st.warning("Quantum prediction function is unavailable.")


#AI RECOMMENDED SCENARIO

st.markdown("## ✨ AI Recommended Scenario")

st.write(
    "Q-SLEEP evaluates realistic alternative lifestyle profiles "
    "using the trained prediction model."
)

if st.button("✨ Find Best Simulated Scenario"):

    if not quantum_function_available:
        st.warning("Quantum prediction function is unavailable.")

    else:
        try:
            scenarios = generate_scenarios(
                sleep_duration,
                stress_level,
                daily_steps,
                heart_rate
            )

            scenario_results = []

            for scenario in scenarios:

                payload = {
                    "Stress Level": scenario["stress"],
                    "Sleep Duration": scenario["sleep"],
                    "Heart Rate": scenario["heart_rate"],
                    "Age": age
                }

                prediction = predict_sleep_risk(payload)

                scenario_results.append({
                    **scenario,
                    "prediction": str(prediction)
                })

            st.session_state["scenario_results"] = scenario_results

        except Exception as e:
            st.error(f"Scenario simulation failed: {e}")


#DISPLAY RESULTS

if "scenario_results" in st.session_state:

    results = st.session_state["scenario_results"]

    st.markdown("### 🔮 Scenario Comparison")

    for result in results:

        st.markdown(
            f"""
            **{result['name']}**

            💤 Sleep: `{result['sleep']:.1f} hrs`  
            🧠 Stress: `{result['stress']}/10`  
            🚶 Steps: `{result['steps']:,}`  
            ❤️ Heart Rate: `{result['heart_rate']} BPM`  

            **Predicted Risk:** `{result['prediction']}`
            """
        )

        st.divider()

    # Find first non-current scenario with the most favorable result
    risk_order = {
        "Good": 0,
        "Moderate": 1,
        "Poor": 2
    }

    best = min(
        results,
        key=lambda x: risk_order.get(
            str(x["prediction"]).strip().title(),
            99
        )
    )

    st.success(
        f"🏆 **Best simulated scenario: {best['name']}**\n\n"
        f"Sleep: {best['sleep']:.1f} hrs  |  "
        f"Stress: {best['stress']}/10  |  "
        f"Steps: {best['steps']:,}\n\n"
        f"**Model prediction: {best['prediction']}**"
    )

    st.caption(
        "This is a model-based simulation. It does not guarantee a "
        "real-world health outcome."
    )

#IMPROVEMENT PREDICTIONS

st.markdown("## 🤖 Q-SLEEP Copilot")

st.write("Choose what you want to explore:")

col1, col2 = st.columns(2)

with col1:
    why = st.button("🔍 Why this prediction?")
    improve = st.button("✨ How can I improve?")

with col2:
    sleep_more = st.button("🔮 What if I sleep more?")
    quantum = st.button("⚛️ Explain quantum component")

if why:
    st.info(
        "The model's strongest factors are Stress Level, Sleep Duration, "
        "Heart Rate and Age. Stress and Sleep Duration have the highest "
        "feature-importance values."
    )

if improve:
    st.info(
        "Use the Personalized Improvement Plan and AI Recommended "
        "Scenario to explore changes to the strongest modifiable factors."
    )

if sleep_more:
    st.info(
        "Use the What-If Simulator to compare your current profile "
        "against a profile with increased sleep duration."
    )

if quantum:
    st.info(
        "Q-SLEEP uses a 4-qubit VQC with angle encoding, variational "
        "RY/RZ rotations, CNOT entanglement and Pauli-Z measurements."
    )


# =========================================================
# QUANTUM TECHNOLOGY SECTION
# =========================================================

st.markdown(
    '<div class="section-title">⚛️ Quantum Layer</div>',
    unsafe_allow_html=True
)

with st.expander(
    "How does the quantum component work?"
):

    st.write(
        """
        Q-SLEEP uses a 4-qubit Variational Quantum Circuit (VQC).

        The selected high-impact features are:

        • Stress Level
        • Sleep Duration
        • Heart Rate
        • Age

        These features are encoded into quantum states using
        rotation gates. Variational layers apply trainable
        quantum operations followed by entanglement using
        CNOT gates.

        The resulting quantum measurements are transformed
        into quantum features that are used by the trained
        quantum-hybrid classifier.
        """
    )

    st.code(
        """
4 Lifestyle Features
        ↓
Feature Scaling
        ↓
RY Feature Encoding
        ↓
4-Qubit VQC
        ↓
Variational Layers
        ↓
CNOT Entanglement
        ↓
Quantum Measurements
        ↓
Quantum Features
        ↓
Quantum Classifier
        ↓
Sleep-Risk Prediction
        """,
        language="text"
    )


# =========================================================
# ABOUT
# =========================================================

st.markdown(
    '<div class="section-title">ℹ️ About Q-SLEEP</div>',
    unsafe_allow_html=True
)

with st.expander(
    "About this project"
):

    st.write(
        """
        Q-SLEEP is a hybrid Quantum-AI lifestyle intelligence
        system designed to predict sleep-quality risk from
        daily lifestyle factors.

        The system combines:

        • Classical machine learning
        • A 4-qubit Variational Quantum Circuit
        • Feature-importance analysis
        • Personalized recommendations
        • What-if lifestyle simulation

        Instead of only returning a prediction, Q-SLEEP
        provides an interactive decision-support experience
        that helps users understand their result and explore
        how lifestyle changes may affect it.
        """
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "⚛️ Q-SLEEP • Hybrid Quantum–AI Lifestyle Intelligence"
)

st.caption(
    "Prototype for academic/research demonstration. "
    "Predictions are not medical diagnoses."
)