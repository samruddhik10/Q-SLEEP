# Q-SLEEP: Hybrid Quantum–AI Lifestyle Intelligence

Q-SLEEP is an AI-powered sleep-risk assessment and lifestyle intelligence platform that combines classical machine learning with a 4-qubit Variational Quantum Circuit (VQC). It analyzes lifestyle information to predict sleep-risk categories and provides personalized recommendations through an interactive Streamlit dashboard.

## Key Features

- **Sleep Risk Prediction:** Predicts Good, Moderate, or Poor sleep-risk categories.
- **Classical Machine Learning:** Uses a trained Random Forest classifier.
- **Quantum-Hybrid Pipeline:** Uses a 4-qubit Variational Quantum Circuit to generate quantum features, followed by an SVC classifier.
- **Lifestyle Analysis:** Evaluates age, sleep duration, stress, heart rate, daily steps, physical activity, and BMI category.
- **AI Recommended Scenarios:** Compares five alternative lifestyle profiles and identifies the scenario with the lowest predicted risk.
- **What-If Simulator:** Explores how changes in lifestyle inputs affect model predictions.
- **Personalized Recommendations:** Provides suggestions based on the user's lifestyle profile.
- **Q-SLEEP Copilot:** Offers an interactive assistant for questions about sleep and lifestyle.
- **Preventive Health Snapshot:** Provides educational screening indicators using optional health markers.

## Quantum-Classical Architecture

The quantum-hybrid prediction pipeline consists of:

1. Four lifestyle features are selected: Stress Level, Sleep Duration, Heart Rate, and Age.
2. A trained StandardScaler transforms the input features.
3. A 4-qubit Variational Quantum Circuit performs angle encoding using RY rotations.
4. Trainable RY and RZ rotations and CNOT entanglement operations process the quantum states.
5. Pauli-Z measurements generate quantum feature vectors.
6. A trained Support Vector Classifier (SVC) predicts the sleep-risk category.
7. A label encoder converts numerical predictions into Good, Moderate, or Poor.

The circuit runs using PennyLane's `default.qubit` simulator. It is a software-based quantum simulation, not execution on physical quantum hardware.

A separate Random Forest model provides a classical machine-learning prediction for comparison.

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- PennyLane
- Joblib
- Matplotlib / Seaborn

## Project Structure

```text
Q-SLEEP/
├── app.py
├── app/
│   ├── recommendations.py
│   ├── what_if.py
│   └── health_insights.py
├── quantum/
│   └── qc_model.py
├── models/
│   ├── best_classical_model.pkl
│   ├── scaler.pkl
│   ├── quantum_scaler.pkl
│   ├── quantum_classifier.pkl
│   ├── quantum_label_encoder.pkl
│   └── vqc_weights.npy
├── data/
│   └── Sleep_health_and_lifestyle_dataset.csv
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/samruddhik10/Q-SLEEP.git
cd Q-SLEEP
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Outputs

The application predicts three sleep-risk categories:

| Prediction | Meaning |
|---|---|
| Good | Model predicts a comparatively favorable sleep profile |
| Moderate | Model identifies a moderate level of sleep risk |
| Poor | Model identifies a comparatively higher level of sleep risk |

These are machine-learning predictions, not medical diagnoses.

## Achievement

**Second Runner-Up – IEEE Quantum AI Hackathon**

Developed Q-SLEEP: Hybrid Quantum-AI Lifestyle Intelligence, combining classical machine learning and quantum circuit simulation for lifestyle-based sleep-risk prediction.

## Disclaimer

Q-SLEEP is an academic and research prototype. Its predictions and recommendations are for educational purposes only and should not replace professional medical advice or diagnosis.