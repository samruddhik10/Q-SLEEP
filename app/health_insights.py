# =========================================================
# Q-SLEEP — REAL-WORLD HEALTH INSIGHTS
# =========================================================

def analyze_blood_pressure(systolic, diastolic):
    """
    Educational BP screening based on American Heart Association
    blood pressure categories.
    """

    if systolic > 180 or diastolic > 120:
        return {
            "icon": "🚨",
            "title": "Cardiovascular / Blood Pressure",
            "status": "Very high reading",
            "level": "urgent",
            "analysis": (
                f"Your blood pressure reading is {systolic}/{diastolic} mmHg. "
                "This is a very high reading and should not be ignored. "
                "If this reading is confirmed or you have concerning symptoms, "
                "seek immediate medical attention."
            ),
            "tips": [
                "Repeat the measurement after resting quietly and using correct technique.",
                "Keep a record of repeated blood pressure readings.",
                "Discuss persistently high readings with a healthcare professional.",
                "Seek urgent medical attention if a very high reading occurs with concerning symptoms."
            ]
        }

    elif systolic >= 140 or diastolic >= 90:
        return {
            "icon": "🫀",
            "title": "Cardiovascular / Blood Pressure",
            "status": "Stage 2 hypertension range",
            "level": "high",
            "analysis": (
                f"Your blood pressure reading is {systolic}/{diastolic} mmHg. "
                "This falls in the Stage 2 hypertension range according to "
                "American Heart Association categories. A single reading does "
                "not establish a diagnosis, so repeated measurements and "
                "professional evaluation are important."
            ),
            "tips": [
                "Monitor your blood pressure regularly and record the readings.",
                "Prioritize a heart-healthy eating pattern and moderate sodium intake.",
                "Maintain regular physical activity appropriate for your fitness level.",
                "Discuss repeated elevated readings with a healthcare professional."
            ]
        }

    elif systolic >= 130 or diastolic >= 80:
        return {
            "icon": "🫀",
            "title": "Cardiovascular / Blood Pressure",
            "status": "Stage 1 hypertension range",
            "level": "elevated",
            "analysis": (
                f"Your blood pressure reading is {systolic}/{diastolic} mmHg. "
                "This falls in the Stage 1 hypertension range according to "
                "American Heart Association categories. This is a screening "
                "indicator rather than a diagnosis."
            ),
            "tips": [
                "Track your blood pressure at different times on different days.",
                "Stay physically active and avoid prolonged sedentary periods.",
                "Choose more vegetables, fruits, whole grains and other heart-healthy foods.",
                "Discuss persistent elevated readings with a healthcare professional."
            ]
        }

    elif systolic >= 120 and diastolic < 80:
        return {
            "icon": "🫀",
            "title": "Cardiovascular / Blood Pressure",
            "status": "Elevated blood pressure range",
            "level": "elevated",
            "analysis": (
                f"Your blood pressure reading is {systolic}/{diastolic} mmHg. "
                "The systolic value is in the elevated blood pressure range. "
                "Maintaining healthy lifestyle habits can support cardiovascular health."
            ),
            "tips": [
                "Continue regular physical activity.",
                "Prefer a balanced, heart-healthy diet.",
                "Be mindful of sodium intake.",
                "Monitor your blood pressure periodically."
            ]
        }

    else:
        return {
            "icon": "💚",
            "title": "Cardiovascular / Blood Pressure",
            "status": "Within normal range",
            "level": "normal",
            "analysis": (
                f"Your blood pressure reading is {systolic}/{diastolic} mmHg. "
                "This falls within the normal blood pressure category."
            ),
            "tips": [
                "Maintain regular physical activity.",
                "Continue a balanced, heart-healthy eating pattern.",
                "Maintain a consistent sleep routine.",
                "Continue periodic health monitoring."
            ]
        }


# =========================================================
# GLUCOSE ANALYSIS
# =========================================================

def analyze_fasting_glucose(glucose):
    """
    Educational fasting-glucose screening indicator.
    """

    if glucose >= 126:
        return {
            "icon": "🩸",
            "title": "Metabolic / Glucose Health",
            "status": "Diabetes-range indicator",
            "level": "high",
            "analysis": (
                f"Your fasting glucose value is {glucose:.0f} mg/dL. "
                "This is within the diabetes-range threshold used for "
                "diabetes testing. A single result does not diagnose diabetes "
                "and should be interpreted and confirmed by a healthcare professional."
            ),
            "tips": [
                "Discuss the result with a healthcare professional.",
                "Follow recommended repeat testing or confirmatory testing.",
                "Prioritize regular physical activity and balanced meals.",
                "Avoid relying on this Q-SLEEP indicator as a diagnosis."
            ]
        }

    elif glucose >= 100:
        return {
            "icon": "🩸",
            "title": "Metabolic / Glucose Health",
            "status": "Prediabetes-range indicator",
            "level": "elevated",
            "analysis": (
                f"Your fasting glucose value is {glucose:.0f} mg/dL. "
                "This falls in the prediabetes range used in standard "
                "diabetes testing guidelines. This is an indicator for "
                "follow-up, not a diagnosis."
            ),
            "tips": [
                "Discuss an elevated result with a healthcare professional.",
                "Increase regular physical activity.",
                "Choose more high-fiber whole foods and vegetables.",
                "Limit frequent intake of sugar-sweetened drinks and highly refined foods."
            ]
        }

    else:
        return {
            "icon": "💚",
            "title": "Metabolic / Glucose Health",
            "status": "Within typical fasting range",
            "level": "normal",
            "analysis": (
                f"Your fasting glucose value is {glucose:.0f} mg/dL. "
                "This is below the threshold commonly used for the "
                "prediabetes range."
            ),
            "tips": [
                "Maintain regular physical activity.",
                "Continue a balanced diet rich in whole foods.",
                "Maintain a consistent sleep routine.",
                "Continue routine health screening as appropriate."
            ]
        }


# =========================================================
# HbA1c ANALYSIS
# =========================================================

def analyze_hba1c(hba1c):
    """
    Educational HbA1c screening indicator.
    """

    if hba1c >= 6.5:
        return {
            "icon": "🩸",
            "title": "HbA1c / Metabolic Health",
            "status": "Diabetes-range indicator",
            "level": "high",
            "analysis": (
                f"Your HbA1c value is {hba1c:.1f}%. "
                "This is within the diabetes-range threshold used in "
                "diabetes testing. HbA1c results require clinical interpretation "
                "and confirmation where appropriate."
            ),
            "tips": [
                "Discuss the result with a healthcare professional.",
                "Follow any recommended confirmatory testing.",
                "Maintain regular physical activity.",
                "Follow an appropriate nutrition and health plan recommended by your clinician."
            ]
        }

    elif hba1c >= 5.7:
        return {
            "icon": "🩸",
            "title": "HbA1c / Metabolic Health",
            "status": "Prediabetes-range indicator",
            "level": "elevated",
            "analysis": (
                f"Your HbA1c value is {hba1c:.1f}%. "
                "This falls within the commonly used prediabetes range. "
                "This result is an indicator for follow-up and is not a diagnosis by Q-SLEEP."
            ),
            "tips": [
                "Discuss the result with a healthcare professional.",
                "Aim for regular physical activity.",
                "Emphasize vegetables, whole grains, fiber and minimally processed foods.",
                "Monitor future glucose-related measurements as recommended."
            ]
        }

    else:
        return {
            "icon": "💚",
            "title": "HbA1c / Metabolic Health",
            "status": "Within typical range",
            "level": "normal",
            "analysis": (
                f"Your HbA1c value is {hba1c:.1f}%. "
                "This is below the commonly used prediabetes threshold."
            ),
            "tips": [
                "Maintain regular physical activity.",
                "Continue a balanced eating pattern.",
                "Maintain healthy sleep habits.",
                "Continue routine preventive health checks."
            ]
        }


# =========================================================
# SLEEP HEALTH ANALYSIS
# =========================================================

def analyze_sleep(sleep_duration, stress_level, daily_steps):
    """
    Lifestyle-based sleep health interpretation.
    """

    tips = []

    if sleep_duration < 7:
        status = "Sleep duration below the usual adult target"
        level = "elevated"

        analysis = (
            f"You reported approximately {sleep_duration:.1f} hours of sleep. "
            "For most adults, regularly getting less than the recommended "
            "amount of sleep can be associated with poorer health and daytime functioning."
        )

        tips = [
            "Aim for a consistent sleep and wake schedule.",
            "Create a relaxing wind-down routine before bedtime.",
            "Reduce bright screens and stimulating activities close to bedtime.",
            "Use the What-If Simulator to explore a longer sleep duration."
        ]

    elif sleep_duration > 10:
        status = "Long sleep duration indicator"
        level = "attention"

        analysis = (
            f"You reported approximately {sleep_duration:.1f} hours of sleep. "
            "Long sleep duration can have many explanations, including recovery "
            "from sleep loss, schedule differences or other factors. Context matters."
        )

        tips = [
            "Keep a consistent sleep and wake schedule.",
            "Track whether long sleep is persistent or occasional.",
            "Review sleep quality alongside sleep duration.",
            "Discuss persistent unusual sleep patterns with a healthcare professional."
        ]

    else:
        status = "Sleep duration within the usual adult target"
        level = "normal"

        analysis = (
            f"You reported approximately {sleep_duration:.1f} hours of sleep. "
            "This falls within the typical recommended range for many adults."
        )

        tips = [
            "Maintain a consistent sleep and wake schedule.",
            "Continue regular physical activity.",
            "Keep your sleeping environment comfortable and distraction-free.",
            "Continue monitoring sleep quality and daytime energy."
        ]

    return {
        "icon": "😴",
        "title": "Sleep Health",
        "status": status,
        "level": level,
        "analysis": analysis,
        "tips": tips
    }


# =========================================================
# STRESS ANALYSIS
# =========================================================

def analyze_stress(stress_level):
    """
    Lifestyle stress interpretation.
    """

    if stress_level >= 8:

        return {
            "icon": "🧠",
            "title": "Stress & Recovery",
            "status": "High stress indicator",
            "level": "high",
            "analysis": (
                f"Your reported stress level is {stress_level}/10. "
                "Higher perceived stress can interfere with relaxation and sleep quality. "
                "The Q-SLEEP system treats this as a lifestyle indicator rather than a diagnosis."
            ),
            "tips": [
                "Try a short breathing or relaxation routine each day.",
                "Include regular physical movement during the day.",
                "Keep your sleep and wake schedule consistent.",
                "If high stress persists or affects daily life, consider speaking with a qualified professional."
            ]
        }

    elif stress_level >= 5:

        return {
            "icon": "🧠",
            "title": "Stress & Recovery",
            "status": "Moderate stress indicator",
            "level": "moderate",
            "analysis": (
                f"Your reported stress level is {stress_level}/10. "
                "Moderate stress may affect recovery and sleep depending on its "
                "duration, intensity and individual context."
            ),
            "tips": [
                "Take short movement or breathing breaks during the day.",
                "Maintain consistent sleep habits.",
                "Schedule time for relaxation or enjoyable activities.",
                "Use What-If Simulation to explore lower stress scenarios."
            ]
        }

    else:

        return {
            "icon": "💚",
            "title": "Stress & Recovery",
            "status": "Lower stress indicator",
            "level": "normal",
            "analysis": (
                f"Your reported stress level is {stress_level}/10. "
                "This indicates a relatively lower reported stress level in the "
                "context of the Q-SLEEP lifestyle profile."
            ),
            "tips": [
                "Continue healthy stress-management habits.",
                "Maintain regular physical activity.",
                "Protect your sleep schedule.",
                "Continue balancing work, study and recovery time."
            ]
        }


# =========================================================
# MAIN FUNCTION — IMPORT THIS INTO APP.PY
# =========================================================

def analyze_health(payload):

    insights = []

    # Sleep
    insights.append(
        analyze_sleep(
            payload["Sleep Duration"],
            payload["Stress Level"],
            payload["Daily Steps"]
        )
    )

    # Stress
    insights.append(
        analyze_stress(
            payload["Stress Level"]
        )
    )

    # Blood pressure
    if (
        payload.get("Systolic BP") is not None
        and payload.get("Diastolic BP") is not None
    ):
        insights.append(
            analyze_blood_pressure(
                payload["Systolic BP"],
                payload["Diastolic BP"]
            )
        )

    # Fasting glucose
    if payload.get("Fasting Glucose") is not None:
        insights.append(
            analyze_fasting_glucose(
                payload["Fasting Glucose"]
            )
        )

    # HbA1c
    if payload.get("HbA1c") is not None:
        insights.append(
            analyze_hba1c(
                payload["HbA1c"]
            )
        )

    return insights