def generate_recommendations(
    sleep_duration,
    stress_level,
    daily_steps,
    physical_activity,
    heart_rate
):
    recommendations = []

    if sleep_duration < 7:
        recommendations.append({
            "factor": "Sleep Duration",
            "priority": "HIGH",
            "message": (
                f"Your current simulated sleep duration is {sleep_duration:.1f} hours. "
                "Explore increasing it toward 7–8 hours."
            )
        })

    if stress_level >= 7:
        recommendations.append({
            "factor": "Stress Level",
            "priority": "HIGH",
            "message": (
                f"Your current stress level is {stress_level}/10. "
                "Explore a lower-stress scenario."
            )
        })

    if daily_steps < 7000:
        recommendations.append({
            "factor": "Daily Activity",
            "priority": "MEDIUM",
            "message": (
                f"Your current activity is {daily_steps:,} steps/day. "
                "Explore gradually increasing daily activity."
            )
        })

    if physical_activity < 45:
        recommendations.append({
            "factor": "Physical Activity",
            "priority": "MEDIUM",
            "message": (
                "Your physical activity level can be explored through "
                "a more active simulated profile."
            )
        })

    if heart_rate > 80:
        recommendations.append({
            "factor": "Heart Rate",
            "priority": "MEDIUM",
            "message": (
                "The entered heart-rate value is relatively elevated. "
                "Persistent concerns should be discussed with a healthcare professional."
            )
        })

    if not recommendations:
        recommendations.append({
            "factor": "Overall Profile",
            "priority": "LOW",
            "message": (
                "Your entered profile is relatively balanced across the "
                "measured lifestyle variables."
            )
        })

    return recommendations