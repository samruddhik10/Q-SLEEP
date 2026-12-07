def generate_scenarios(
    sleep_duration,
    stress_level,
    daily_steps,
    heart_rate
):
    return [
        {
            "name": "Current Profile",
            "sleep": sleep_duration,
            "stress": stress_level,
            "steps": daily_steps,
            "heart_rate": heart_rate
        },

        {
            "name": "More Sleep",
            "sleep": min(sleep_duration + 1, 10),
            "stress": stress_level,
            "steps": daily_steps,
            "heart_rate": heart_rate
        },

        {
            "name": "Lower Stress",
            "sleep": sleep_duration,
            "stress": max(stress_level - 2, 1),
            "steps": daily_steps,
            "heart_rate": heart_rate
        },

        {
            "name": "More Activity",
            "sleep": sleep_duration,
            "stress": stress_level,
            "steps": min(daily_steps + 2000, 20000),
            "heart_rate": heart_rate
        },

        {
            "name": "Balanced Improvement",
            "sleep": min(sleep_duration + 1, 10),
            "stress": max(stress_level - 2, 1),
            "steps": min(daily_steps + 2000, 20000),
            "heart_rate": heart_rate
        }
    ]