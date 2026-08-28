def calculate_quality_score(features, prediction):
    """
    Calculate an interpretable image quality score
    from 0 to 100.
    """

    score = 100.0
    issues = []

    label = prediction["label"]
    confidence = prediction["confidence"]

    # --------------------------------------------------------
    # Blur / sharpness
    # --------------------------------------------------------

    sharpness = features["sharpness"]

    if sharpness < 50:
        score -= 30

        issues.append({
            "type": "blur",
            "severity": "high",
            "confidence": confidence
        })

    elif sharpness < 150:
        score -= 15

        issues.append({
            "type": "blur",
            "severity": "medium",
            "confidence": confidence
        })

    # --------------------------------------------------------
    # Underexposure
    # --------------------------------------------------------

    brightness = features["brightness"]

    if brightness < 60:
        score -= 30

        issues.append({
            "type": "underexposure",
            "severity": "high",
            "confidence": confidence
        })

    elif brightness < 90:
        score -= 15

        issues.append({
            "type": "underexposure",
            "severity": "medium",
            "confidence": confidence
        })

    # --------------------------------------------------------
    # Overexposure
    # --------------------------------------------------------

    bright_ratio = features["bright_pixel_ratio"]

    if bright_ratio > 0.50:
        score -= 30

        issues.append({
            "type": "overexposure",
            "severity": "high",
            "confidence": confidence
        })

    elif bright_ratio > 0.30:
        score -= 15

        issues.append({
            "type": "overexposure",
            "severity": "medium",
            "confidence": confidence
        })

    # --------------------------------------------------------
    # Noise
    # --------------------------------------------------------

    noise = features["noise"]

    if noise > 20:
        score -= 25

        issues.append({
            "type": "noise",
            "severity": "high",
            "confidence": confidence
        })

    elif noise > 10:
        score -= 12

        issues.append({
            "type": "noise",
            "severity": "medium",
            "confidence": confidence
        })

    # --------------------------------------------------------
    # Severe degradation
    # --------------------------------------------------------

    if label == "severe_degradation":
        score -= 35

        issues.append({
            "type": "severe_degradation",
            "severity": "high",
            "confidence": confidence
        })

    # --------------------------------------------------------
    # Defect
    # --------------------------------------------------------

    if label == "defect":
        score -= 25

        issues.append({
            "type": "visual_defect",
            "severity": (
                "high"
                if confidence >= 0.80
                else "medium"
            ),
            "confidence": confidence
        })

    # --------------------------------------------------------
    # ML-predicted noise
    # --------------------------------------------------------

    if label == "noise" and noise > 8:

        if not any(
            issue["type"] == "noise"
            for issue in issues
        ):

            score -= 15

            issues.append({
                "type": "noise",
                "severity": "medium",
                "confidence": confidence
            })

    # --------------------------------------------------------
    # ML-predicted blur
    # --------------------------------------------------------

    if label == "blur" and sharpness < 150:

        if not any(
            issue["type"] == "blur"
            for issue in issues
        ):

            score -= 15

            issues.append({
                "type": "blur",
                "severity": "medium",
                "confidence": confidence
            })

    # --------------------------------------------------------
    # ML-predicted exposure
    # --------------------------------------------------------

    if label == "underexposure" and brightness < 90:

        if not any(
            issue["type"] == "underexposure"
            for issue in issues
        ):

            score -= 15

            issues.append({
                "type": "underexposure",
                "severity": "medium",
                "confidence": confidence
            })

    if label == "overexposure" and bright_ratio > 0.30:

        if not any(
            issue["type"] == "overexposure"
            for issue in issues
        ):

            score -= 15

            issues.append({
                "type": "overexposure",
                "severity": "medium",
                "confidence": confidence
            })

    # --------------------------------------------------------
    # Keep score between 0 and 100
    # --------------------------------------------------------

    score = max(0, min(100, score))

    # --------------------------------------------------------
    # Overall quality label
    # --------------------------------------------------------

    if score >= 80:
        quality_label = "ACCEPTABLE"

    elif score >= 50:
        quality_label = "DEGRADED"

    else:
        quality_label = "DEFECTIVE"

    # Remove duplicate issue types
    unique_issues = {}

    for issue in issues:
        unique_issues[issue["type"]] = issue

    issues = list(unique_issues.values())

    # Round confidence
    for issue in issues:
        issue["confidence"] = round(
            issue["confidence"],
            4
        )

    return {
        "quality_score": int(round(score)),
        "quality_label": quality_label,
        "issues": issues
    }