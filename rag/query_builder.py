
def build_skin_query(zone, features):
    """
    Build a retrieval query from the analysed facial zone.

    Measurements are image-derived colour features,
    not clinical diagnoses.
    """

    zone_topics = {
        "forehead": "forehead skincare cleansing and skin barrier care",
        "nose": "nose skincare gentle cleansing and pore care",
        "chin": "chin skincare gentle cleansing and skin barrier care"
    }

    terms = [
        zone_topics.get(zone, f"{zone} facial skincare"),
        "evidence-based skincare guidance"
    ]

    if features.get("hsv") is not None:
        terms.append("HSV colour measurements")

    if features.get("rgb") is not None:
        terms.append("RGB colour measurements")

    return " ".join(terms)
