
def build_skin_query(zone, features):
    """
    Build a retrieval query from the analysed facial zone.

    Measurements are image-derived colour features, not diagnoses.
    """

    terms = [
        f"{zone} facial skin",
        "skin appearance and colour",
        "gentle skincare guidance",
    ]

    # Include the feature types actually produced by the analysis pipeline.
    if features.get("hsv") is not None:
        terms.append("HSV hue saturation and brightness characteristics")

    if features.get("rgb") is not None:
        terms.append("RGB colour characteristics")

    # Keep product retrieval relevant, rather than making it dominate
    # every query.
    terms.append("FOREO device specifications and appropriate usage")

    return " ".join(terms)
