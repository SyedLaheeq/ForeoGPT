
import json


ZONE_CONTEXT = {
    "forehead": {
        "anatomy": (
            "Upper facial region, including the forehead "
            "and area above the eyebrows."
        ),
        "guidance_focus": [
            "Gentle cleansing of the forehead",
            "Avoiding harsh or irritating products",
            "Maintaining a consistent skincare routine"
        ]
    },

    "nose": {
        "anatomy": (
            "Central facial region, including the nose "
            "and its surrounding creases."
        ),
        "guidance_focus": [
            "Gentle cleansing around the nose and its creases",
            "Avoiding aggressive scrubbing",
            "Maintaining the skin barrier"
        ]
    },

    "chin": {
        "anatomy": (
            "Lower facial region, including the chin."
        ),
        "guidance_focus": [
            "Gentle cleansing of the chin",
            "Avoiding harsh or irritating products",
            "Maintaining a consistent skincare routine"
        ]
    }
}


def build_llm_input(skin_context):
    """
    Convert retrieved skin context into structured,
    JSON-serializable input for the LLM.
    """

    if not isinstance(skin_context, dict):
        raise TypeError("skin_context must be a dictionary")

    zones = []
    evidence = []

    for zone, data in skin_context.get("zones", {}).items():

        if data.get("status") != "retrieved":
            zones.append({
                "zone": zone,
                "status": "skipped",
                "reason": data.get(
                    "reason",
                    "No valid analysis or retrieval"
                )
            })
            continue

        features = data.get("features", {})

        if not isinstance(features, dict):
            raise ValueError(
                f"Features for {zone} must be a dictionary"
            )

        zone_context = ZONE_CONTEXT.get(
            zone,
            {
                "anatomy": "Facial skin region.",
                "guidance_focus": [
                    "Gentle skincare",
                    "Avoiding irritation"
                ]
            }
        )

        zones.append({
            "zone": zone,
            "status": "analyzed",
            "anatomy": zone_context["anatomy"],
            "guidance_focus": zone_context["guidance_focus"],
            "features": features
        })

        for index, document in enumerate(
            data.get("documents", []), start=1
        ):
            evidence.append({
                "evidence_id": f"{zone}_{index}",
                "zone": zone,
                "text": document
            })

    result = {
        "schema_version": "1.1",

        "task": (
            "Generate cautious, evidence-grounded and "
            "facial-zone-specific skincare guidance."
        ),

        "safety_constraints": [
            "Do not diagnose medical conditions.",
            "Do not invent measurements or evidence.",
            "Only make claims supported by retrieved evidence.",
            "Treat image-derived measurements as approximate.",
            "Do not infer oiliness, acne, hydration or sebum "
            "levels from the supplied colour measurements.",
            "Do not assume a facial zone has a particular "
            "skin condition.",
            "Anatomical context may guide general skincare "
            "advice but is not evidence of a skin condition."
        ],

        "zones": zones,
        "evidence": evidence
    }

    json.dumps(result, allow_nan=False)

    return result
