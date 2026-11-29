
import requests
import base64
import io
import numpy as np
from pathlib import Path
from PIL import Image


SAM3_URL = "https://chowder-groove-irritable.ngrok-free.dev"


def send_image_to_sam3(image_path, output_path="output/webcam_segmented.jpg"):
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with image_path.open("rb") as image_file:
        response = requests.post(
            f"{SAM3_URL}/frame",
            files={
                "file": (
                    image_path.name,
                    image_file,
                    "image/jpeg"
                )
            },
            timeout=180
        )

    response.raise_for_status()
    data = response.json()

    if data.get("status") != "success":
        raise RuntimeError(f"SAM3 error: {data}")

    # Decode original image
    original_bytes = base64.b64decode(data["image"])
    original_image = Image.open(
        io.BytesIO(original_bytes)
    ).convert("RGB")

    image_rgb = np.array(original_image)

    # Decode annotated overlay
    overlay_bytes = base64.b64decode(data["overlay"])
    output_path.write_bytes(overlay_bytes)

    # Decode masks, scores and boxes
    archive_bytes = base64.b64decode(data["zone_data"])

    with np.load(io.BytesIO(archive_bytes)) as archive:
        zone_results = {}

        for zone in data["zones"]:
            zone_results[zone] = {
                "scores": archive[f"{zone}_scores"].copy(),
                "boxes": archive[f"{zone}_boxes"].copy(),
                "masks": archive[f"{zone}_masks"].copy()
            }

    print("SAM3 segmentation received.")
    print("Zones:", list(zone_results.keys()))
    print("Original image:", image_rgb.shape)
    print("Overlay saved:", output_path.resolve())

    return {
        "image": image_rgb,
        "zone_results": zone_results,
        "overlay_path": output_path
    }
