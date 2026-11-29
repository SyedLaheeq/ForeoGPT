
import cv2
import json
from pathlib import Path

from vision.sam3_client import send_image_to_sam3
from analysis.mvp_pipeline import run_color_analysis

from rag.skin_context import build_skin_context
from rag.llm_input import build_llm_input
from rag.gemini_client import generate_with_gemini


PROJECT_DIR = Path(__file__).resolve().parent.parent

CAPTURE_PATH = PROJECT_DIR / "output" / "webcam_capture.jpg"
OUTPUT_PATH = PROJECT_DIR / "output" / "webcam_segmented.jpg"


# --------------------------------------------------
# FOREO PRODUCT RECOMMENDATIONS
# --------------------------------------------------

def display_foreo_recommendations(zone_results):

    product_file = (
        PROJECT_DIR
        / "knowledge"
        / "raw"
        / "foreo"
        / "products.json"
    )

    with open(product_file, "r", encoding="utf-8") as file:
        products = json.load(file)

    print("\n" + "=" * 50)
    print("FOREO PRODUCT RECOMMENDATIONS")
    print("=" * 50)

    for zone, analysis in zone_results.items():

        if analysis["status"] != "analyzed":
            print(f"\n{zone.upper()}: Skipped (not analyzed)")
            continue

        product = products.get(zone)

        if product is None:
            continue

        print(f"\n--- {zone.upper()} ---")
        print("Product:", product["name"])
        print("Purpose:", product["purpose"])
        print("Why explore it:", product["reason"])

    print("\nNote:")
    print(
        "Products are suggested based on documented "
        "product purposes and facial-zone availability. "
        "They are not diagnoses or confirmed assessments "
        "of individual product suitability."
    )

    print("=" * 50)


def main():

    # --------------------------------------------------
    # 1. WEBCAM CAPTURE
    # --------------------------------------------------

    CAPTURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    WINDOW_NAME = "Skin-GPT | Camera Preview"

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    print("\nSkin-GPT Camera")
    print("-----------------------------")
    print("Click inside the camera preview.")
    print("SPACE : Capture and analyse")
    print("ESC   : Exit")
    print("-----------------------------\n")

    captured = False

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKeyEx(10)

            if key == 32:

                cv2.imwrite(
                    str(CAPTURE_PATH),
                    frame
                )

                captured = True

                print("\nImage captured.")
                break

            if key == 27:

                print("\nCamera cancelled.")
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

    if not captured:
        return

    # --------------------------------------------------
    # 2. SAM3 SEGMENTATION
    # --------------------------------------------------

    print("\nUploading image to SAM3...")
    print("Processing forehead, nose and chin...")

    result = send_image_to_sam3(
        CAPTURE_PATH,
        OUTPUT_PATH
    )

    image_rgb = result["image"]
    zone_results = result["zone_results"]
    result_path = result["overlay_path"]

    print("\nSegmentation successful!")
    print("Original image:", image_rgb.shape)

    for zone, data in zone_results.items():

        print(
            f"{zone}: "
            f"{len(data['scores'])} detections, "
            f"mask shape: {data['masks'].shape}"
        )

    print("Saved overlay:", result_path)

    # --------------------------------------------------
    # 3. SKIN FEATURE ANALYSIS
    # --------------------------------------------------

    print("\nRunning skin analysis...")

    analysis_result = run_color_analysis(
        image_rgb,
        zone_results
    )

    print("\nSkin Analysis Result:")

    for zone, data in analysis_result["zones"].items():

        print(f"\n{zone}: {data['status']}")

        if data["status"] == "analyzed":

            print(
                "Normalized features:",
                data["normalized_features"]
            )

            print("Quality:", data["quality"])

    print(
        "\nOverall quality:",
        analysis_result["quality"]
    )

    quality = analysis_result["quality"]

    print(
        f"Analysis coverage: "
        f"{quality['zones_detected']}/"
        f"{quality['total_zones']} "
        f"zones ({quality['coverage']:.0%})"
    )

    # --------------------------------------------------
    # 4. RAG KNOWLEDGE RETRIEVAL
    # --------------------------------------------------

    print("\nRetrieving relevant skincare knowledge...")

    skin_context = build_skin_context(
        analysis_result["zones"]
    )

    for zone, data in skin_context["zones"].items():

        print(f"\n{zone}: {data['status']}")

        if data["status"] == "retrieved":

            print("Query:", data["query"])

            print(
                "Retrieved documents:",
                len(data["documents"])
            )

    # --------------------------------------------------
    # 5. BUILD STRUCTURED LLM INPUT
    # --------------------------------------------------

    print("\nBuilding structured LLM input...")

    llm_input = build_llm_input(
        skin_context
    )

    print("Zones:", len(llm_input["zones"]))

    print(
        "Evidence documents:",
        len(llm_input["evidence"])
    )

    # --------------------------------------------------
    # 6. GENERATE GEMINI RECOMMENDATIONS
    # --------------------------------------------------

    print("\nGenerating Gemini recommendations...")

    try:

        recommendations = generate_with_gemini(
            llm_input
        )

    except Exception as e:

        print("\nGemini recommendation generation failed.")
        print("Error:", e)

        return

    print("Inference mode:", recommendations["mode"])

    print("\n" + "=" * 50)
    print("SKIN-GPT RECOMMENDATIONS")
    print("=" * 50)

    print("\nSummary:")
    print(recommendations["summary"])

    for zone_result in recommendations["zone_results"]:

        print(
            f"\n--- {zone_result['zone'].upper()} ---"
        )

        print("Observations:")
        print(zone_result["observations"])

        print("Suggestions:")

        if zone_result["suggestions"]:

            for suggestion in zone_result["suggestions"]:
                print(f"  - {suggestion}")

        else:

            print("  No supported suggestions found.")

        print(
            "Evidence references:",
            zone_result["evidence_references"]
        )

    print("\nLimitations:")

    for limitation in recommendations["limitations"]:
        print(f"  - {limitation}")

    print("\nSafety note:")
    print(recommendations["safety_note"])

    print("\n" + "=" * 50)

    # --------------------------------------------------
    # 7. FOREO PRODUCT RECOMMENDATIONS
    # --------------------------------------------------

    display_foreo_recommendations(
        analysis_result["zones"]
    )

    # --------------------------------------------------
    # 8. DISPLAY SEGMENTATION RESULT
    # --------------------------------------------------

    segmented = cv2.imread(str(result_path))

    if segmented is not None:

        cv2.imshow(
            "Skin-GPT | Segmentation Result",
            segmented
        )

        print("\nPress any key in the image window to close.")

        cv2.waitKey(0)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
