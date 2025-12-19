#!/usr/bin/env python3
"""
Main pipeline for SVS to DICOM conversion with OCR processing.

This script:
1. Converts SVS files to DICOM format (organized by image type)
2. Converts DICOM label images to PNG for OCR
3. Runs OCR on label images with bounding box visualization
4. Converts processed PNGs back to DICOM
5. Maintains the original folder structure (label/, overview/, thumbnail/, volume/)
"""

from pathlib import Path
from typing import Optional

from src.convert_svs_to_dicom import convert_svs_to_dicom
from src.dicom_png_conversion import dicom_to_png, png_to_dicom
from src.ocr import ocr_images


def process_svs_files(
    svs_paths: list[str | Path],
    output_dir: str | Path,
    run_ocr: bool = True,
    draw_boxes: bool = True,
    min_confidence: float = 0.3,
    gpu: bool = True,
    include_label: bool = True,
    include_overview: bool = True,
    include_thumbnail: bool = True,
    include_levels: Optional[list[int]] = None,
    on_progress: Optional[callable] = None,
) -> dict:
    """
    Process SVS files through the full pipeline.

    Parameters
    ----------
    svs_paths : list[str | Path]
        List of paths to SVS files to process.
    output_dir : str | Path
        Base output directory for all results.
    run_ocr : bool, default True
        Whether to run OCR on label images.
    draw_boxes : bool, default True
        Whether to draw bounding boxes on OCR results.
    min_confidence : float, default 0.3
        Minimum OCR confidence threshold.
    gpu : bool, default True
        Whether to use GPU for OCR.
    include_label : bool, default True
        Include label images in DICOM conversion.
    include_overview : bool, default True
        Include overview images in DICOM conversion.
    include_thumbnail : bool, default True
        Include thumbnail images in DICOM conversion.
    include_levels : list[int] | None, default None
        Pyramid levels to include. None includes all.
    on_progress : callable | None, default None
        Progress callback function(stage, current, total, message).

    Returns
    -------
    dict
        Results dictionary containing paths and OCR results for each SVS file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    total_svs = len(svs_paths)

    for svs_idx, svs_path in enumerate(svs_paths):
        svs_path = Path(svs_path)
        svs_name = svs_path.stem

        if on_progress:
            on_progress("svs", svs_idx + 1, total_svs, f"Processing {svs_path.name}")

        svs_result = {
            "svs_path": str(svs_path),
            "dicom_files": {},
            "png_files": {},
            "ocr_results": [],
            "processed_dicoms": {},
        }

        # Step 1: Convert SVS to DICOM
        print(f"\n[1/4] Converting SVS to DICOM: {svs_path.name}")
        dicom_output_dir = output_dir / svs_name / "dicom"

        try:
            dicom_results = convert_svs_to_dicom(
                svs_paths=[svs_path],
                output_dir=dicom_output_dir,
                include_label=include_label,
                include_overview=include_overview,
                include_thumbnail=include_thumbnail,
                include_levels=include_levels,
            )

            # Get the organized DICOM files
            if svs_path.name in dicom_results:
                svs_result["dicom_files"] = {
                    img_type: [str(p) for p in paths]
                    for img_type, paths in dicom_results[svs_path.name].items()
                }
        except Exception as e:
            print(f"  Error converting SVS: {e}")
            results[svs_name] = svs_result
            continue

        # Step 2: Convert label DICOMs to PNG for OCR
        print(f"[2/4] Converting label DICOMs to PNG")
        png_output_dir = output_dir / svs_name / "png"
        label_pngs = []

        # Process each image type, but focus on label for OCR
        for img_type, dicom_paths in svs_result["dicom_files"].items():
            img_type_png_dir = png_output_dir / img_type

            for dicom_path in dicom_paths:
                dicom_path = Path(dicom_path)
                png_result = dicom_to_png(dicom_path, img_type_png_dir)

                if png_result.success:
                    if img_type not in svs_result["png_files"]:
                        svs_result["png_files"][img_type] = []
                    svs_result["png_files"][img_type].append({
                        "png_path": str(png_result.output_path),
                        "dicom_path": str(dicom_path),
                    })

                    # Track label PNGs for OCR
                    if img_type == "label":
                        label_pngs.append({
                            "png_path": png_result.output_path,
                            "dicom_path": dicom_path,
                        })
                else:
                    print(f"  Warning: Failed to convert {dicom_path.name}: {png_result.error}")

        # Step 3: Run OCR on label images
        if run_ocr and label_pngs:
            print(f"[3/4] Running OCR on {len(label_pngs)} label image(s)")
            ocr_output_dir = output_dir / svs_name / "ocr"

            label_png_paths = [p["png_path"] for p in label_pngs]

            ocr_results = ocr_images(
                image_paths=label_png_paths,
                languages=["en"],
                gpu=gpu,
                min_confidence=min_confidence,
                draw_boxes=draw_boxes,
                output_dir=ocr_output_dir if draw_boxes else None,
            )

            for ocr_result, label_info in zip(ocr_results, label_pngs):
                svs_result["ocr_results"].append({
                    "png_path": str(label_info["png_path"]),
                    "dicom_path": str(label_info["dicom_path"]),
                    "text": ocr_result.text,
                    "confidence": ocr_result.confidence_avg,
                    "box_count": len(ocr_result.boxes),
                    "annotated_image": str(ocr_result.annotated_image_path) if ocr_result.annotated_image_path else None,
                    "boxes_json": str(ocr_result.boxes_json_path) if ocr_result.boxes_json_path else None,
                    "success": ocr_result.success,
                    "error": ocr_result.error,
                })
        else:
            print(f"[3/4] Skipping OCR (run_ocr={run_ocr}, label_pngs={len(label_pngs)})")

        # Step 4: Convert PNGs back to DICOM (maintaining folder structure)
        print(f"[4/4] Converting PNGs back to DICOM")
        processed_dicom_dir = output_dir / svs_name / "processed_dicom"

        for img_type, png_infos in svs_result["png_files"].items():
            img_type_dicom_dir = processed_dicom_dir / img_type
            img_type_dicom_dir.mkdir(parents=True, exist_ok=True)

            if img_type not in svs_result["processed_dicoms"]:
                svs_result["processed_dicoms"][img_type] = []

            for png_info in png_infos:
                png_path = Path(png_info["png_path"])
                reference_dicom = Path(png_info["dicom_path"])

                # For label images with OCR, use the annotated version if available
                if img_type == "label" and draw_boxes:
                    # Find the annotated image for this label
                    for ocr_info in svs_result["ocr_results"]:
                        if ocr_info["png_path"] == str(png_path) and ocr_info["annotated_image"]:
                            png_path = Path(ocr_info["annotated_image"])
                            break

                output_dicom_path = img_type_dicom_dir / f"{png_path.stem}.dcm"
                result = png_to_dicom(png_path, reference_dicom, output_dicom_path)

                if result.success:
                    svs_result["processed_dicoms"][img_type].append(str(result.output_path))
                else:
                    print(f"  Warning: Failed to convert {png_path.name} to DICOM: {result.error}")

        results[svs_name] = svs_result
        print(f"  Completed processing {svs_name}")

    return results


def main():
    # =========================================================================
    # CONFIGURATION - Edit these values directly
    # =========================================================================

    # Input SVS files (list of paths)
    svs_files = [
        "data/sample.svs",
    ]

    # Output directory for results
    output_dir = "data/output"

    # OCR settings
    run_ocr = True
    draw_boxes = True
    min_confidence = 0.3
    gpu = False

    # Image type settings
    include_label = True
    include_overview = True
    include_thumbnail = True

    # Pyramid levels to include (None for all, or list like [0, 1, 2] or [-1] for smallest)
    include_levels = [-1]

    # =========================================================================
    # END CONFIGURATION
    # =========================================================================

    # Validate SVS files exist
    svs_paths = []
    for svs_file in svs_files:
        path = Path(svs_file)
        if not path.exists():
            print(f"Warning: SVS file not found: {svs_file}")
            continue
        if path.suffix.lower() != ".svs":
            print(f"Warning: Not an SVS file: {svs_file}")
            continue
        svs_paths.append(path)

    if not svs_paths:
        print("Error: No valid SVS files provided")
        return 1

    print(f"Processing {len(svs_paths)} SVS file(s)")
    print(f"Output directory: {output_dir}")
    print(f"OCR enabled: {run_ocr}")
    print(f"Draw boxes: {draw_boxes}")
    print(f"GPU: {gpu}")
    print()

    # Run the pipeline
    results = process_svs_files(
        svs_paths=svs_paths,
        output_dir=output_dir,
        run_ocr=run_ocr,
        draw_boxes=draw_boxes,
        min_confidence=min_confidence,
        gpu=gpu,
        include_label=include_label,
        include_overview=include_overview,
        include_thumbnail=include_thumbnail,
        include_levels=include_levels,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for svs_name, result in results.items():
        print(f"\n{svs_name}:")

        # DICOM files
        total_dicoms = sum(len(v) for v in result["dicom_files"].values())
        print(f"  DICOM files created: {total_dicoms}")
        for img_type, paths in result["dicom_files"].items():
            print(f"    {img_type}/: {len(paths)} file(s)")

        # Processed DICOMs
        total_processed = sum(len(v) for v in result["processed_dicoms"].values())
        print(f"  Processed DICOM files: {total_processed}")
        for img_type, paths in result["processed_dicoms"].items():
            print(f"    {img_type}/: {len(paths)} file(s)")

    print("\nDone!")
    return 0


if __name__ == "__main__":
    exit(main())
