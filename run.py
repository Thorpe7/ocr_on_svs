#!/usr/bin/env python3
"""
Main pipeline for SVS to DICOM conversion with OCR and PHI redaction.

This script:
1. Converts SVS files to DICOM format (all requested image types)
2. Converts DICOM label images to PNG for OCR (only labels - they contain PHI)
3. Runs OCR on label images to extract text and bounding boxes
4. Detects PHI (Protected Health Information) in extracted text
5. Outputs all DICOMs:
   - Label images: redacted PNG converted back to DICOM
   - Other images (overview, thumbnail, volume): copied directly to output

By default, only the final processed_dicom/ folder is kept.
Intermediate files (png/, dicom/, redacted/) can be saved with debug flags.
"""

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from src.convert_svs_to_dicom import convert_svs_to_dicom
from src.dicom_png_conversion import dicom_to_png, png_to_dicom
from src.ocr import ocr_images
from src.redact_label_image import LabelRedactor


def process_svs_files(
    svs_paths: list[str | Path],
    output_dir: str | Path,
    run_ocr: bool = True,
    run_phi_detection: bool = True,
    min_ocr_confidence: float = 0.3,
    min_phi_confidence: float = 0.5,
    phi_allowlist: Optional[set[str]] = None,
    phi_denylist: Optional[set[str]] = None,
    gpu: bool = True,
    # Image type options (all default to True for full extraction)
    include_label: bool = True,
    include_overview: bool = True,
    include_thumbnail: bool = True,
    include_levels: Optional[list[int]] = None,  # None = all levels
    # Output structure options
    flat_output: bool = False,
    # Debug/output options
    save_intermediate_dicom: bool = False,
    save_png: bool = False,
    save_redacted_png: bool = False,
    save_ocr_annotated: bool = False,
    save_ocr_json: bool = False,
    debug: bool = False,
    on_progress: Optional[callable] = None,
) -> dict:
    """
    Process SVS files through the full pipeline with PHI redaction.

    All specified image types are extracted from SVS and converted to DICOM.
    Only label images go through the PHI detection pipeline (OCR → PHI detection
    → redaction) since they contain patient information. Other image types
    (overview, thumbnail, volume) are passed through directly to the output.

    Parameters
    ----------
    svs_paths : list[str | Path]
        List of paths to SVS files to process.
    output_dir : str | Path
        Base output directory for all results.
    run_ocr : bool, default True
        Whether to run OCR on label images.
    run_phi_detection : bool, default True
        Whether to run PHI detection and redaction on OCR results.
    min_ocr_confidence : float, default 0.3
        Minimum OCR confidence threshold.
    min_phi_confidence : float, default 0.5
        Minimum PHI detection confidence threshold.
    phi_allowlist : set[str] | None, default None
        Terms to never classify as PHI (e.g., hospital names, test codes).
    phi_denylist : set[str] | None, default None
        Terms to always classify as PHI (force redaction).
    gpu : bool, default True
        Whether to use GPU for OCR and PHI detection.
    include_label : bool, default True
        Include label images in output (PHI detection applied).
    include_overview : bool, default True
        Include overview images in output (passed through, no PHI processing).
    include_thumbnail : bool, default True
        Include thumbnail images in output (passed through, no PHI processing).
    include_levels : list[int] | None, default None
        Pyramid levels to include. None means all levels (passed through, no PHI processing).
    flat_output : bool, default False
        If True, output all processed DICOMs to a single flat folder.
        If False, organize by image type (label/, overview/, thumbnail/, volume/).
    save_intermediate_dicom : bool, default False
        If True, save intermediate DICOM files (dicom/ folder).
    save_png : bool, default False
        If True, save intermediate PNG files (png/ folder).
    save_redacted_png : bool, default False
        If True, save redacted PNG files (redacted/ folder).
    save_ocr_annotated : bool, default False
        If True, save OCR annotated images with bounding boxes (ocr/ folder).
    save_ocr_json : bool, default False
        If True, save OCR results (text and bounding boxes) to JSON files (ocr/ folder).
    debug : bool, default False
        If True, include detailed PHI detection info in results.
    on_progress : callable | None, default None
        Progress callback function(stage, current, total, message).

    Returns
    -------
    dict
        Results dictionary containing paths, OCR results, and PHI info for each SVS file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    total_svs = len(svs_paths)

    # Initialize PHI redactor if needed
    redactor = None
    if run_phi_detection:
        redactor = LabelRedactor(
            allowlist=phi_allowlist,
            denylist=phi_denylist,
            min_confidence=min_phi_confidence,
            device="cuda" if gpu else "cpu",
        )

    # Create temporary directory for intermediate files if not saving them
    temp_dir = None
    if not (save_intermediate_dicom and save_png and save_redacted_png):
        temp_dir = tempfile.mkdtemp(prefix="ocr_pipeline_")

    try:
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
                "phi_results": [],
                "redacted_images": [],
                "processed_dicoms": {},
            }

            # Determine output directories (permanent or temporary)
            if save_intermediate_dicom:
                dicom_output_dir = output_dir / svs_name / "dicom"
            else:
                dicom_output_dir = Path(temp_dir) / svs_name / "dicom"

            if save_png:
                png_output_dir = output_dir / svs_name / "png"
            else:
                png_output_dir = Path(temp_dir) / svs_name / "png"

            if save_redacted_png:
                redacted_output_dir = output_dir / svs_name / "redacted"
            else:
                redacted_output_dir = Path(temp_dir) / svs_name / "redacted"

            if save_ocr_annotated or save_ocr_json:
                ocr_output_dir = output_dir / svs_name / "ocr"
            else:
                ocr_output_dir = None

            # Step 1: Convert SVS to DICOM (all requested image types)
            print(f"\n[1/5] Converting SVS to DICOM: {svs_path.name}")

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

            # Step 2: Convert label DICOMs to PNG for OCR/PHI processing
            # Only label images go through PHI pipeline - they contain patient info
            # Other image types (overview, thumbnail, volume) are passed through directly in Step 5
            print(f"[2/5] Converting label DICOMs to PNG for PHI processing")
            label_pngs = []

            label_dicom_paths = svs_result["dicom_files"].get("label", [])
            if label_dicom_paths:
                img_type_png_dir = png_output_dir / "label"

                for dicom_path in label_dicom_paths:
                    dicom_path = Path(dicom_path)
                    png_result = dicom_to_png(dicom_path, img_type_png_dir)

                    if png_result.success:
                        if "label" not in svs_result["png_files"]:
                            svs_result["png_files"]["label"] = []
                        svs_result["png_files"]["label"].append({
                            "png_path": str(png_result.output_path),
                            "dicom_path": str(dicom_path),
                        })

                        label_pngs.append({
                            "png_path": png_result.output_path,
                            "dicom_path": dicom_path,
                        })
                    else:
                        print(f"  Warning: Failed to convert {dicom_path.name}: {png_result.error}")
            else:
                print(f"  No label images found")

            # Step 3: Run OCR on label images
            ocr_boxes_by_path = {}  # Store OCR boxes for PHI detection

            if run_ocr and label_pngs:
                print(f"[3/5] Running OCR on {len(label_pngs)} label image(s)")

                label_png_paths = [p["png_path"] for p in label_pngs]

                ocr_results = ocr_images(
                    image_paths=label_png_paths,
                    languages=["en"],
                    gpu=gpu,
                    min_confidence=min_ocr_confidence,
                    draw_boxes=save_ocr_annotated,
                    save_json=save_ocr_json,
                    output_dir=ocr_output_dir,
                )

                for ocr_result, label_info in zip(ocr_results, label_pngs):
                    png_path_str = str(label_info["png_path"])

                    # Store boxes for PHI detection
                    ocr_boxes_by_path[png_path_str] = ocr_result.boxes

                    svs_result["ocr_results"].append({
                        "png_path": png_path_str,
                        "dicom_path": str(label_info["dicom_path"]),
                        "text": ocr_result.text,
                        "confidence": ocr_result.confidence_avg,
                        "box_count": len(ocr_result.boxes),
                        "boxes": ocr_result.boxes,
                        "annotated_image": str(ocr_result.annotated_image_path) if ocr_result.annotated_image_path else None,
                        "boxes_json": str(ocr_result.boxes_json_path) if ocr_result.boxes_json_path else None,
                        "success": ocr_result.success,
                        "error": ocr_result.error,
                    })

                    if ocr_result.success:
                        print(f"    OCR: {len(ocr_result.boxes)} text region(s) found")
            else:
                print(f"[3/5] Skipping OCR (run_ocr={run_ocr}, label_pngs={len(label_pngs)})")

            # Step 4: Run PHI detection and redaction on label images
            redacted_paths = {}  # Map original PNG path -> redacted PNG path

            if run_phi_detection and run_ocr and label_pngs and redactor:
                print(f"[4/5] Running PHI detection and redaction")
                redacted_output_dir.mkdir(parents=True, exist_ok=True)

                for label_info in label_pngs:
                    png_path = label_info["png_path"]
                    png_path_str = str(png_path)

                    # Get OCR boxes for this image
                    ocr_boxes = ocr_boxes_by_path.get(png_path_str, [])

                    if not ocr_boxes:
                        print(f"    No OCR boxes for {png_path.name}, skipping PHI detection")
                        continue

                    # Run PHI detection
                    redacted_path = redacted_output_dir / f"{png_path.stem}_redacted.png"

                    phi_result = redactor.process_image(
                        image_path=png_path,
                        ocr_boxes=ocr_boxes,
                        output_path=redacted_path,
                        debug=debug,
                    )

                    if phi_result.success:
                        phi_info = {
                            "png_path": png_path_str,
                            "phi_detected": phi_result.has_phi,
                            "phi_count": phi_result.phi_count,
                            "phi_texts": phi_result.phi_texts,
                            "phi_entity_types": phi_result.phi_entity_types,
                            "redacted_image": str(phi_result.redacted_image_path) if phi_result.redacted_image_path else None,
                        }

                        if debug and phi_result.all_boxes:
                            phi_info["all_boxes"] = [box.to_dict() for box in phi_result.all_boxes]

                        svs_result["phi_results"].append(phi_info)

                        if phi_result.has_phi:
                            redacted_paths[png_path_str] = str(phi_result.redacted_image_path)
                            if save_redacted_png:
                                svs_result["redacted_images"].append(str(phi_result.redacted_image_path))
                            print(f"    PHI found: {phi_result.phi_count} region(s) redacted")
                        else:
                            print(f"    No PHI detected")
                    else:
                        print(f"    PHI detection failed for {png_path.name}: {phi_result.error}")
            else:
                print(f"[4/5] Skipping PHI detection (run_phi_detection={run_phi_detection})")

            # Step 5: Output all DICOMs to processed_dicom folder
            # - Label images: convert redacted PNG back to DICOM
            # - Other images (overview, thumbnail, volume): copy DICOM directly
            print(f"[5/5] Outputting all DICOMs")
            processed_dicom_dir = output_dir / svs_name / "processed_dicom"
            processed_dicom_dir.mkdir(parents=True, exist_ok=True)

            # Process all image types from the original DICOM extraction
            for img_type, dicom_paths in svs_result["dicom_files"].items():
                # Determine output directory based on flat_output setting
                if flat_output:
                    output_dicom_dir = processed_dicom_dir
                else:
                    output_dicom_dir = processed_dicom_dir / img_type
                    output_dicom_dir.mkdir(parents=True, exist_ok=True)

                if img_type not in svs_result["processed_dicoms"]:
                    svs_result["processed_dicoms"][img_type] = []

                for dicom_path_str in dicom_paths:
                    dicom_path = Path(dicom_path_str)

                    if img_type == "label":
                        # Label images: use redacted PNG if available, convert back to DICOM
                        # Find the corresponding PNG
                        png_info = next(
                            (p for p in svs_result["png_files"].get("label", [])
                             if p["dicom_path"] == dicom_path_str),
                            None
                        )

                        if png_info:
                            png_path = Path(png_info["png_path"])
                            png_path_str = str(png_path)

                            # Use redacted version if available
                            final_png_path = png_path
                            is_redacted = False
                            if png_path_str in redacted_paths:
                                final_png_path = Path(redacted_paths[png_path_str])
                                is_redacted = True
                                print(f"    Using redacted image for {png_path.stem}")

                            # For flat output, prefix filename with image type
                            if flat_output:
                                output_dicom_path = output_dicom_dir / f"{img_type}_{dicom_path.stem}.dcm"
                            else:
                                output_dicom_path = output_dicom_dir / f"{dicom_path.stem}.dcm"

                            result = png_to_dicom(final_png_path, dicom_path, output_dicom_path)

                            if result.success:
                                svs_result["processed_dicoms"][img_type].append({
                                    "dicom_path": str(result.output_path),
                                    "source_png": str(final_png_path) if save_png or save_redacted_png else None,
                                    "is_redacted": is_redacted,
                                })
                            else:
                                print(f"  Warning: Failed to convert {final_png_path.name} to DICOM: {result.error}")
                        else:
                            # No PNG was created (OCR disabled?), copy original DICOM
                            if flat_output:
                                output_dicom_path = output_dicom_dir / f"{img_type}_{dicom_path.stem}.dcm"
                            else:
                                output_dicom_path = output_dicom_dir / f"{dicom_path.stem}.dcm"

                            shutil.copy2(dicom_path, output_dicom_path)
                            svs_result["processed_dicoms"][img_type].append({
                                "dicom_path": str(output_dicom_path),
                                "source_png": None,
                                "is_redacted": False,
                            })
                    else:
                        # Non-label images (overview, thumbnail, volume): copy DICOM directly
                        if flat_output:
                            output_dicom_path = output_dicom_dir / f"{img_type}_{dicom_path.stem}.dcm"
                        else:
                            output_dicom_path = output_dicom_dir / f"{dicom_path.stem}.dcm"

                        shutil.copy2(dicom_path, output_dicom_path)
                        svs_result["processed_dicoms"][img_type].append({
                            "dicom_path": str(output_dicom_path),
                            "source_png": None,
                            "is_redacted": False,
                        })
                        print(f"    Copied {img_type} DICOM: {dicom_path.name}")

            # Clear temporary paths from results if not saving
            if not save_intermediate_dicom:
                svs_result["dicom_files"] = {}
            if not save_png:
                svs_result["png_files"] = {}

            results[svs_name] = svs_result
            print(f"  Completed processing {svs_name}")

    finally:
        # Clean up temporary directory
        if temp_dir and Path(temp_dir).exists():
            shutil.rmtree(temp_dir)
            print(f"\nCleaned up temporary files")

    return results


def main():
    # Input SVS files (list of paths)
    svs_files = [
        "data/sample.svs",
    ]

    # Output directory for results
    output_dir = "data/output"

    # OCR settings
    run_ocr = True
    min_ocr_confidence = 0.3

    # PHI Detection and Redaction settings
    run_phi_detection = True
    min_phi_confidence = 0.5

    # Terms to never classify as PHI
    phi_allowlist = {
        # "Moffitt Cancer Center",
    }

    # Always redact these specific terms
    phi_denylist = {}

    # GPU settings
    gpu = False

    # Image type options - which images to extract from SVS
    # All image types are converted to DICOM and included in output
    include_label = True        # Label images
    include_overview = True     # Overview images
    include_thumbnail = True    # Thumbnail images
    include_levels = None       # Volume pyramid levels: None=all, []=none, [0,1]=specific levels

    # Output structure options
    # Flat dir for True, False creates subfolders (label/, overview/, thumbnail/, volume/)
    flat_output = True

    # Debug/Output options - set to True to save intermediate files
    save_intermediate_dicom = True
    save_png = True
    save_redacted_png = True
    save_ocr_annotated = True
    save_ocr_json = True
    debug = True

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
    # Build image types string
    img_types = []
    if include_label:
        img_types.append("label (PHI processed)")
    if include_overview:
        img_types.append("overview")
    if include_thumbnail:
        img_types.append("thumbnail")
    if include_levels is None:
        img_types.append("volume (all levels)")
    elif include_levels:
        img_types.append(f"volume (levels {include_levels})")
    print(f"Image types: {', '.join(img_types) if img_types else 'none'}")
    print(f"Output structure: {'flat' if flat_output else 'organized by type'}")
    print(f"OCR enabled: {run_ocr}")
    print(f"PHI detection enabled: {run_phi_detection}")
    if phi_allowlist:
        print(f"PHI allowlist: {phi_allowlist}")
    print(f"GPU: {gpu}")
    print(f"Save intermediate files: dicom={save_intermediate_dicom}, png={save_png}, redacted={save_redacted_png}, ocr_img={save_ocr_annotated}, ocr_json={save_ocr_json}")
    print()

    # Run the pipeline
    results = process_svs_files(
        svs_paths=svs_paths,
        output_dir=output_dir,
        run_ocr=run_ocr,
        run_phi_detection=run_phi_detection,
        min_ocr_confidence=min_ocr_confidence,
        min_phi_confidence=min_phi_confidence,
        phi_allowlist=phi_allowlist,
        phi_denylist=phi_denylist,
        gpu=gpu,
        include_label=include_label,
        include_overview=include_overview,
        include_thumbnail=include_thumbnail,
        include_levels=include_levels,
        flat_output=flat_output,
        save_intermediate_dicom=save_intermediate_dicom,
        save_png=save_png,
        save_redacted_png=save_redacted_png,
        save_ocr_annotated=save_ocr_annotated,
        save_ocr_json=save_ocr_json,
        debug=debug,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for svs_name, result in results.items():
        print(f"\n{svs_name}:")

        # DICOM files (only if saved)
        if result["dicom_files"]:
            total_dicoms = sum(len(v) for v in result["dicom_files"].values())
            print(f"  Intermediate DICOM files: {total_dicoms}")
            for img_type, paths in result["dicom_files"].items():
                print(f"    {img_type}/: {len(paths)} file(s)")

        # OCR results
        if result["ocr_results"]:
            total_boxes = sum(ocr_info["box_count"] for ocr_info in result["ocr_results"] if ocr_info["success"])
            print(f"  OCR: {len(result['ocr_results'])} image(s) processed, {total_boxes} text region(s) found")

        # PHI results
        if result["phi_results"]:
            total_phi_images = sum(1 for p in result["phi_results"] if p["phi_detected"])
            total_phi_regions = sum(p["phi_count"] for p in result["phi_results"] if p["phi_detected"])
            print(f"  PHI: {total_phi_images} image(s) with PHI, {total_phi_regions} region(s) redacted")

        # Redacted images (only if saved)
        if result["redacted_images"]:
            print(f"  Redacted images saved: {len(result['redacted_images'])}")

        # Processed DICOMs (always saved - this is the main output)
        total_processed = sum(len(v) for v in result["processed_dicoms"].values())
        redacted_count = sum(
            1 for img_type_dicoms in result["processed_dicoms"].values()
            for d in img_type_dicoms
            if isinstance(d, dict) and d.get("is_redacted")
        )
        print(f"  Final DICOM files: {total_processed} ({redacted_count} with PHI redacted)")
        if flat_output:
            print(f"    processed_dicom/: {total_processed} file(s) (flat)")
        else:
            for img_type, dicom_infos in result["processed_dicoms"].items():
                print(f"    {img_type}/: {len(dicom_infos)} file(s)")

    print("\nDone!")
    return 0


if __name__ == "__main__":
    exit(main())
