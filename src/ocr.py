"""
OCR utilities using EasyOCR.

Provides modular functions for performing OCR on images with configurable
parameters for character filtering, confidence thresholds, and output formats.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class OCRResult:
    """Result from OCR on a single image."""

    file_path: Path
    text: str
    boxes: list[dict]
    confidence_avg: float
    success: bool
    error: Optional[str] = None
    annotated_image_path: Optional[Path] = None
    boxes_json_path: Optional[Path] = None


def _get_reader(
    languages: list[str] = ["en"],
    gpu: bool = True,
    model_storage_directory: Optional[str] = None,
) -> easyocr.Reader:
    """
    Get or create an EasyOCR Reader instance.

    Parameters
    ----------
    languages : list[str], default ["en"]
        List of language codes to enable.
    gpu : bool, default True
        Whether to use GPU acceleration.
    model_storage_directory : str | None, default None
        Custom directory for model storage.

    Returns
    -------
    easyocr.Reader
        Configured EasyOCR reader instance.
    """
    return easyocr.Reader(
        languages,
        gpu=gpu,
        model_storage_directory=model_storage_directory,
    )


def draw_bounding_boxes(
    image_path: str | Path,
    boxes: list[dict],
    output_path: str | Path,
    box_color: tuple[int, int, int] = (255, 0, 0),
    text_color: tuple[int, int, int] = (255, 255, 255),
    box_width: int = 2,
    font_size: int = 12,
) -> Path:
    """
    Draw bounding boxes with confidence percentages on an image.

    Parameters
    ----------
    image_path : str | Path
        Path to the source image.
    boxes : list[dict]
        List of box dictionaries with 'bbox', 'text', and 'confidence' keys.
    output_path : str | Path
        Path to save the annotated image.
    box_color : tuple[int, int, int], default (255, 0, 0)
        RGB color for bounding boxes (red).
    text_color : tuple[int, int, int], default (255, 255, 255)
        RGB color for confidence text (white).
    box_width : int, default 2
        Width of bounding box lines.
    font_size : int, default 12
        Font size for confidence labels.

    Returns
    -------
    Path
        Path to the saved annotated image.
    """
    image_path = Path(image_path)
    output_path = Path(output_path)

    # Load image
    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")

    draw = ImageDraw.Draw(img)

    # Try to load a font, fall back to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    except (OSError, IOError):
        try:
            font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()

    for box_data in boxes:
        bbox = box_data["bbox"]
        confidence = box_data["confidence"]

        # bbox is a list of 4 points: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        # Convert to polygon points
        points = [(int(p[0]), int(p[1])) for p in bbox]

        # Draw bounding box
        draw.polygon(points, outline=box_color, width=box_width)

        # Calculate top-right corner for confidence label
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        top_right_x = max(x_coords)
        top_right_y = min(y_coords)

        # Draw confidence percentage
        confidence_text = f"{confidence * 100:.0f}%"

        # Get text bounding box for background
        text_bbox = draw.textbbox((0, 0), confidence_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        # Position text at top-right corner of bbox
        text_x = top_right_x - text_width - 2
        text_y = top_right_y - text_height - 2

        # Ensure text stays within image bounds
        text_x = max(0, text_x)
        text_y = max(0, text_y)

        # Draw background rectangle for text
        bg_padding = 2
        draw.rectangle(
            [
                text_x - bg_padding,
                text_y - bg_padding,
                text_x + text_width + bg_padding,
                text_y + text_height + bg_padding,
            ],
            fill=box_color,
        )

        # Draw confidence text
        draw.text((text_x, text_y), confidence_text, fill=text_color, font=font)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img.save(output_path)
    return output_path


def save_boxes_json(
    boxes: list[dict],
    output_path: str | Path,
    image_path: Optional[str | Path] = None,
    additional_metadata: Optional[dict] = None,
) -> Path:
    """
    Save bounding boxes to a JSON file.

    Parameters
    ----------
    boxes : list[dict]
        List of box dictionaries with 'bbox', 'text', and 'confidence' keys.
    output_path : str | Path
        Path to save the JSON file.
    image_path : str | Path | None, default None
        Original image path to include in metadata.
    additional_metadata : dict | None, default None
        Additional metadata to include in the JSON.

    Returns
    -------
    Path
        Path to the saved JSON file.
    """
    output_path = Path(output_path)

    # Build JSON structure
    data = {
        "source_image": str(image_path) if image_path else None,
        "box_count": len(boxes),
        "boxes": [
            {
                "bbox": box["bbox"],
                "text": box["text"],
                "confidence": box["confidence"],
                "confidence_percent": f"{box['confidence'] * 100:.1f}%",
            }
            for box in boxes
        ],
    }

    if additional_metadata:
        data["metadata"] = additional_metadata

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    return output_path


def ocr_single_image(
    image_path: str | Path,
    reader: easyocr.Reader,
    allowlist: Optional[str] = None,
    blocklist: Optional[str] = None,
    min_confidence: float = 0.0,
    paragraph: bool = False,
    detail: bool = True,
    batch_size: int = 1,
    contrast_ths: float = 0.1,
    adjust_contrast: float = 0.5,
    width_ths: float = 0.5,
    height_ths: float = 0.5,
    draw_boxes: bool = False,
    save_json: bool = False,
    output_dir: Optional[str | Path] = None,
    box_color: tuple[int, int, int] = (255, 0, 0),
    font_size: int = 12,
) -> OCRResult:
    """
    Perform OCR on a single image.

    Parameters
    ----------
    image_path : str | Path
        Path to the image file.
    reader : easyocr.Reader
        Initialized EasyOCR reader.
    allowlist : str | None, default None
        Characters to allow (whitelist). If set, only these chars are recognized.
    blocklist : str | None, default None
        Characters to block. Ignored if allowlist is set.
    min_confidence : float, default 0.0
        Minimum confidence threshold (0.0-1.0). Results below this are filtered.
    paragraph : bool, default False
        If True, merge text into paragraphs.
    detail : bool, default True
        If True, return bounding box details.
    batch_size : int, default 1
        Batch size for processing. Higher = faster but more memory.
    contrast_ths : float, default 0.1
        Contrast threshold for reprocessing low-contrast regions.
    adjust_contrast : float, default 0.5
        Target contrast for adjustment.
    width_ths : float, default 0.5
        Maximum horizontal distance to merge boxes.
    height_ths : float, default 0.5
        Maximum difference in box height for merging.
    draw_boxes : bool, default False
        If True, save annotated image with bounding boxes.
    save_json : bool, default False
        If True, save OCR results (text and bounding boxes) to JSON file.
    output_dir : str | Path | None, default None
        Directory to save outputs. Required if draw_boxes=True or save_json=True.
    box_color : tuple[int, int, int], default (255, 0, 0)
        RGB color for bounding boxes.
    font_size : int, default 12
        Font size for confidence labels.

    Returns
    -------
    OCRResult
        OCR result containing text, bounding boxes, and confidence.
    """
    image_path = Path(image_path)

    if not image_path.exists():
        return OCRResult(
            file_path=image_path,
            text="",
            boxes=[],
            confidence_avg=0.0,
            success=False,
            error=f"File not found: {image_path}",
        )

    if (draw_boxes or save_json) and output_dir is None:
        return OCRResult(
            file_path=image_path,
            text="",
            boxes=[],
            confidence_avg=0.0,
            success=False,
            error="output_dir is required when draw_boxes=True or save_json=True",
        )

    try:
        results = reader.readtext(
            str(image_path),
            allowlist=allowlist,
            blocklist=blocklist,
            paragraph=paragraph,
            detail=1 if detail else 0,
            batch_size=batch_size,
            contrast_ths=contrast_ths,
            adjust_contrast=adjust_contrast,
            width_ths=width_ths,
            height_ths=height_ths,
        )

        annotated_path = None
        json_path = None

        if detail:
            # Results format: [(bbox, text, confidence), ...]
            boxes = []
            texts = []
            confidences = []

            for bbox, text, confidence in results:
                if confidence >= min_confidence:
                    # Convert bbox to list of lists for JSON serialization
                    bbox_serializable = [[float(p[0]), float(p[1])] for p in bbox]
                    boxes.append({
                        "bbox": bbox_serializable,
                        "text": text,
                        "confidence": float(confidence),
                    })
                    texts.append(text)
                    confidences.append(confidence)

            full_text = " ".join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            # Save outputs if requested
            if (draw_boxes or save_json) and boxes:
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)

                # Save annotated image if requested
                if draw_boxes:
                    annotated_path = output_dir / f"{image_path.stem}_annotated.png"
                    draw_bounding_boxes(
                        image_path=image_path,
                        boxes=boxes,
                        output_path=annotated_path,
                        box_color=box_color,
                        font_size=font_size,
                    )

                # Save JSON if requested
                if save_json:
                    json_path = output_dir / f"{image_path.stem}_boxes.json"
                    save_boxes_json(
                        boxes=boxes,
                        output_path=json_path,
                        image_path=image_path,
                        additional_metadata={
                            "min_confidence": min_confidence,
                            "languages": getattr(reader, "lang_char", []),
                            "full_text": full_text,
                            "avg_confidence": avg_confidence,
                        },
                    )
        else:
            # Results format: [text, ...]
            full_text = " ".join(results)
            boxes = []
            avg_confidence = 1.0  # No confidence info in non-detail mode

        return OCRResult(
            file_path=image_path,
            text=full_text,
            boxes=boxes,
            confidence_avg=avg_confidence,
            success=True,
            annotated_image_path=annotated_path,
            boxes_json_path=json_path,
        )

    except Exception as e:
        return OCRResult(
            file_path=image_path,
            text="",
            boxes=[],
            confidence_avg=0.0,
            success=False,
            error=str(e),
        )


def ocr_images(
    image_paths: list[str | Path],
    languages: list[str] = ["en"],
    gpu: bool = True,
    allowlist: Optional[str] = None,
    blocklist: Optional[str] = None,
    min_confidence: float = 0.0,
    paragraph: bool = False,
    batch_size: int = 1,
    contrast_ths: float = 0.1,
    width_ths: float = 0.5,
    height_ths: float = 0.5,
    draw_boxes: bool = False,
    save_json: bool = False,
    output_dir: Optional[str | Path] = None,
    box_color: tuple[int, int, int] = (255, 0, 0),
    font_size: int = 12,
    on_progress: Optional[callable] = None,
) -> list[OCRResult]:
    """
    Perform OCR on multiple images.

    This is the main entry point for batch OCR processing.

    Parameters
    ----------
    image_paths : list[str | Path]
        List of paths to image files.
    languages : list[str], default ["en"]
        List of language codes to enable.
    gpu : bool, default True
        Whether to use GPU acceleration.
    allowlist : str | None, default None
        Characters to allow (whitelist).
    blocklist : str | None, default None
        Characters to block.
    min_confidence : float, default 0.0
        Minimum confidence threshold (0.0-1.0).
    paragraph : bool, default False
        If True, merge text into paragraphs.
    batch_size : int, default 1
        Batch size for processing.
    contrast_ths : float, default 0.1
        Contrast threshold for reprocessing.
    width_ths : float, default 0.5
        Maximum horizontal distance to merge boxes.
    height_ths : float, default 0.5
        Maximum difference in box height for merging.
    draw_boxes : bool, default False
        If True, save annotated images with bounding boxes.
    save_json : bool, default False
        If True, save OCR results (text and bounding boxes) to JSON files.
    output_dir : str | Path | None, default None
        Directory to save outputs. Required if draw_boxes=True or save_json=True.
    box_color : tuple[int, int, int], default (255, 0, 0)
        RGB color for bounding boxes.
    font_size : int, default 12
        Font size for confidence labels.
    on_progress : callable | None, default None
        Optional callback function(current, total, image_path) for progress.

    Returns
    -------
    list[OCRResult]
        List of OCR results, one per image.

    Examples
    --------
    >>> from src.utils.ocr import ocr_images
    >>> results = ocr_images(
    ...     image_paths=["image1.png", "image2.png"],
    ...     languages=["en"],
    ...     min_confidence=0.5,
    ...     draw_boxes=True,
    ...     output_dir="output/ocr",
    ... )
    >>> for result in results:
    ...     print(f"{result.file_path.name}: {result.text[:50]}...")
    ...     if result.annotated_image_path:
    ...         print(f"  Annotated: {result.annotated_image_path}")
    """
    if (draw_boxes or save_json) and output_dir is None:
        raise ValueError("output_dir is required when draw_boxes=True or save_json=True")

    reader = _get_reader(languages=languages, gpu=gpu)
    results = []
    total = len(image_paths)

    for i, image_path in enumerate(image_paths):
        if on_progress:
            on_progress(i + 1, total, Path(image_path))

        result = ocr_single_image(
            image_path=image_path,
            reader=reader,
            allowlist=allowlist,
            blocklist=blocklist,
            min_confidence=min_confidence,
            paragraph=paragraph,
            batch_size=batch_size,
            contrast_ths=contrast_ths,
            width_ths=width_ths,
            height_ths=height_ths,
            draw_boxes=draw_boxes,
            save_json=save_json,
            output_dir=output_dir,
            box_color=box_color,
            font_size=font_size,
        )
        results.append(result)

    return results


def extract_text_only(
    image_paths: list[str | Path],
    languages: list[str] = ["en"],
    gpu: bool = True,
    min_confidence: float = 0.0,
) -> dict[str, str]:
    """
    Simple helper to extract just the text from images.

    Parameters
    ----------
    image_paths : list[str | Path]
        List of paths to image files.
    languages : list[str], default ["en"]
        List of language codes.
    gpu : bool, default True
        Whether to use GPU.
    min_confidence : float, default 0.0
        Minimum confidence threshold.

    Returns
    -------
    dict[str, str]
        Dictionary mapping filename to extracted text.
    """
    results = ocr_images(
        image_paths=image_paths,
        languages=languages,
        gpu=gpu,
        min_confidence=min_confidence,
    )

    return {
        result.file_path.name: result.text
        for result in results
        if result.success
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ocr.py <image_path> [--output-dir <dir>] [--draw-boxes] [--save-json]")
        sys.exit(1)

    # Parse args
    image_paths = []
    output_dir = None
    draw_boxes = False
    save_json = False

    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--output-dir" and i + 1 < len(sys.argv):
            output_dir = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--draw-boxes":
            draw_boxes = True
            i += 1
        elif sys.argv[i] == "--save-json":
            save_json = True
            i += 1
        else:
            image_paths.append(sys.argv[i])
            i += 1

    if not image_paths:
        print("Error: No image paths provided")
        sys.exit(1)

    if (draw_boxes or save_json) and not output_dir:
        print("Error: --output-dir is required when using --draw-boxes or --save-json")
        sys.exit(1)

    def progress_callback(current, total, path):
        print(f"[{current}/{total}] Processing: {path.name}")

    results = ocr_images(
        image_paths=image_paths,
        languages=["en"],
        gpu=True,
        min_confidence=0.3,
        draw_boxes=draw_boxes,
        save_json=save_json,
        output_dir=output_dir,
        on_progress=progress_callback,
    )

    for result in results:
        print(f"\n{result.file_path.name}:")
        if result.success:
            print(f"  Text: {result.text[:200]}{'...' if len(result.text) > 200 else ''}")
            print(f"  Confidence: {result.confidence_avg:.2f}")
            print(f"  Boxes: {len(result.boxes)}")
            if result.annotated_image_path:
                print(f"  Annotated image: {result.annotated_image_path}")
            if result.boxes_json_path:
                print(f"  Boxes JSON: {result.boxes_json_path}")
        else:
            print(f"  Error: {result.error}")
