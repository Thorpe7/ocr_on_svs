"""
Label image redaction with PHI detection.

Integrates OCR text extraction with PHI detection to identify and redact
Protected Health Information from medical label images.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw

from .utils.phi_detector import PHIDetector, PHIEntity, PHIDetectionResult


@dataclass
class OCRBox:
    """
    A single OCR-detected text region with bounding box.

    Attributes
    ----------
    bbox : list[list[float]]
        Bounding box as 4 corner points: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    text : str
        Extracted text from this region.
    confidence : float
        OCR confidence score (0.0-1.0).
    """

    bbox: list[list[float]]
    text: str
    confidence: float

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "bbox": self.bbox,
            "text": self.text,
            "confidence": self.confidence,
        }


@dataclass
class PHIOCRBox(OCRBox):
    """
    OCR box extended with PHI detection information.

    Attributes
    ----------
    bbox : list[list[float]]
        Bounding box as 4 corner points.
    text : str
        Extracted text from this region.
    confidence : float
        OCR confidence score.
    is_phi : bool
        Whether this box contains PHI.
    phi_entity_type : str | None
        Type of PHI entity if detected (NAME, DATE, etc.).
    phi_confidence : float | None
        PHI detection confidence score.
    """

    is_phi: bool = False
    phi_entity_type: Optional[str] = None
    phi_confidence: Optional[float] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        base = super().to_dict()
        base.update({
            "is_phi": self.is_phi,
            "phi_entity_type": self.phi_entity_type,
            "phi_confidence": self.phi_confidence,
        })
        return base


@dataclass
class PHIRedactionResult:
    """
    Result from PHI detection and redaction workflow.

    Attributes
    ----------
    phi_boxes : list[PHIOCRBox]
        OCR boxes that contain PHI (for redaction).
    all_boxes : list[PHIOCRBox]
        All OCR boxes with PHI annotations (debug mode only).
    phi_texts : list[str]
        List of detected PHI text strings.
    phi_entity_types : list[str]
        Unique PHI entity types found.
    original_text : str
        Full concatenated OCR text.
    redacted_image_path : Path | None
        Path to redacted image if saved.
    success : bool
        Whether the operation succeeded.
    error : str | None
        Error message if failed.
    """

    phi_boxes: list[PHIOCRBox]
    all_boxes: list[PHIOCRBox] = field(default_factory=list)
    phi_texts: list[str] = field(default_factory=list)
    phi_entity_types: list[str] = field(default_factory=list)
    original_text: str = ""
    redacted_image_path: Optional[Path] = None
    success: bool = True
    error: Optional[str] = None

    @property
    def has_phi(self) -> bool:
        """Check if any PHI was detected."""
        return len(self.phi_boxes) > 0

    @property
    def phi_count(self) -> int:
        """Get count of PHI boxes."""
        return len(self.phi_boxes)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "phi_boxes": [b.to_dict() for b in self.phi_boxes],
            "all_boxes": [b.to_dict() for b in self.all_boxes],
            "phi_texts": self.phi_texts,
            "phi_entity_types": self.phi_entity_types,
            "original_text": self.original_text,
            "redacted_image_path": str(self.redacted_image_path) if self.redacted_image_path else None,
            "has_phi": self.has_phi,
            "phi_count": self.phi_count,
            "success": self.success,
            "error": self.error,
        }


class LabelRedactor:
    """
    Redactor for medical label images using OCR and PHI detection.

    Workflow:
    1. Accept OCR results (text + bounding boxes)
    2. Run PHI detection on extracted text
    3. Map PHI entities back to OCR bounding boxes
    4. Return PHI boxes for redaction
    5. Optionally draw black boxes over PHI regions

    Parameters
    ----------
    phi_detector : PHIDetector | None, default None
        Pre-configured PHI detector. If None, creates default detector.
    allowlist : set[str] | None, default None
        Terms to never classify as PHI (passed to detector if creating new).
    denylist : set[str] | None, default None
        Terms to always classify as PHI (passed to detector if creating new).
    min_confidence : float, default 0.5
        Minimum PHI detection confidence threshold.
    device : str | None, default None
        Device for PHI model ("cpu", "cuda", etc.).

    Examples
    --------
    >>> redactor = LabelRedactor(allowlist={"Moffitt Cancer Center"})
    >>> ocr_boxes = [
    ...     {"bbox": [[0,0], [100,0], [100,20], [0,20]], "text": "John Smith", "confidence": 0.95},
    ...     {"bbox": [[0,25], [100,25], [100,45], [0,45]], "text": "DOB: 01/15/1980", "confidence": 0.92},
    ... ]
    >>> result = redactor.detect_phi_in_boxes(ocr_boxes)
    >>> print(result.phi_texts)
    ['John Smith', '01/15/1980']
    """

    def __init__(
        self,
        phi_detector: Optional[PHIDetector] = None,
        allowlist: Optional[set[str]] = None,
        denylist: Optional[set[str]] = None,
        min_confidence: float = 0.5,
        device: Optional[str] = None,
    ):
        if phi_detector is not None:
            self.phi_detector = phi_detector
        else:
            self.phi_detector = PHIDetector(
                allowlist=allowlist,
                denylist=denylist,
                min_confidence=min_confidence,
                device=device,
            )

    def detect_phi_in_boxes(
        self,
        ocr_boxes: list[dict],
        debug: bool = False,
    ) -> PHIRedactionResult:
        """
        Detect PHI in OCR bounding boxes.

        Parameters
        ----------
        ocr_boxes : list[dict]
            List of OCR box dictionaries with 'bbox', 'text', 'confidence' keys.
            This is the format returned by the OCR module.
        debug : bool, default False
            If True, include all boxes with PHI annotations in result.
            If False, only return PHI boxes.

        Returns
        -------
        PHIRedactionResult
            Result containing PHI boxes and optionally all annotated boxes.
        """
        if not ocr_boxes:
            return PHIRedactionResult(
                phi_boxes=[],
                all_boxes=[] if debug else [],
                success=True,
            )

        try:
            phi_boxes = []
            all_boxes = []

            for box_data in ocr_boxes:
                bbox = box_data["bbox"]
                text = box_data["text"]
                confidence = box_data["confidence"]

                # Run PHI detection on this box's text
                phi_result = self.phi_detector.detect(text)

                if phi_result.success and phi_result.has_phi:
                    # This box contains PHI
                    # Use the first entity's type (or combine if multiple)
                    entity_types = phi_result.entity_types_found
                    entity_type = entity_types[0] if len(entity_types) == 1 else ",".join(entity_types)

                    # Average confidence of PHI entities
                    avg_phi_conf = (
                        sum(e.confidence for e in phi_result.entities) /
                        len(phi_result.entities)
                    )

                    phi_box = PHIOCRBox(
                        bbox=bbox,
                        text=text,
                        confidence=confidence,
                        is_phi=True,
                        phi_entity_type=entity_type,
                        phi_confidence=avg_phi_conf,
                    )
                    phi_boxes.append(phi_box)

                    if debug:
                        all_boxes.append(phi_box)
                else:
                    # Not PHI or detection failed
                    if debug:
                        non_phi_box = PHIOCRBox(
                            bbox=bbox,
                            text=text,
                            confidence=confidence,
                            is_phi=False,
                            phi_entity_type=None,
                            phi_confidence=None,
                        )
                        all_boxes.append(non_phi_box)

            # Collect PHI texts and entity types
            phi_texts = [b.text for b in phi_boxes]
            phi_entity_types = list(set(
                b.phi_entity_type for b in phi_boxes
                if b.phi_entity_type
            ))

            # Build original text from all boxes
            original_text = " ".join(box["text"] for box in ocr_boxes)

            return PHIRedactionResult(
                phi_boxes=phi_boxes,
                all_boxes=all_boxes if debug else [],
                phi_texts=phi_texts,
                phi_entity_types=phi_entity_types,
                original_text=original_text,
                success=True,
            )

        except Exception as e:
            return PHIRedactionResult(
                phi_boxes=[],
                all_boxes=[],
                success=False,
                error=str(e),
            )

    def redact_image(
        self,
        image_path: str | Path,
        phi_boxes: list[PHIOCRBox],
        output_path: str | Path,
        fill_color: tuple[int, int, int] = (0, 0, 0),
    ) -> Path:
        """
        Draw black (or custom color) boxes over PHI regions in an image.

        Parameters
        ----------
        image_path : str | Path
            Path to the source image.
        phi_boxes : list[PHIOCRBox]
            List of PHI boxes to redact.
        output_path : str | Path
            Path to save the redacted image.
        fill_color : tuple[int, int, int], default (0, 0, 0)
            RGB color for redaction boxes (black by default).

        Returns
        -------
        Path
            Path to the saved redacted image.
        """
        image_path = Path(image_path)
        output_path = Path(output_path)

        # Load image
        img = Image.open(image_path)
        if img.mode != "RGB":
            img = img.convert("RGB")

        draw = ImageDraw.Draw(img)

        for box in phi_boxes:
            bbox = box.bbox
            # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            points = [(int(p[0]), int(p[1])) for p in bbox]

            # Draw filled polygon to redact
            draw.polygon(points, fill=fill_color, outline=fill_color)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        img.save(output_path)
        return output_path

    def process_image(
        self,
        image_path: str | Path,
        ocr_boxes: list[dict],
        output_path: str | Path,
        debug: bool = False,
        fill_color: tuple[int, int, int] = (0, 0, 0),
    ) -> PHIRedactionResult:
        """
        Full workflow: detect PHI and redact image.

        Parameters
        ----------
        image_path : str | Path
            Path to the source image.
        ocr_boxes : list[dict]
            List of OCR box dictionaries with 'bbox', 'text', 'confidence' keys.
        output_path : str | Path
            Path to save the redacted image.
        debug : bool, default False
            If True, include all boxes with PHI annotations in result.
        fill_color : tuple[int, int, int], default (0, 0, 0)
            RGB color for redaction boxes.

        Returns
        -------
        PHIRedactionResult
            Result containing PHI info and path to redacted image.
        """
        # Step 1: Detect PHI in boxes
        result = self.detect_phi_in_boxes(ocr_boxes, debug=debug)

        if not result.success:
            return result

        # Step 2: Redact image if PHI found
        if result.has_phi:
            try:
                redacted_path = self.redact_image(
                    image_path=image_path,
                    phi_boxes=result.phi_boxes,
                    output_path=output_path,
                    fill_color=fill_color,
                )
                result.redacted_image_path = redacted_path
            except Exception as e:
                result.success = False
                result.error = f"Failed to redact image: {e}"
        else:
            # No PHI found, copy original or skip
            result.redacted_image_path = None

        return result


# Module-level convenience functions

_default_redactor: Optional[LabelRedactor] = None


def get_redactor(
    allowlist: Optional[set[str]] = None,
    denylist: Optional[set[str]] = None,
    min_confidence: float = 0.5,
    device: Optional[str] = None,
    force_new: bool = False,
) -> LabelRedactor:
    """
    Get or create a LabelRedactor instance.

    Parameters
    ----------
    allowlist : set[str] | None, default None
        Terms to never classify as PHI.
    denylist : set[str] | None, default None
        Terms to always classify as PHI.
    min_confidence : float, default 0.5
        Minimum PHI detection confidence.
    device : str | None, default None
        Device for PHI model.
    force_new : bool, default False
        If True, always create a new instance.

    Returns
    -------
    LabelRedactor
        Configured redactor instance.
    """
    global _default_redactor

    # Check if we can use cached default
    use_default = (
        not force_new
        and allowlist is None
        and denylist is None
        and min_confidence == 0.5
    )

    if use_default:
        if _default_redactor is None:
            _default_redactor = LabelRedactor(device=device)
        return _default_redactor

    return LabelRedactor(
        allowlist=allowlist,
        denylist=denylist,
        min_confidence=min_confidence,
        device=device,
    )


def detect_phi_in_ocr_results(
    ocr_boxes: list[dict],
    allowlist: Optional[set[str]] = None,
    denylist: Optional[set[str]] = None,
    min_confidence: float = 0.5,
    debug: bool = False,
    device: Optional[str] = None,
) -> PHIRedactionResult:
    """
    Convenience function to detect PHI in OCR results.

    Parameters
    ----------
    ocr_boxes : list[dict]
        List of OCR box dictionaries with 'bbox', 'text', 'confidence' keys.
    allowlist : set[str] | None, default None
        Terms to never classify as PHI.
    denylist : set[str] | None, default None
        Terms to always classify as PHI.
    min_confidence : float, default 0.5
        Minimum PHI detection confidence.
    debug : bool, default False
        If True, include all boxes with PHI annotations.
    device : str | None, default None
        Device for PHI model.

    Returns
    -------
    PHIRedactionResult
        Detection result with PHI boxes.

    Examples
    --------
    >>> from src.ocr import ocr_single_image
    >>> ocr_result = ocr_single_image("label.png", reader)
    >>> phi_result = detect_phi_in_ocr_results(ocr_result.boxes)
    >>> print(phi_result.phi_texts)
    """
    redactor = get_redactor(
        allowlist=allowlist,
        denylist=denylist,
        min_confidence=min_confidence,
        device=device,
        force_new=bool(allowlist or denylist or min_confidence != 0.5),
    )

    return redactor.detect_phi_in_boxes(ocr_boxes, debug=debug)


def redact_label_image(
    image_path: str | Path,
    ocr_boxes: list[dict],
    output_path: str | Path,
    allowlist: Optional[set[str]] = None,
    denylist: Optional[set[str]] = None,
    min_confidence: float = 0.5,
    debug: bool = False,
    fill_color: tuple[int, int, int] = (0, 0, 0),
    device: Optional[str] = None,
) -> PHIRedactionResult:
    """
    Convenience function for full PHI detection and redaction workflow.

    Parameters
    ----------
    image_path : str | Path
        Path to the source image.
    ocr_boxes : list[dict]
        List of OCR box dictionaries with 'bbox', 'text', 'confidence' keys.
    output_path : str | Path
        Path to save the redacted image.
    allowlist : set[str] | None, default None
        Terms to never classify as PHI.
    denylist : set[str] | None, default None
        Terms to always classify as PHI.
    min_confidence : float, default 0.5
        Minimum PHI detection confidence.
    debug : bool, default False
        If True, include all boxes with PHI annotations in result.
    fill_color : tuple[int, int, int], default (0, 0, 0)
        RGB color for redaction boxes (black by default).
    device : str | None, default None
        Device for PHI model.

    Returns
    -------
    PHIRedactionResult
        Result containing PHI info and path to redacted image.

    Examples
    --------
    >>> from src.ocr import ocr_single_image, _get_reader
    >>> reader = _get_reader()
    >>> ocr_result = ocr_single_image("label.png", reader)
    >>> phi_result = redact_label_image(
    ...     image_path="label.png",
    ...     ocr_boxes=ocr_result.boxes,
    ...     output_path="label_redacted.png",
    ...     allowlist={"Moffitt Cancer Center"},
    ...     debug=True,
    ... )
    >>> print(f"Redacted {phi_result.phi_count} PHI regions")
    >>> print(f"Saved to: {phi_result.redacted_image_path}")
    """
    redactor = get_redactor(
        allowlist=allowlist,
        denylist=denylist,
        min_confidence=min_confidence,
        device=device,
        force_new=bool(allowlist or denylist or min_confidence != 0.5),
    )

    return redactor.process_image(
        image_path=image_path,
        ocr_boxes=ocr_boxes,
        output_path=output_path,
        debug=debug,
        fill_color=fill_color,
    )


if __name__ == "__main__":
    import json
    import sys

    # Simple CLI for testing
    if len(sys.argv) < 3:
        print("Usage: python redact_label_image.py <image_path> <ocr_json_path> [output_path]")
        print("       ocr_json_path should contain OCR boxes from the ocr module")
        sys.exit(1)

    image_path = sys.argv[1]
    ocr_json_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "redacted_output.png"

    # Load OCR boxes from JSON
    with open(ocr_json_path, "r") as f:
        ocr_data = json.load(f)

    ocr_boxes = ocr_data.get("boxes", [])

    print(f"Image: {image_path}")
    print(f"OCR boxes: {len(ocr_boxes)}")
    print("-" * 50)

    result = redact_label_image(
        image_path=image_path,
        ocr_boxes=ocr_boxes,
        output_path=output_path,
        debug=True,
    )

    if result.success:
        print(f"PHI detected: {result.has_phi}")
        print(f"PHI count: {result.phi_count}")
        print(f"PHI texts: {result.phi_texts}")
        print(f"PHI types: {result.phi_entity_types}")
        if result.redacted_image_path:
            print(f"Redacted image: {result.redacted_image_path}")

        if result.all_boxes:
            print("\nAll boxes (debug mode):")
            for box in result.all_boxes:
                phi_marker = "[PHI]" if box.is_phi else "[   ]"
                print(f"  {phi_marker} '{box.text}' - {box.phi_entity_type or 'N/A'}")
    else:
        print(f"Error: {result.error}")
