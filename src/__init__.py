"""SVS to DICOM conversion and label redaction pipeline."""

from .convert_svs_to_dicom import (
    convert_svs_to_dicom,
    convert_single_svs,
    convert_svs_batch,
    get_svs_info,
)
from .dicom_png_conversion import (
    dicom_to_png,
    png_to_dicom,
    batch_dicom_to_png,
    batch_png_to_dicom,
    ConversionResult,
)
from .ocr import (
    ocr_images,
    ocr_single_image,
    extract_text_only,
    draw_bounding_boxes,
    save_boxes_json,
    OCRResult,
)
from .utils import (
    PHIDetector,
    PHIEntity,
    PHIDetectionResult,
    detect_phi,
    detect_phi_batch,
    get_detector,
    DEFAULT_MODEL,
    PHI_ENTITY_TYPES,
)
from .redact_label_image import (
    LabelRedactor,
    OCRBox,
    PHIOCRBox,
    PHIRedactionResult,
    redact_label_image,
    detect_phi_in_ocr_results,
    get_redactor,
)

__all__ = [
    # SVS conversion
    "convert_svs_to_dicom",
    "convert_single_svs",
    "convert_svs_batch",
    "get_svs_info",
    # DICOM/PNG conversion
    "dicom_to_png",
    "png_to_dicom",
    "batch_dicom_to_png",
    "batch_png_to_dicom",
    "ConversionResult",
    # OCR
    "ocr_images",
    "ocr_single_image",
    "extract_text_only",
    "draw_bounding_boxes",
    "save_boxes_json",
    "OCRResult",
    # PHI detection (low-level)
    "PHIDetector",
    "PHIEntity",
    "PHIDetectionResult",
    "detect_phi",
    "detect_phi_batch",
    "get_detector",
    "DEFAULT_MODEL",
    "PHI_ENTITY_TYPES",
    # Label redaction (high-level)
    "LabelRedactor",
    "OCRBox",
    "PHIOCRBox",
    "PHIRedactionResult",
    "redact_label_image",
    "detect_phi_in_ocr_results",
    "get_redactor",
]
