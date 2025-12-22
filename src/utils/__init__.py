"""
Utility modules for OCR processing pipeline.

This package provides utilities for:
- PHI (Protected Health Information) detection and redaction
"""

from .phi_detector import (
    # Classes
    PHIDetector,
    PHIEntity,
    PHIDetectionResult,
    # Convenience functions
    detect_phi,
    detect_phi_batch,
    get_detector,
    # Constants
    DEFAULT_MODEL,
    PHI_ENTITY_TYPES,
)

__all__ = [
    # Classes
    "PHIDetector",
    "PHIEntity",
    "PHIDetectionResult",
    # Convenience functions
    "detect_phi",
    "detect_phi_batch",
    "get_detector",
    # Constants
    "DEFAULT_MODEL",
    "PHI_ENTITY_TYPES",
]
