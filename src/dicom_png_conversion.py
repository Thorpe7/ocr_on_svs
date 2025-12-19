"""
DICOM to PNG and PNG to DICOM conversion utilities.

Provides functions for converting DICOM images to PNG for editing/OCR,
and converting modified PNGs back to DICOM format while preserving metadata.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pydicom
from pydicom.pixels import pixel_array as get_pixel_array
from PIL import Image


@dataclass
class ConversionResult:
    """Result from a conversion operation."""

    source_path: Path
    output_path: Path
    success: bool
    error: Optional[str] = None


def _normalize_pixel_array(pixel_array: np.ndarray, ds: pydicom.Dataset) -> np.ndarray:
    """
    Normalize pixel array for display, applying windowing if available.

    Parameters
    ----------
    pixel_array : np.ndarray
        Raw pixel data from DICOM.
    ds : pydicom.Dataset
        DICOM dataset containing metadata.

    Returns
    -------
    np.ndarray
        Normalized pixel array (uint8, 0-255 range).
    """
    arr = pixel_array.astype(float)

    # Apply rescale slope/intercept if present
    if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
        arr = arr * ds.RescaleSlope + ds.RescaleIntercept

    # Apply window center/width if present
    if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
        center = ds.WindowCenter
        width = ds.WindowWidth
        if hasattr(center, "__iter__"):
            center = center[0]
        if hasattr(width, "__iter__"):
            width = width[0]

        lower = center - width / 2
        upper = center + width / 2
        arr = np.clip(arr, lower, upper)

    # Normalize to 0-255
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min) * 255
    else:
        arr = np.zeros_like(arr)

    return arr.astype(np.uint8)


def dicom_to_png(
    dicom_path: str | Path,
    output_path: Optional[str | Path] = None,
    normalize: bool = True,
) -> ConversionResult:
    """
    Convert a DICOM file to PNG format.

    Parameters
    ----------
    dicom_path : str | Path
        Path to the input DICOM file.
    output_path : str | Path | None, default None
        Path for output PNG. If None, uses same name with .png extension.
    normalize : bool, default True
        Whether to normalize pixel values for display.

    Returns
    -------
    ConversionResult
        Result containing source path, output path, and success status.
    """
    dicom_path = Path(dicom_path)

    if output_path is None:
        output_path = dicom_path.with_suffix(".png")
    else:
        output_path = Path(output_path)
        # If output_path is a directory, create filename from input
        if output_path.is_dir() or (not output_path.suffix and not output_path.exists()):
            output_path.mkdir(parents=True, exist_ok=True)
            output_path = output_path / f"{dicom_path.stem}.png"

    if not dicom_path.exists():
        return ConversionResult(
            source_path=dicom_path,
            output_path=output_path,
            success=False,
            error=f"DICOM file not found: {dicom_path}",
        )

    try:
        ds = pydicom.dcmread(dicom_path)

        if not hasattr(ds, "PixelData"):
            return ConversionResult(
                source_path=dicom_path,
                output_path=output_path,
                success=False,
                error="DICOM file has no pixel data",
            )

        # Use pydicom.pixels.pixel_array which handles decompression automatically
        # and works even when other libraries (like wsidicomizer) modify pydicom internals
        pixel_array = get_pixel_array(ds)

        # Handle different image types
        if len(pixel_array.shape) == 2:
            # Grayscale
            if normalize:
                pixel_array = _normalize_pixel_array(pixel_array, ds)
            img = Image.fromarray(pixel_array)

        elif len(pixel_array.shape) == 3:
            # Could be RGB or multi-frame grayscale
            if pixel_array.shape[2] == 3:
                # RGB image
                img = Image.fromarray(pixel_array)
            else:
                # Multi-frame grayscale - take first frame
                frame = pixel_array[0]
                if normalize:
                    frame = _normalize_pixel_array(frame, ds)
                img = Image.fromarray(frame)

        elif len(pixel_array.shape) == 4:
            # Multi-frame RGB (frames, height, width, channels)
            frame = pixel_array[0]
            img = Image.fromarray(frame)

        else:
            return ConversionResult(
                source_path=dicom_path,
                output_path=output_path,
                success=False,
                error=f"Unsupported pixel array shape: {pixel_array.shape}",
            )

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        img.save(output_path)

        return ConversionResult(
            source_path=dicom_path,
            output_path=output_path,
            success=True,
        )

    except Exception as e:
        return ConversionResult(
            source_path=dicom_path,
            output_path=output_path,
            success=False,
            error=str(e),
        )


def png_to_dicom(
    png_path: str | Path,
    reference_dicom_path: str | Path,
    output_path: Optional[str | Path] = None,
    copy_all_metadata: bool = True,
) -> ConversionResult:
    """
    Convert a PNG file back to DICOM format, using a reference DICOM for metadata.

    Parameters
    ----------
    png_path : str | Path
        Path to the input PNG file.
    reference_dicom_path : str | Path
        Path to reference DICOM file to copy metadata from.
    output_path : str | Path | None, default None
        Path for output DICOM. If None, uses same name with .dcm extension.
    copy_all_metadata : bool, default True
        If True, copy all metadata from reference. If False, only copy essential.

    Returns
    -------
    ConversionResult
        Result containing source path, output path, and success status.
    """
    png_path = Path(png_path)
    reference_dicom_path = Path(reference_dicom_path)

    if output_path is None:
        output_path = png_path.with_suffix(".dcm")
    else:
        output_path = Path(output_path)

    if not png_path.exists():
        return ConversionResult(
            source_path=png_path,
            output_path=output_path,
            success=False,
            error=f"PNG file not found: {png_path}",
        )

    if not reference_dicom_path.exists():
        return ConversionResult(
            source_path=png_path,
            output_path=output_path,
            success=False,
            error=f"Reference DICOM not found: {reference_dicom_path}",
        )

    try:
        # Load reference DICOM
        ds = pydicom.dcmread(reference_dicom_path)

        # Load PNG image
        img = Image.open(png_path)
        pixel_array = np.array(img)

        # Update pixel data
        if len(pixel_array.shape) == 2:
            # Grayscale
            ds.Rows, ds.Columns = pixel_array.shape
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated = 8
            ds.BitsStored = 8
            ds.HighBit = 7
            ds.PixelRepresentation = 0
            ds.PixelData = pixel_array.tobytes()

        elif len(pixel_array.shape) == 3 and pixel_array.shape[2] == 3:
            # RGB
            ds.Rows, ds.Columns = pixel_array.shape[:2]
            ds.SamplesPerPixel = 3
            ds.PhotometricInterpretation = "RGB"
            ds.BitsAllocated = 8
            ds.BitsStored = 8
            ds.HighBit = 7
            ds.PixelRepresentation = 0
            ds.PlanarConfiguration = 0
            ds.PixelData = pixel_array.tobytes()

        elif len(pixel_array.shape) == 3 and pixel_array.shape[2] == 4:
            # RGBA - convert to RGB
            pixel_array = pixel_array[:, :, :3]
            ds.Rows, ds.Columns = pixel_array.shape[:2]
            ds.SamplesPerPixel = 3
            ds.PhotometricInterpretation = "RGB"
            ds.BitsAllocated = 8
            ds.BitsStored = 8
            ds.HighBit = 7
            ds.PixelRepresentation = 0
            ds.PlanarConfiguration = 0
            ds.PixelData = pixel_array.tobytes()

        else:
            return ConversionResult(
                source_path=png_path,
                output_path=output_path,
                success=False,
                error=f"Unsupported image shape: {pixel_array.shape}",
            )

        # Remove compression-related attributes if present
        if "NumberOfFrames" in ds:
            del ds.NumberOfFrames

        # Set transfer syntax to uncompressed
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        ds.save_as(output_path)

        return ConversionResult(
            source_path=png_path,
            output_path=output_path,
            success=True,
        )

    except Exception as e:
        return ConversionResult(
            source_path=png_path,
            output_path=output_path,
            success=False,
            error=str(e),
        )


def batch_dicom_to_png(
    dicom_paths: list[str | Path],
    output_dir: Optional[str | Path] = None,
    normalize: bool = True,
    on_progress: Optional[callable] = None,
) -> list[ConversionResult]:
    """
    Convert multiple DICOM files to PNG format.

    Parameters
    ----------
    dicom_paths : list[str | Path]
        List of paths to DICOM files.
    output_dir : str | Path | None, default None
        Output directory. If None, PNGs are saved alongside DICOMs.
    normalize : bool, default True
        Whether to normalize pixel values.
    on_progress : callable | None, default None
        Optional callback function(current, total, path) for progress.

    Returns
    -------
    list[ConversionResult]
        List of conversion results.
    """
    results = []
    total = len(dicom_paths)

    for i, dicom_path in enumerate(dicom_paths):
        dicom_path = Path(dicom_path)

        if on_progress:
            on_progress(i + 1, total, dicom_path)

        if output_dir:
            output_path = Path(output_dir) / f"{dicom_path.stem}.png"
        else:
            output_path = None

        result = dicom_to_png(
            dicom_path=dicom_path,
            output_path=output_path,
            normalize=normalize,
        )
        results.append(result)

    return results


def batch_png_to_dicom(
    png_dicom_pairs: list[tuple[str | Path, str | Path]],
    output_dir: Optional[str | Path] = None,
    on_progress: Optional[callable] = None,
) -> list[ConversionResult]:
    """
    Convert multiple PNG files back to DICOM format.

    Parameters
    ----------
    png_dicom_pairs : list[tuple[str | Path, str | Path]]
        List of (png_path, reference_dicom_path) tuples.
    output_dir : str | Path | None, default None
        Output directory. If None, DICOMs are saved alongside PNGs.
    on_progress : callable | None, default None
        Optional callback function(current, total, path) for progress.

    Returns
    -------
    list[ConversionResult]
        List of conversion results.
    """
    results = []
    total = len(png_dicom_pairs)

    for i, (png_path, reference_dicom_path) in enumerate(png_dicom_pairs):
        png_path = Path(png_path)

        if on_progress:
            on_progress(i + 1, total, png_path)

        if output_dir:
            output_path = Path(output_dir) / f"{png_path.stem}.dcm"
        else:
            output_path = None

        result = png_to_dicom(
            png_path=png_path,
            reference_dicom_path=reference_dicom_path,
            output_path=output_path,
        )
        results.append(result)

    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage:")
        print("  To convert DICOM to PNG:")
        print("    python dicom_png_conversion.py to_png <dicom_path> [output_path]")
        print("  To convert PNG to DICOM:")
        print("    python dicom_png_conversion.py to_dicom <png_path> <reference_dicom>")
        sys.exit(1)

    mode = sys.argv[1]

    if mode == "to_png":
        dicom_path = sys.argv[2]
        output_path = sys.argv[3] if len(sys.argv) > 3 else None

        result = dicom_to_png(dicom_path, output_path)
        if result.success:
            print(f"Converted: {result.source_path} -> {result.output_path}")
        else:
            print(f"Error: {result.error}")

    elif mode == "to_dicom":
        if len(sys.argv) < 4:
            print("Error: to_dicom requires <png_path> and <reference_dicom>")
            sys.exit(1)

        png_path = sys.argv[2]
        reference_dicom = sys.argv[3]
        output_path = sys.argv[4] if len(sys.argv) > 4 else None

        result = png_to_dicom(png_path, reference_dicom, output_path)
        if result.success:
            print(f"Converted: {result.source_path} -> {result.output_path}")
        else:
            print(f"Error: {result.error}")

    else:
        print(f"Unknown mode: {mode}")
        print("Use 'to_png' or 'to_dicom'")
        sys.exit(1)
