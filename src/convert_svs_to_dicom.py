"""
Convert SVS whole slide images to DICOM format.

Uses wsidicomizer with TiffSlideSource to convert Aperio SVS files
to DICOM WSI format. Output files are organized into folders by image type:
  - label/
  - overview/
  - thumbnail/
  - volume/
"""

import shutil
import tempfile
from pathlib import Path
from typing import Optional

import pydicom
from wsidicomizer import WsiDicomizer
from wsidicomizer.sources import TiffSlideSource


def _get_image_type_folder(dicom_path: Path) -> str:
    """
    Determine the folder name based on DICOM ImageType attribute.

    Returns one of: 'label', 'overview', 'thumbnail', 'volume', or 'unknown'.
    """
    ds = pydicom.dcmread(dicom_path, stop_before_pixels=True)
    image_type = getattr(ds, "ImageType", [])

    for img_type in image_type:
        if img_type in ("VOLUME", "LABEL", "OVERVIEW", "THUMBNAIL"):
            return img_type.lower()

    return "unknown"


def _organize_by_type(dicom_files: list[Path], output_dir: Path) -> dict[str, list[Path]]:
    """
    Move DICOM files into subfolders based on their image type.

    Returns dict mapping folder name to list of files in that folder.
    """
    organized: dict[str, list[Path]] = {}

    for dcm_file in dicom_files:
        folder_name = _get_image_type_folder(dcm_file)
        target_dir = output_dir / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)

        target_path = target_dir / dcm_file.name
        shutil.move(str(dcm_file), str(target_path))

        if folder_name not in organized:
            organized[folder_name] = []
        organized[folder_name].append(target_path)

    return organized


def convert_single_svs(
    svs_path: str | Path,
    output_dir: str | Path,
    include_label: bool = True,
    include_overview: bool = True,
    include_thumbnail: bool = True,
    include_levels: Optional[list[int]] = None,
    tile_size: int = 512,
    workers: Optional[int] = None,
) -> dict[str, list[Path]]:
    """
    Convert a single SVS file to DICOM format.

    Files are organized into subfolders by image type:
      output_dir/
        label/
        overview/
        thumbnail/
        volume/

    Parameters
    ----------
    svs_path : str | Path
        Path to the input SVS file.
    output_dir : str | Path
        Directory to save the output DICOM files.
    include_label : bool, default True
        Include label image in output.
    include_overview : bool, default True
        Include overview/macro image in output.
    include_thumbnail : bool, default True
        Include thumbnail image in output.
    include_levels : list[int] | None, default None
        Pyramid levels to include. None includes all levels.
        Negative indices work from highest level (e.g., [-1] = smallest).
    tile_size : int, default 512
        Tile size for DICOM output.
    workers : int | None, default None
        Number of worker threads. None uses default.

    Returns
    -------
    dict[str, list[Path]]
        Dictionary mapping image type folder name to list of DICOM files.
        Keys are: 'label', 'overview', 'thumbnail', 'volume'.
    """
    svs_path = Path(svs_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not svs_path.exists():
        raise FileNotFoundError(f"SVS file not found: {svs_path}")

    if not svs_path.suffix.lower() == ".svs":
        raise ValueError(f"Expected .svs file, got: {svs_path.suffix}")

    # Convert to a temp directory first, then organize
    with tempfile.TemporaryDirectory() as tmpdir:
        created_files = WsiDicomizer.convert(
            filepath=svs_path,
            output_path=tmpdir,
            tile_size=tile_size,
            include_label=include_label,
            include_overview=include_overview,
            include_thumbnail=include_thumbnail,
            include_levels=include_levels,
            workers=workers,
            preferred_source=TiffSlideSource,
        )

        # Organize files into type-based folders
        organized = _organize_by_type(
            [Path(f) for f in created_files],
            output_dir,
        )

    return organized


def get_svs_info(svs_path: str | Path) -> dict:
    """
    Get information about an SVS file without converting.

    Parameters
    ----------
    svs_path : str | Path
        Path to the SVS file.

    Returns
    -------
    dict
        Dictionary containing SVS metadata:
        - dimensions: (width, height) of base level
        - level_count: number of pyramid levels
        - level_dimensions: list of (width, height) for each level
        - associated_images: list of associated image names
        - mpp: microns per pixel (if available)
    """
    from tiffslide import TiffSlide

    svs_path = Path(svs_path)
    slide = TiffSlide(str(svs_path))

    info = {
        "path": str(svs_path),
        "dimensions": slide.dimensions,
        "level_count": slide.level_count,
        "level_dimensions": list(slide.level_dimensions),
        "associated_images": list(slide.associated_images.keys()),
        "mpp_x": slide.properties.get("tiffslide.mpp-x"),
        "mpp_y": slide.properties.get("tiffslide.mpp-y"),
        "objective_power": slide.properties.get("tiffslide.objective-power"),
        "vendor": slide.properties.get("tiffslide.vendor"),
    }

    slide.close()
    return info


def convert_svs_batch(
    svs_paths: list[str | Path],
    output_dir: str | Path,
    include_label: bool = True,
    include_overview: bool = True,
    include_thumbnail: bool = True,
    include_levels: Optional[list[int]] = None,
    tile_size: int = 512,
    workers: Optional[int] = None,
    on_progress: Optional[callable] = None,
) -> dict[str, dict[str, list[Path]]]:
    """
    Convert multiple SVS files to DICOM format.

    Parameters
    ----------
    svs_paths : list[str | Path]
        List of paths to input SVS files.
    output_dir : str | Path
        Base directory to save output DICOM files.
        Each SVS will have its own subdirectory with type-based subfolders.
    include_label : bool, default True
        Include label image in output.
    include_overview : bool, default True
        Include overview/macro image in output.
    include_thumbnail : bool, default True
        Include thumbnail image in output.
    include_levels : list[int] | None, default None
        Pyramid levels to include. None includes all levels.
    tile_size : int, default 512
        Tile size for DICOM output.
    workers : int | None, default None
        Number of worker threads. None uses default.
    on_progress : callable | None, default None
        Optional callback function(current, total, svs_path) for progress.

    Returns
    -------
    dict[str, dict[str, list[Path]]]
        Nested dictionary: SVS filename -> image type -> list of DICOM files.
    """
    output_dir = Path(output_dir)
    results = {}
    total = len(svs_paths)

    for i, svs_path in enumerate(svs_paths):
        svs_path = Path(svs_path)

        if on_progress:
            on_progress(i + 1, total, svs_path)

        # Create subdirectory for each SVS file
        svs_output_dir = output_dir / svs_path.stem

        try:
            organized = convert_single_svs(
                svs_path=svs_path,
                output_dir=svs_output_dir,
                include_label=include_label,
                include_overview=include_overview,
                include_thumbnail=include_thumbnail,
                include_levels=include_levels,
                tile_size=tile_size,
                workers=workers,
            )
            results[svs_path.name] = organized
        except Exception as e:
            print(f"Error converting {svs_path}: {e}")
            results[svs_path.name] = {}

    return results


def convert_svs_to_dicom(
    svs_paths: list[str | Path],
    output_dir: str | Path,
    **kwargs,
) -> dict[str, dict[str, list[Path]]]:
    """
    High-level function to convert SVS files to DICOM.

    This is the main entry point for converting SVS files to DICOM format.
    Files are organized into subfolders by image type (label, overview,
    thumbnail, volume).

    Parameters
    ----------
    svs_paths : list[str | Path]
        List of paths to SVS files to convert.
    output_dir : str | Path
        Directory to save output DICOM files.
    **kwargs
        Additional arguments passed to convert_svs_batch:
        - include_label: bool = True
        - include_overview: bool = True
        - include_thumbnail: bool = True
        - include_levels: list[int] | None = None
        - tile_size: int = 512
        - workers: int | None = None
        - on_progress: callable | None = None

    Returns
    -------
    dict[str, dict[str, list[Path]]]
        Nested dictionary: SVS filename -> image type -> list of DICOM files.

    Examples
    --------
    >>> from src.convert_svs_to_dicom import convert_svs_to_dicom
    >>> results = convert_svs_to_dicom(
    ...     svs_paths=["data/sample.svs"],
    ...     output_dir="data/dicom_output",
    ... )
    >>> # Access label files
    >>> label_files = results["sample.svs"]["label"]
    """
    return convert_svs_batch(svs_paths, output_dir, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python convert_svs_to_dicom.py <svs_path> <output_dir>")
        sys.exit(1)

    svs_path = sys.argv[1]
    output_dir = sys.argv[2]

    def progress_callback(current, total, path):
        print(f"[{current}/{total}] Converting: {path.name}")

    results = convert_svs_to_dicom(
        svs_paths=[svs_path],
        output_dir=output_dir,
        include_label=True,
        include_overview=True,
        include_thumbnail=True,
        on_progress=progress_callback,
    )

    for svs_name, organized in results.items():
        print(f"\n{svs_name}:")
        for folder_name, files in organized.items():
            print(f"  {folder_name}/")
            for dcm_file in files:
                print(f"    - {dcm_file.name}")
