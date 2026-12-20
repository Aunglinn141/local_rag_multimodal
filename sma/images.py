"""Decode display-oriented still images for the workbench and media library."""

from PIL import Image, ImageOps, UnidentifiedImageError


def read_still(source, max_edge=960):
    try:
        with Image.open(source) as original:
            if original.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("请选择 JPEG、PNG 或 WebP 图片")
            if original.width * original.height > 32_000_000:
                raise ValueError("图片超过 3200 万像素")
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("图片损坏或格式不受支持") from exc
