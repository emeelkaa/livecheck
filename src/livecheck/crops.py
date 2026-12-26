"""Square face crops, shared by dataset preparation and the service (Pillow only, so the service stays light)."""

from PIL import Image

from livecheck import config

Box = tuple[int, int, int, int]  # x, y, width, height in pixels


def crop_around_box(
    image: Image.Image,
    box: Box,
    scale: float = config.CROP_SCALE,
    size: int = config.CROP_SIZE,
) -> Image.Image:
    """Cut a square around the box (scale x its longer side), clipped to the image, resized to size x size."""
    x, y, w, h = box
    center_x, center_y = x + w / 2, y + h / 2
    half = max(w, h) * scale / 2
    left = max(0, int(center_x - half))
    top = max(0, int(center_y - half))
    right = min(image.width, int(center_x + half))
    bottom = min(image.height, int(center_y + half))
    return image.crop((left, top, right, bottom)).resize((size, size))
