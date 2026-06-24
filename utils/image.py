from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def add_watermark(
    image_path: Path,
    text: str,
    output_path: Path,
    position: str = "top-left",
    font_size: int = 24,
) -> Path:
    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    padding = 16
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    if position == "top-left":
        x, y = padding, padding
    elif position == "top-right":
        x, y = img.width - text_w - padding, padding
    elif position == "bottom-left":
        x, y = padding, img.height - text_h - padding
    elif position == "bottom-right":
        x, y = img.width - text_w - padding, img.height - text_h - padding
    else:
        x, y = padding, padding

    draw.rectangle([x - 4, y - 4, x + text_w + 4, y + text_h + 4], fill=(0, 0, 0, 160))
    draw.text((x, y), text, font=font, fill=(255, 255, 255, 255))

    composite = Image.alpha_composite(img, overlay)
    composite = composite.convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composite.save(output_path)
    return output_path


def add_highlight_box(
    image_path: Path,
    box: tuple[int, int, int, int],
    output_path: Path,
    color: str = "red",
    width: int = 3,
) -> Path:
    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    draw.rectangle(box, outline=color, width=width)

    composite = Image.alpha_composite(img, overlay)
    composite = composite.convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composite.save(output_path)
    return output_path
