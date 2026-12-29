"""Generate an original synthetic catalog; no external photos are required."""
from pathlib import Path
from PIL import Image, ImageDraw


def generate(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    colors = {"navy": "#23395B", "teal": "#2A9D8F", "coral": "#DB725D",
              "olive": "#81945A", "violet": "#7965A6", "tan": "#C5A480"}
    for name, color in colors.items():
        for shape in ("shirt", "bag"):
            im = Image.new("RGB", (300, 300), "#F2F5F7")
            d = ImageDraw.Draw(im)
            if shape == "shirt":
                d.polygon([(85,65),(120,50),(180,50),(215,65),(270,115),
                           (232,159),(197,137),(197,253),(103,253),
                           (103,137),(68,159),(30,115)], fill=color)
                d.arc((120,35,180,86), 0, 180, fill="#F2F5F7", width=9)
            else:
                d.arc((95,38,205,165), 180, 360, fill=color, width=13)
                d.rounded_rectangle((65,110,235,250), radius=18, fill=color)
                d.line((80,145,220,145), fill="#F2F5F7", width=3)
            im.save(folder / f"{name}-{shape}.png")
    return len(colors) * 2


if __name__ == "__main__":
    print(f"Created {generate(Path('catalog'))} synthetic product illustrations.")
