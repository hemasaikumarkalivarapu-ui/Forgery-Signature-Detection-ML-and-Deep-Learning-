import pandas as pd

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = ROOT / "reports/tables/false_accept_cases.csv"

OUTPUT_DIR = ROOT / "reports/graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "false_accept_contact_sheet.png"

THRESHOLD = 0.7903763835784048

# Layout
COLS = 3
CELL_W = 520
CELL_H = 290

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv(CSV_PATH)

print("FALSE ACCEPTANCE VISUAL INSPECTION")

print("Total pairs:", len(df))


# =====================================
# CREATE CONTACT SHEET
# =====================================

rows = (len(df) + COLS - 1) // COLS

sheet = Image.new(
    "RGB",
    (COLS * CELL_W, rows * CELL_H),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 17)
    title_font = ImageFont.truetype("arial.ttf", 20)

except OSError:
    font = ImageFont.load_default()
    title_font = font


# =====================================
# PROCESS EACH PAIR
# =====================================

for index, row in df.iterrows():

    col = index % COLS
    row_num = index // COLS

    x = col * CELL_W
    y = row_num * CELL_H

    draw.rectangle(
        [x, y, x + CELL_W - 5, y + CELL_H - 5],
        outline="black",
        width=2
    )

    # Pair information

    draw.text(
        (x + 10, y + 8),
        f"Writer ID: {row['writer_id']}",
        fill="black",
        font=title_font
    )

    draw.text(
        (x + 10, y + 35),
        f"Distance: {row['distance']:.6f}",
        fill="black",
        font=font
    )

    draw.text(
        (x + 10, y + 60),
        f"Threshold: {THRESHOLD:.6f}",
        fill="black",
        font=font
    )

    # Image paths

    path1 = ROOT / row["image1"]
    path2 = ROOT / row["image2"]

    images = []

    for path in [path1, path2]:

        if not path.exists():
            raise FileNotFoundError(path)

        img = Image.open(path).convert("L")

        img.thumbnail((235, 145))

        images.append(img.convert("RGB"))

    # Display genuine image

    sheet.paste(images[0], (x + 10, y + 105))

    # Display forged image

    sheet.paste(images[1], (x + 270, y + 105))

    draw.text(
        (x + 10, y + 255),
        "GENUINE",
        fill="black",
        font=font
    )

    draw.text(
        (x + 270, y + 255),
        "FORGED",
        fill="black",
        font=font
    )


# =====================================
# SAVE
# =====================================

sheet.save(OUTPUT_PATH)

print("\nCONTACT SHEET GENERATED SUCCESSFULLY!")

print("Saved at:")

print(OUTPUT_PATH)