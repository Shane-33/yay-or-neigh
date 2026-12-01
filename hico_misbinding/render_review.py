"""Render the unique changed errors in the primary comparison for visual review."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def overlay(image, boxes, size, source_rect=None):
    if source_rect is None:
        source_rect = (0, 0, *image.size)
    x0, y0, x1, y1 = source_rect
    view = ImageOps.contain(image.crop(source_rect), size, Image.Resampling.LANCZOS)
    sx, sy = view.width / (x1 - x0), view.height / (y1 - y0)
    draw = ImageDraw.Draw(view)
    for (a, b, c, d), color in boxes:
        draw.rectangle(((a - x0) * sx, (b - y0) * sy, (c - x0) * sx, (d - y0) * sy), outline=color, width=3)
    panel = Image.new("RGB", size, "#e4edf1")
    panel.paste(view, ((size[0] - view.width) // 2, (size[1] - view.height) // 2))
    return panel


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("results", type=Path)
    args = cli.parse_args()
    scenes = {row["image_id"]: row for row in json.loads((args.data / "manifest.json").read_text())["images"]}
    by_image = defaultdict(dict)
    with (args.results / "changed_errors.csv").open() as stream:
        for row in csv.DictReader(stream):
            by_image[row["image_id"]][(row["error_type"], row["change"], row["instance_id"])] = row
    if not by_image:
        return
    card_w, card_h = 650, 334
    page = Image.new("RGB", (2 * card_w, 62 + ((len(by_image) + 1) // 2) * card_h), "#f5f8fa")
    draw = ImageDraw.Draw(page)
    ink, muted, new, removed = ("#132b38", "#485e6a", "#ff77b0", "#33dbff")
    font = ImageFont.load_default
    draw.text((15, 9), "HICO-DET · Detections affected by relation assignment", font=font(size=24), fill=ink)
    draw.text((15, 38), "Pink = new annotation error   ·   Blue = removed annotation error   ·   Threshold 0.50",
              font=font(size=14), fill=muted)
    for index, (image_id, events) in enumerate(by_image.items()):
        x, y = (index % 2) * card_w + 15, (index // 2) * card_h + 62
        with Image.open(args.data / "images" / scenes[image_id]["filename"]) as source:
            image = source.convert("RGB")
        draw.text((x, y), image_id, font=font(size=19), fill=ink)
        names, boxes = [], []
        for row in events.values():
            names.append(f"{row['error_type'].upper()} {row['change']} · {row['object_class']} #{row['instance_id']}")
            boxes.append((json.loads(row["bbox_xyxy"]), new if row["change"] == "new" else removed))
        draw.text((x, y + 25), "   /   ".join(names), font=font(size=13), fill=muted)
        a, b = (min(box[k] for box, _ in boxes) for k in (0, 1))
        c, d = (max(box[k] for box, _ in boxes) for k in (2, 3))
        w, h = max(c - a, 52), max(d - b, 52)
        crop = (max(0, int(a - w * 0.55)), max(0, int(b - h * 0.45)),
                min(image.width, int(c + w * 0.55) + 1), min(image.height, int(d + h * 0.45) + 1))
        page.paste(overlay(image, boxes, (391, 278)), (x, y + 46))
        page.paste(overlay(image, boxes, (222, 278), crop), (x + 402, y + 46))
    page.save(args.results / "changed_cases.jpg", quality=94)


if __name__ == "__main__":
    main()
