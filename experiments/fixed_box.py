"""Fixed-box helpers shared by the context-ablation scripts.

pixel_rect / mask_box   integer pixel rectangles with half-open edges
make_variants           blurred surround, partner removed (mean fill) and a same-shape background control
score_fixed_box         Faster R-CNN ROI-head score for one fixed box, without re-running proposals
"""

import math

import torch
from PIL import Image, ImageDraw, ImageFilter, ImageStat
from torchvision.transforms.functional import pil_to_tensor


def input_tensor(image, device):
    return pil_to_tensor(image).to(device=device, dtype=torch.float32).div_(255)


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(box, other):
    return [max(box[0], other[0]), max(box[1], other[1]), min(box[2], other[2]), min(box[3], other[3])]


def iou(box, other):
    overlap = area(intersection(box, other))
    return overlap / (area(box) + area(other) - overlap)


def pixel_rect(box, image, margin=0):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)),
            min(image.width, math.ceil(x2 + dx)), min(image.height, math.ceil(y2 + dy)))


def mask_box(mask, box, fill):
    # PIL's rectangle includes both endpoints; the experiment uses half-open pixel edges.
    if area(box):
        x1, y1, x2, y2 = box
        ImageDraw.Draw(mask).rectangle([x1, y1, x2 - 1, y2 - 1], fill=fill)


def choose_control(image, patch, excluded):
    width, height = patch.size
    # Check evenly spaced placements and choose the one with the nearest center to the target.
    xs = sorted({round(i * (image.width - width) / 16) for i in range(17)})
    ys = sorted({round(i * (image.height - height) / 16) for i in range(17)})
    options = [(x, y, x + width, y + height) for x in xs for y in ys]
    options = [box for box in options if all(area(intersection(box, protected)) == 0 for protected in excluded)]
    if not options:
        return None
    target = excluded[0]
    return min(options, key=lambda box: (box[0] + box[2] - target[0] - target[2]) ** 2
               + (box[1] + box[3] - target[1] - target[3]) ** 2)


def make_variants(image, target_box, target_gt, partner_gt, other_objects):
    protected = pixel_rect(target_box, image)
    gt_protected = pixel_rect(target_gt, image)
    margin_box = pixel_rect(target_box, image, margin=0.15)
    local = image.filter(ImageFilter.GaussianBlur(radius=18))
    local.paste(image.crop(margin_box), margin_box)
    partner = pixel_rect(partner_gt, image)
    mask = Image.new("L", image.size)
    mask_box(mask, partner, 255)
    mask_box(mask, protected, 0)
    mask_box(mask, gt_protected, 0)
    patch = mask.crop(partner)
    pixels = patch.histogram()[255]
    geometry = {"local_keep_xyxy": margin_box, "partner_mask_start_xyxy": partner,
                "partner_masked_pixels": pixels, "partner_masked_fraction": pixels / area(partner),
                "background_control_xyxy": None}
    variants = {"full": image, "local": local}
    if geometry["partner_masked_fraction"] < 0.25:
        return variants, geometry
    fill = tuple(round(channel) for channel in ImageStat.Stat(image).mean)
    partner_removed = image.copy()
    partner_removed.paste(fill, partner, patch)
    variants["partner_removed"] = partner_removed
    excluded = [protected] + [pixel_rect(box, image) for box in other_objects]
    control = choose_control(image, patch, excluded)
    if control is not None:
        background = image.copy()
        background.paste(fill, control, patch)
        variants["background_control"] = background
        geometry["background_control_xyxy"] = control
    return variants, geometry


def score_fixed_box(model, image, bbox, label_index, device):
    images, _ = model.transform([input_tensor(image, device)], None)
    height, width = images.image_sizes[0]
    x1, y1, x2, y2 = bbox
    scaled_box = torch.tensor([[x1 * width / image.width, y1 * height / image.height,
                                x2 * width / image.width, y2 * height / image.height]],
                              dtype=torch.float32, device=device)
    features = model.backbone(images.tensors)
    roi = model.roi_heads.box_roi_pool(features, [scaled_box], images.image_sizes)
    logits, _ = model.roi_heads.box_predictor(model.roi_heads.box_head(roi))
    return logits.softmax(dim=1)[0, label_index].item()
