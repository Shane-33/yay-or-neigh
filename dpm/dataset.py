from dataclasses import dataclass
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from config import (
    IMAGE_DIR,
    ANNOTATION_DIR,
    SPLIT_DIR,
    TRAIN_SPLIT,
    TEST_SPLIT,
    OBJECT_CLASSES,
    PHRASE_CLASSES,
    CLASSES,
)

# Data structures
@dataclass(frozen=True)
class BoundingBox:
    image_id: str
    category: str

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    difficult: bool = False
    truncated: bool = False

    @property
    def bbox(self):
        return np.array(
            [
                self.xmin,
                self.ymin,
                self.xmax,
                self.ymax,
            ],
            dtype=np.float64,
        )

    @property
    def width(self):
        return self.xmax - self.xmin + 1

    @property
    def height(self):
        return self.ymax - self.ymin + 1

    @property
    def area(self):
        return max(0, self.width) * max(0, self.height)

    @property
    def is_object(self):
        return self.category in OBJECT_CLASSES

    @property
    def is_phrase(self):
        return self.category in PHRASE_CLASSES

    @property
    def center(self):
        return (
            (self.xmin + self.xmax) / 2,
            (self.ymin + self.ymax) / 2,
        )

@dataclass(frozen=True)
class ImageAnnotation:
    image_id: str
    width: int
    height: int
    boxes: tuple

# Dataset class
class PhrasalDataset:
    def __init__(self):
        self.image_dir = IMAGE_DIR
        self.annotation_dir = ANNOTATION_DIR
        self.split_dir = SPLIT_DIR

        self.object_classes = tuple(OBJECT_CLASSES)
        self.phrase_classes = tuple(PHRASE_CLASSES)
        self.classes = tuple(CLASSES)

        self.train_ids = self._read_global_split(TRAIN_SPLIT)
        self.test_ids = self._read_global_split(TEST_SPLIT)
        self.all_ids = (
            self.train_ids + self.test_ids
        )

        if set(self.train_ids) & set(self.test_ids):
            raise ValueError(
                "Training and testing splits overlap."
            )

    # Global splits
    @staticmethod
    def _read_global_split(path):
        with open(path, "r", encoding="utf-8") as f:
            return [
                line.strip().split()[0]
                for line in f
                if line.strip()
            ]

    def get_image_ids(self, split="all"):
        if split == "train":
            return list(self.train_ids)

        if split == "test":
            return list(self.test_ids)

        if split in ("all", "traintest"):
            return list(self.all_ids)

        raise ValueError(
            f"Unknown split: {split}"
        )

    # Category-specific splits
    @lru_cache(maxsize=None)
    def _category_labels(self, category, split):
        if category not in self.classes:
            raise ValueError(
                f"Unknown target category: {category}"
            )

        if split == "all":
            split = "traintest"

        if split not in (
            "train",
            "test",
            "traintest",
        ):
            raise ValueError(
                f"Unknown split: {split}"
            )

        path = (
            self.split_dir
            / f"{category}_{split}.txt"
        )

        labels = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()

                if not parts:
                    continue

                image_id, label = parts
                labels.append(
                    (image_id, int(label))
                )

        return tuple(labels)

    def get_category_labels(
        self,
        category,
        split="train",
    ):

        return dict(
            self._category_labels(category, split)
        )

    def get_positive_ids(
        self,
        category,
        split="train",
    ):

        labels = self.get_category_labels(
            category,
            split,
        )

        return [
            image_id
            for image_id, label in labels.items()
            if label == 1
        ]

    def get_negative_ids(
        self,
        category,
        split="train",
    ):

        labels = self.get_category_labels(
            category,
            split,
        )

        return [
            image_id
            for image_id, label in labels.items()
            if label == -1
        ]

    # Image loading
    def get_image_path(self, image_id):
        path = self.image_dir / f"{image_id}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def load_image(
        self,
        image_id,
        as_numpy=True,
    ):

        path = self.get_image_path(image_id)

        with Image.open(path) as image:
            image = image.convert("RGB")

            if as_numpy:
                return np.array(image)

            return image.copy()

    @lru_cache(maxsize=None)
    def get_actual_image_size(self, image_id):
        path = self.get_image_path(image_id)
        with Image.open(path) as image:
            return image.size

    # Annotation loading
    @lru_cache(maxsize=None)
    def load_annotation(self, image_id):
        path = (
            self.annotation_dir
            / f"{image_id}.xml"
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        root = ET.parse(path).getroot()

        width = int(
            float(root.findtext("size/width"))
        )
        height = int(
            float(root.findtext("size/height"))
        )

        boxes = []

        for obj in root.findall("object"):
            category = obj.findtext("name").strip()
            bbox_node = obj.find("bndbox")

            if bbox_node is None:
                continue

            xmin = float(
                bbox_node.findtext("xmin")
            )
            ymin = float(
                bbox_node.findtext("ymin")
            )
            xmax = float(
                bbox_node.findtext("xmax")
            )
            ymax = float(
                bbox_node.findtext("ymax")
            )

            difficult = (
                obj.findtext("difficult", "0") == "1"
            )
            truncated = (
                obj.findtext("truncated", "0") == "1"
            )

            box = BoundingBox(
                image_id=image_id,
                category=category,
                xmin=xmin,
                ymin=ymin,
                xmax=xmax,
                ymax=ymax,
                difficult=difficult,
                truncated=truncated,
            )
            boxes.append(box)

        return ImageAnnotation(
            image_id=image_id,
            width=width,
            height=height,
            boxes=tuple(boxes),
        )

    # Bounding box clipping
    @staticmethod
    def clip_box(box, width, height):
        # Intersect the original box with the image.
        # Preserve the one-based VOC convention.
        xmin = max(1.0, box.xmin)
        ymin = max(1.0, box.ymin)

        xmax = min(float(width), box.xmax)
        ymax = min(float(height), box.ymax)

        # Discard boxes entirely outside the image.
        if xmax < xmin or ymax < ymin:
            return None

        return BoundingBox(
            image_id=box.image_id,
            category=box.category,
            xmin=xmin,
            ymin=ymin,
            xmax=xmax,
            ymax=ymax,
            difficult=box.difficult,
            truncated=box.truncated,
        )

    # Retrieve bounding boxes
    def get_boxes(
        self,
        image_id,
        categories=None,
        target_only=True,
        clip=False,
        include_difficult=True,
    ):
        annotation = self.load_annotation(image_id)

        if isinstance(categories, str):
            categories = {categories}

        elif categories is not None:
            categories = set(categories)

        if clip:
            width, height = (
                self.get_actual_image_size(image_id)
            )

        output = []

        for box in annotation.boxes:
            if target_only:
                if box.category not in self.classes:
                    continue

            if categories is not None:
                if box.category not in categories:
                    continue

            if not include_difficult:
                if box.difficult:
                    continue

            if clip:
                box = self.clip_box(
                    box,
                    width,
                    height,
                )
                if box is None:
                    continue

            output.append(box)

        return output

    # Object-only annotations
    def get_object_boxes(
        self,
        image_id,
        clip=False,
    ):

        return self.get_boxes(
            image_id,
            categories=self.object_classes,
            clip=clip,
        )

    # Phrase-only annotations
    def get_phrase_boxes(
        self,
        image_id,
        clip=False,
    ):

        return self.get_boxes(
            image_id,
            categories=self.phrase_classes,
            clip=clip,
        )

    # Categories present in an image
    def get_image_categories(
        self,
        image_id,
        target_only=True,
    ):

        boxes = self.get_boxes(
            image_id,
            target_only=target_only,
        )

        return sorted(
            {box.category for box in boxes}
        )

    # Find images containing multiple categories
    def find_images(
        self,
        required_categories,
        excluded_categories=None,
        split="all",
    ):

        if isinstance(required_categories, str):
            required_categories = {
                required_categories
            }
        else:
            required_categories = set(
                required_categories
            )

        if isinstance(excluded_categories, str):
            excluded_categories = {
                excluded_categories
            }
        else:
            excluded_categories = set(
                excluded_categories or []
            )

        matched_ids = []

        for image_id in self.get_image_ids(split):
            present = set(
                self.get_image_categories(
                    image_id,
                    target_only=False,
                )
            )

            if not required_categories.issubset(present):
                continue

            if excluded_categories & present:
                continue

            matched_ids.append(image_id)

        return matched_ids

    # Dataset size
    def __len__(self):
        return len(self.all_ids)

# Test the dataset loader
def main():
    dataset = PhrasalDataset()

    print("DATASET LOADER TEST")
    print(f"Total images: {len(dataset)}")

    print(
        f"Training images: "
        f"{len(dataset.get_image_ids('train'))}"
    )

    print(
        f"Testing images: "
        f"{len(dataset.get_image_ids('test'))}"
    )

    print(
        f"Target categories: "
        f"{len(dataset.classes)}"
    )

    # Test category-specific splits
    category = "person_riding_horse"

    print("\nCATEGORY SPLIT TEST")
    print(f"Category: {category}")

    for split in ["train", "test"]:
        positive = dataset.get_positive_ids(
            category,
            split,
        )

        negative = dataset.get_negative_ids(
            category,
            split,
        )

        print(
            f"{split}: "
            f"{len(positive)} positive, "
            f"{len(negative)} negative"
        )

    # Test loading an individual image
    positive_ids = dataset.get_positive_ids(
        category,
        split="train",
    )

    image_id = positive_ids[0]
    image = dataset.load_image(image_id)
    annotation = dataset.load_annotation(image_id)

    print("\nIMAGE LOADING TEST")
    print(f"Image ID: {image_id}")
    print(f"Image array shape: {image.shape}")

    print(
        f"XML image size: "
        f"{annotation.width} x "
        f"{annotation.height}"
    )

    print(
        f"Actual image size: "
        f"{dataset.get_actual_image_size(image_id)}"
    )

    # Test object and phrase annotations
    print("\nOBJECT BOXES")

    object_boxes = dataset.get_object_boxes(
        image_id
    )

    for box in object_boxes:
        print(
            f"{box.category:25s} "
            f"{np.round(box.bbox, 2)}"
        )

    print("\nPHRASE BOXES")

    phrase_boxes = dataset.get_phrase_boxes(
        image_id
    )

    for box in phrase_boxes:
        print(
            f"{box.category:25s} "
            f"{np.round(box.bbox, 2)}"
        )

    # Test finding co-occurring categories
    print("\nCO-OCCURRENCE TEST")

    riding = dataset.find_images(
        required_categories=[
            "person",
            "horse",
            "person_riding_horse",
        ],
        split="test",
    )

    nextto = dataset.find_images(
        required_categories=[
            "person",
            "horse",
            "person_nextto_horse",
        ],
        excluded_categories=[
            "person_riding_horse",
        ],
        split="test",
    )

    cooccurring = dataset.find_images(
        required_categories=[
            "person",
            "horse",
        ],
        excluded_categories=[
            "person_riding_horse",
        ],
        split="test",
    )

    print(
        f"Person + horse + riding phrase: "
        f"{len(riding)}"
    )

    print(
        f"Person + horse + next-to phrase "
        f"(excluding riding): "
        f"{len(nextto)}"
    )

    print(
        f"Person + horse "
        f"(excluding annotated riding): "
        f"{len(cooccurring)}"
    )

    print("\nExample riding image IDs:")
    print(riding[:5])

    print("\nExample next-to image IDs:")
    print(nextto[:5])

    # Test annotation totals
    print("\nFULL DATASET ANNOTATION TEST")

    object_count = 0
    phrase_count = 0

    for image_id in dataset.get_image_ids():
        object_count += len(
            dataset.get_object_boxes(image_id)
        )

        phrase_count += len(
            dataset.get_phrase_boxes(image_id)
        )

    print(f"Object boxes: {object_count}")
    print(f"Phrase boxes: {phrase_count}")

    print(
        f"Total target boxes: "
        f"{object_count + phrase_count}"
    )

    assert len(dataset) == 2978
    assert object_count == 5427
    assert phrase_count == 2423

    print("\nAll dataset loader checks passed.")

if __name__ == "__main__":
    main()
