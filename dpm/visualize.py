import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from config import (
    RESULTS_DIR,
    OBJECT_CLASSES,
    PHRASE_CLASSES,
    CLASSES,
)
from dataset import PhrasalDataset

# Visualization configuration
VISUALIZATION_DIR = RESULTS_DIR / "visualizations"

VISUALIZATION_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OBJECT_COLORS = {
    "bicycle": "#00BFFF",
    "bottle": "#FF8C00",
    "car": "#FFD700",
    "chair": "#FF69B4",
    "dog": "#00CED1",
    "horse": "#32CD32",
    "person": "#1E90FF",
    "sofa": "#FF6347",
}

PHRASE_COLORS = {
    category: "#FF00FF"
    for category in PHRASE_CLASSES
}

CLASS_COLORS = {
    **OBJECT_COLORS,
    **PHRASE_COLORS,
}

# Draw a single bounding box
def draw_box(
    ax,
    bbox,
    category,
    score=None,
    linewidth=2,
    show_label=True,
):
    xmin, ymin, xmax, ymax = [
        float(value)
        for value in bbox
    ]

    # Convert one-based VOC coordinates to zero-based image display coordinates
    x = xmin - 1
    y = ymin - 1
    width = xmax - xmin + 1
    height = ymax - ymin + 1

    color = CLASS_COLORS.get(
        category,
        "#FFFFFF",
    )

    is_phrase = category in PHRASE_CLASSES
    linestyle = "--" if is_phrase else "-"

    rectangle = patches.Rectangle(
        (x - 0.5, y - 0.5),
        width,
        height,
        linewidth=linewidth,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
    )

    ax.add_patch(rectangle)

    if show_label:
        label = category.replace("_", " ")

        if score is not None:
            label += f" {score:.3f}"

        ax.text(
            x,
            max(0, y - 3),
            label,
            fontsize=8,
            color="white",
            verticalalignment="bottom",
            bbox={
                "facecolor": color,
                "edgecolor": "none",
                "alpha": 0.85,
                "pad": 2,
            },
            clip_on=True,
        )

# Draw ground-truth annotations
def draw_groundtruth(
    ax,
    dataset,
    image_id,
    mode="all",
    clip=False,
    show_labels=True,
):

    image = dataset.load_image(image_id)
    ax.imshow(image)

    if mode == "objects":
        boxes = dataset.get_object_boxes(
            image_id,
            clip=clip,
        )

    elif mode == "phrases":
        boxes = dataset.get_phrase_boxes(
            image_id,
            clip=clip,
        )

    elif mode == "all":
        boxes = dataset.get_boxes(
            image_id,
            target_only=True,
            clip=clip,
        )

    elif mode == "original":
        boxes = []

    else:
        raise ValueError(
            f"Unknown visualization mode: {mode}"
        )

    # Draw phrases first so that individual object boxes remain visible on top
    boxes = sorted(
        boxes,
        key=lambda box: not box.is_phrase,
    )

    for box in boxes:
        draw_box(
            ax=ax,
            bbox=box.bbox,
            category=box.category,
            show_label=show_labels,
        )

    height, width = image.shape[:2]

    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)

    ax.set_aspect("equal")
    ax.axis("off")

    return len(boxes)


# Visualize one image
def visualize_image(
    dataset,
    image_id,
    mode="all",
    save=True,
    show=True,
    clip=False,
):

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    count = draw_groundtruth(
        ax=ax,
        dataset=dataset,
        image_id=image_id,
        mode=mode,
        clip=clip,
    )

    ax.set_title(
        f"{image_id} | {mode} | "
        f"{count} ground-truth boxes",
        fontsize=14,
    )

    fig.tight_layout()

    if save:
        output_path = (
            VISUALIZATION_DIR
            / f"{image_id}_{mode}.png"
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight",
        )

        print(f"Saved: {output_path}")

    if show:
        plt.show()

    plt.close(fig)



# Four-panel comparison
def visualize_comparison(
    dataset,
    image_id,
    save=True,
    show=True,
    clip=False,
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 12),
    )

    panels = [
        ("original", "Original image"),
        ("objects", "Ground-truth objects"),
        ("phrases", "Ground-truth visual phrases"),
        ("all", "Objects + visual phrases"),
    ]

    for ax, (mode, title) in zip(
        axes.flat,
        panels,
    ):
        count = draw_groundtruth(
            ax=ax,
            dataset=dataset,
            image_id=image_id,
            mode=mode,
            clip=clip,
        )

        if mode == "original":
            ax.set_title(
                title,
                fontsize=13,
            )

        else:
            ax.set_title(
                f"{title} ({count} boxes)",
                fontsize=13,
            )

    fig.suptitle(
        f"UIUC Phrasal Recognition Dataset\n"
        f"Image: {image_id}",
        fontsize=16,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    if save:
        output_path = (
            VISUALIZATION_DIR
            / f"{image_id}_comparison.png"
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight",
        )

        print(f"Saved: {output_path}")

    if show:
        plt.show()

    plt.close(fig)

# Visualize several examples of one category
def visualize_category(
    dataset,
    category,
    split="test",
    n=6,
    mode="all",
    save=True,
    show=True,
    clip=False,
):

    if category not in CLASSES:
        raise ValueError(
            f"Unknown category: {category}"
        )

    if n < 1:
        raise ValueError(
            "Number of images must be positive."
        )

    image_ids = dataset.get_positive_ids(
        category,
        split=split,
    )

    if not image_ids:
        print(
            f"No positive images found for "
            f"{category} in {split}."
        )
        return

    image_ids = image_ids[:n]

    columns = min(3, len(image_ids))

    rows = (
        len(image_ids) + columns - 1
    ) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 4.5 * rows),
        squeeze=False,
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, image_id in zip(
        axes.flat,
        image_ids,
    ):

        count = draw_groundtruth(
            ax=ax,
            dataset=dataset,
            image_id=image_id,
            mode=mode,
            clip=clip,
        )

        ax.set_title(
            f"{image_id}\n"
            f"{count} ground-truth boxes",
            fontsize=10,
        )

    fig.suptitle(
        f"{category.replace('_', ' ')} "
        f"| {split} split",
        fontsize=16,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    if save:
        output_path = (
            VISUALIZATION_DIR
            / f"{category}_{split}_{mode}_{len(image_ids)}.png"
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight",
        )

        print(f"Saved: {output_path}")

    if show:
        plt.show()

    plt.close(fig)

# Compare riding and next-to examples
def visualize_horse_relationships(
    dataset,
    n=3,
    split="test",
    save=True,
    show=True,
    clip=False,
):
    if n < 1:
        raise ValueError(
            "Number of images must be positive."
        )

    riding_ids = dataset.find_images(
        required_categories=[
            "person",
            "horse",
            "person_riding_horse",
        ],
        split=split,
    )

    nextto_ids = dataset.find_images(
        required_categories=[
            "person",
            "horse",
            "person_nextto_horse",
        ],
        excluded_categories=[
            "person_riding_horse",
        ],
        split=split,
    )

    n = min(
        n,
        len(riding_ids),
        len(nextto_ids),
    )

    if n == 0:
        print("Not enough examples for comparison.")
        return

    fig, axes = plt.subplots(
        2,
        n,
        figsize=(5 * n, 9),
        squeeze=False,
    )

    groups = [
        (
            riding_ids[:n],
            "Person riding horse",
        ),
        (
            nextto_ids[:n],
            "Person next to horse",
        ),
    ]

    for row, (image_ids, group_name) in enumerate(
        groups
    ):
        for column, image_id in enumerate(
            image_ids
        ):
            ax = axes[row, column]

            draw_groundtruth(
                ax=ax,
                dataset=dataset,
                image_id=image_id,
                mode="all",
                clip=clip,
            )

            ax.set_title(
                f"{group_name}\n{image_id}",
                fontsize=10,
            )

    fig.suptitle(
        "Visual relationship comparison\n"
        "Riding versus next to horse",
        fontsize=16,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    if save:
        output_path = (
            VISUALIZATION_DIR
            / f"horse_relationships_{split}_{n}.png"
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight",
        )

        print(f"Saved: {output_path}")

    if show:
        plt.show()

    plt.close(fig)


# Command-line interface
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize UIUC Phrasal Recognition "
            "Dataset annotations."
        )
    )

    parser.add_argument(
        "--image",
        default="3000_000061",
        help="Image ID without .jpg",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "original",
            "objects",
            "phrases",
            "all",
            "comparison",
        ],
        default="comparison",
    )

    parser.add_argument(
        "--category",
        choices=CLASSES,
        default=None,
    )

    parser.add_argument(
        "--split",
        choices=[
            "train",
            "test",
            "all",
        ],
        default="test",
    )

    parser.add_argument(
        "--n",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--horse-comparison",
        action="store_true",
    )

    parser.add_argument(
        "--clip",
        action="store_true",
        help="Clip boxes to image boundaries",
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without opening windows",
    )

    args = parser.parse_args()
    dataset = PhrasalDataset()
    show = not args.no_show

    print()
    print("GROUND-TRUTH VISUALIZATION")

    if args.horse_comparison:
        visualize_horse_relationships(
            dataset=dataset,
            n=args.n,
            split=args.split,
            show=show,
            clip=args.clip,
        )

    elif args.category is not None:
        mode = args.mode

        if mode == "comparison":
            mode = "all"

        visualize_category(
            dataset=dataset,
            category=args.category,
            split=args.split,
            n=args.n,
            mode=mode,
            show=show,
            clip=args.clip,
        )

    elif args.mode == "comparison":
        visualize_comparison(
            dataset=dataset,
            image_id=args.image,
            show=show,
            clip=args.clip,
        )

    else:
        visualize_image(
            dataset=dataset,
            image_id=args.image,
            mode=args.mode,
            show=show,
            clip=args.clip,
        )

    print("\nVisualization complete.")

if __name__ == "__main__":
    main()
