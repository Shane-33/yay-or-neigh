from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    ROOT_DIR
    / "UIUC_PhrasalRecognitionDataset"
    / "VOC3000"
)

IMAGE_DIR = DATA_DIR / "JPEGImages"
ANNOTATION_DIR = DATA_DIR / "Annotations"
SPLIT_DIR = DATA_DIR / "ImageSets" / "Main"

GROUNDTRUTH_FILE = DATA_DIR / "groundtruth.mat"

MODEL_DIR = ROOT_DIR / "visual_phrase_models"
RESULTS_DIR = ROOT_DIR / "results"

PAPER_FILE = ROOT_DIR / "sadeghi-farhadi-2011.pdf"

TRAIN_SPLIT = SPLIT_DIR / "train.txt"
TEST_SPLIT = SPLIT_DIR / "test.txt"


# Individual object categories
OBJECT_CLASSES = [
    "bicycle",
    "bottle",
    "car",
    "chair",
    "dog",
    "horse",
    "person",
    "sofa",
]

# Visual phrase categories
PHRASE_CLASSES = [
    "bicycle_nextto_car",
    "dog_jumping",
    "dog_lying_on_sofa",
    "dog_running",
    "person_drinking_bottle",
    "person_jumping",
    "person_jumping_on_horse",
    "person_lying_in_beach",
    "person_lying_on_sofa",
    "person_nextto_bicycle",
    "person_nextto_car",
    "person_nextto_horse",
    "person_riding_bicycle",
    "person_riding_horse",
    "person_running",
    "person_sitting_on_chair",
    "person_sitting_on_sofa",
]

# All target detection categories
CLASSES = OBJECT_CLASSES + PHRASE_CLASSES
NUM_CLASSES = len(CLASSES)
CLASS_TO_ID = {
    name: i for i, name in enumerate(CLASSES)
}
ID_TO_CLASS = {
    i: name for i, name in enumerate(CLASSES)
}

# Original pretrained model paths
MODEL_PATHS = {
    name: MODEL_DIR / f"{name}_final.mat"
    for name in CLASSES
}

# General experimental settings
RANDOM_SEED = 42

# Standard VOC detection evaluation threshold
IOU_THRESHOLD = 0.5

def validate_paths():
    required_paths = [
        IMAGE_DIR,
        ANNOTATION_DIR,
        SPLIT_DIR,
        GROUNDTRUTH_FILE,
        MODEL_DIR,
        TRAIN_SPLIT,
        TEST_SPLIT,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    for name, path in MODEL_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing model for {name}: {path}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("All required paths exist.")
    print(f"Object categories: {len(OBJECT_CLASSES)}")
    print(f"Phrase categories: {len(PHRASE_CLASSES)}")
    print(f"Total categories: {NUM_CLASSES}")
    print(f"Available models: {len(MODEL_PATHS)}")


if __name__ == "__main__":
    validate_paths()
