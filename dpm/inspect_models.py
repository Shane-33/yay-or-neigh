import argparse
from collections import Counter
import numpy as np
from scipy.io import loadmat
from config import (
    MODEL_PATHS,
    OBJECT_CLASSES,
    PHRASE_CLASSES,
    CLASSES,
    RESULTS_DIR,
)

# Helper functions
def section(title):
    print("\n")
    print(title)

def is_matlab_struct(value):
    return hasattr(value, "_fieldnames")

def get_field(value, name, default=None):
    if is_matlab_struct(value):
        return getattr(value, name, default)

    if isinstance(value, dict):
        return value.get(name, default)

    return default


def as_items(value):
    if value is None:
        return []

    if isinstance(value, np.ndarray):
        return list(
            value.ravel(order="F")
        )

    if isinstance(value, (list, tuple)):
        return list(value)

    return [value]

# Describe MATLAB values
def describe_value(value):
    if value is None:
        return "None"

    if is_matlab_struct(value):
        return (
            "MATLAB struct, fields="
            f"{value._fieldnames}"
        )

    if isinstance(value, np.ndarray):
        description = (
            f"array shape={value.shape}, "
            f"dtype={value.dtype}"
        )

        if (
            value.size > 0
            and value.dtype.kind in "biuf"
        ):
            description += (
                f", min={np.min(value):.6g}"
                f", max={np.max(value):.6g}"
            )

            if value.size <= 12:
                description += (
                    f", values={value.tolist()}"
                )

        return description

    if isinstance(value, (str, bytes)):
        return repr(value)

    if np.isscalar(value):
        return repr(value)

    return type(value).__name__

# Recursively inspect a MATLAB structure
def inspect_structure(
    value,
    name="model",
    depth=0,
    max_depth=4,
    max_items=2,
):

    indent = "    " * depth

    print(
        f"{indent}{name}: "
        f"{describe_value(value)}"
    )

    if depth >= max_depth:
        return

    if is_matlab_struct(value):
        for field in value._fieldnames:
            child = getattr(value, field)
            inspect_structure(
                value=child,
                name=field,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
            )

    elif isinstance(value, np.ndarray):
        if value.dtype == object:
            items = as_items(value)

            for i, child in enumerate(
                items[:max_items]
            ):
                inspect_structure(
                    value=child,
                    name=f"[{i}]",
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                )

            if len(items) > max_items:
                print(
                    f"{indent}    "
                    f"... {len(items) - max_items} "
                    "additional elements"
                )

# Load one pretrained DPM model
def load_dpm_model(category):
    if category not in MODEL_PATHS:
        raise ValueError(
            f"Unknown category: {category}"
        )

    path = MODEL_PATHS[category]

    if not path.is_file():
        raise FileNotFoundError(path)

    data = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False,
    )

    variables = {
        key: value
        for key, value in data.items()
        if not key.startswith("__")
    }

    if "model" in variables:
        model = variables["model"]

    elif len(variables) == 1:
        model = next(
            iter(variables.values())
        )

    else:
        raise ValueError(
            f"Cannot identify model variable in "
            f"{path.name}. "
            f"Variables: {list(variables)}"
        )

    return model, variables

# Inspect filter collections
def inspect_filters(model, field_name):
    filters = get_field(
        model,
        field_name,
    )

    if filters is None:
        print(f"{field_name}: not found")
        return

    filters = as_items(filters)

    print(
        f"\n{field_name}: "
        f"{len(filters)} entries"
    )

    shapes = Counter()

    for i, filt in enumerate(filters):
        weights = get_field(
            filt,
            "w",
        )

        if weights is not None:
            weights = np.asarray(weights)
            shapes[weights.shape] += 1

        print(
            f"\n  Filter {i + 1}:"
        )

        if is_matlab_struct(filt):
            for field in filt._fieldnames:
                value = getattr(
                    filt,
                    field,
                )

                print(
                    f" {field}: "
                    f"{describe_value(value)}"
                )

        else:
            print(
                f"{describe_value(filt)}"
            )

    print("\n  Weight shape distribution:")

    if shapes:
        for shape, count in shapes.items():
            print(
                f"{shape}: {count}"
            )

    else:
        print("No direct 'w' arrays found.")

# Inspect model components
def inspect_components(model):
    section("MODEL COMPONENTS")

    components = get_field(
        model,
        "components",
    )

    if components is None:
        print("No 'components' field found.")
        return

    components = as_items(components)

    print(
        f"Number of components: "
        f"{len(components)}"
    )

    for i, component in enumerate(
        components
    ):
        print(f"\nComponent {i + 1}")

        inspect_structure(
            component,
            name="component",
            max_depth=4,
            max_items=20,
        )

# Inspect deformation parameters
def inspect_deformations(model):
    section("DEFORMATION PARAMETERS")

    deformations = get_field(
        model,
        "defs",
    )

    if deformations is None:
        print("No 'defs' field found.")
        return

    deformations = as_items(
        deformations
    )

    print(
        f"Number of deformation entries: "
        f"{len(deformations)}"
    )

    for i, deformation in enumerate(
        deformations
    ):
        print(f"\nDeformation {i + 1}")

        inspect_structure(
            deformation,
            name="deformation",
            max_depth=2,
        )

# Detailed inspection of one model
def inspect_model(category):
    section(
        f"DETAILED MODEL INSPECTION: {category}"
    )
    path = MODEL_PATHS[category]

    model, variables = load_dpm_model(
        category
    )

    print(f"File: {path.name}")

    print(
        f"File size: "
        f"{path.stat().st_size / 1024**2:.3f} MB"
    )

    print(
        f"MATLAB variables: "
        f"{list(variables)}"
    )

    print(
        f"Model type: "
        f"{type(model).__name__}"
    )

    if is_matlab_struct(model):
        print(
            f"Top-level fields: "
            f"{model._fieldnames}"
        )

    # Complete structure overview
    section("MODEL STRUCTURE OVERVIEW")

    inspect_structure(
        model,
        name="model",
        max_depth=3,
        max_items=2,
    )

    # Common DPM parameters
    section("COMMON DPM PARAMETERS")

    parameter_names = [
        "class",
        "year",
        "type",
        "sbin",
        "interval",
        "thresh",
        "maxsize",
        "minsize",
        "numcomponents",
        "numblocks",
        "blocksizes",
        "regmult",
        "learnmult",
        "start",
        "features",
    ]

    for name in parameter_names:
        value = get_field(
            model,
            name,
        )

        if value is not None:
            print(
                f"{name:20s}: "
                f"{describe_value(value)}"
            )

    # Filters
    section("FILTER PARAMETERS")

    for field_name in [
        "rootfilters",
        "partfilters",
        "filters",
    ]:

        inspect_filters(
            model,
            field_name,
        )

    # Components and deformation
    inspect_components(model)

    inspect_deformations(model)

    # Other possible DPM structures
    section("OTHER MODEL STRUCTURES")

    for field_name in [
        "offsets",
        "bboxpred",
        "rules",
        "symbols",
        "blocks",
        "lowerbounds",
    ]:

        value = get_field(
            model,
            field_name,
        )

        if value is not None:
            inspect_structure(
                value,
                name=field_name,
                max_depth=3,
                max_items=2,
            )

    return model

# Summarize all 25 models
def summarize_all_models():
    section("SUMMARY OF ALL 25 MODELS")

    print(
        f"{'Category':32s}"
        f"{'MB':>8s}"
        f"{'Comp':>7s}"
        f"{'Roots':>7s}"
        f"{'Parts':>7s}"
        f"{'Filters':>9s}"
        f"{'Defs':>7s}"
    )
    print()

    field_signatures = Counter()
    failures = []

    for category in CLASSES:
        try:
            model, variables = load_dpm_model(
                category
            )

            fields = tuple(
                sorted(
                    getattr(
                        model,
                        "_fieldnames",
                        [],
                    )
                )
            )

            field_signatures[fields] += 1

            size_mb = (
                MODEL_PATHS[category]
                .stat()
                .st_size
                / 1024**2
            )

            counts = []

            for field in [
                "components",
                "rootfilters",
                "partfilters",
                "filters",
                "defs",
            ]:

                value = get_field(
                    model,
                    field,
                )

                if value is None:
                    counts.append("-")

                else:
                    counts.append(
                        str(len(as_items(value)))
                    )

            print(
                f"{category:32s}"
                f"{size_mb:8.3f}"
                f"{counts[0]:>7s}"
                f"{counts[1]:>7s}"
                f"{counts[2]:>7s}"
                f"{counts[3]:>9s}"
                f"{counts[4]:>7s}"
            )

        except Exception as error:
            failures.append(
                (category, str(error))
            )

            print(f"{category:32s} FAILED")

    print("\nDistinct model field structures:")

    for fields, count in field_signatures.items():
        print(f"\nModels sharing structure: {count}")
        print(f"Fields: {list(fields)}")

    print(
        f"\nSuccessfully loaded: "
        f"{len(CLASSES) - len(failures)}"
        f"/{len(CLASSES)}"
    )

    if failures:
        print("\nLoading failures:")
        for category, error in failures:
            print(f"{category}: {error}")

# Main
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Inspect pretrained DPM MATLAB models."
        )
    )
    parser.add_argument(
        "--category",
        choices=CLASSES,
        default=None,
    )

    parser.add_argument(
        "--summary-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.summary_only:
        summarize_all_models()

    elif args.category is not None:
        inspect_model(args.category)

    else:
        summarize_all_models()
        inspect_model(
            "person"
        )
        inspect_model(
            "person_riding_horse"
        )

    section("MODEL INSPECTION COMPLETE")

if __name__ == "__main__":
    main()
