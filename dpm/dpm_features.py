from dataclasses import dataclass
import numpy as np
from PIL import Image
from config import IMAGE_DIR

# Constant
NUM_FEATURES = 32
NUM_ORIENTATIONS = 18

EPS = 0.0001
CLIP_VALUE = 0.2

# Nine unsigned orientation axes
# Positive and negative directions give 18 bins
UU = np.array([
    1.0000,
    0.9397,
    0.7660,
    0.5000,
    0.1736,
    -0.1736,
    -0.5000,
    -0.7660,
    -0.9397,
])

VV = np.array([
    0.0000,
    0.3420,
    0.6428,
    0.8660,
    0.9848,
    0.9848,
    0.8660,
    0.6428,
    0.3420,
])

# Feature pyramid data structures
@dataclass
class PyramidLevel:
    index: int
    features: np.ndarray
    scale: float
    cell_size: int
    image_shape: tuple

@dataclass
class FeaturePyramid:
    levels: list
    interval: int
    sbin: int
    padx: int
    pady: int
    original_shape: tuple

# Image preparation
def prepare_image(image):
    image = np.asarray(
        image,
        dtype=np.float64,
    )

    if image.ndim == 2:
        image = np.repeat(
            image[:, :, None],
            3,
            axis=2,
        )

    if image.ndim != 3:
        raise ValueError("Expected an RGB image.")

    if image.shape[2] == 4:
        image = image[:, :, :3]

    if image.shape[2] != 3:
        raise ValueError("Expected three color channels.")

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains invalid values.")

    return image

# MATLAB-style positive rounding
def round_positive(value):
    return int(np.floor(value + 0.5))

# Calculate image gradients
def compute_gradients(image):
    image = prepare_image(image)
    height, width, _ = image.shape

    if height < 3 or width < 3:
        raise ValueError("Image is too small.")

    # Central differences
    dx = (
        image[1:-1, 2:, :]
        - image[1:-1, :-2, :]
    )

    dy = (
        image[2:, 1:-1, :]
        - image[:-2, 1:-1, :]
    )

    magnitude_squared = dx * dx + dy * dy

    # Select the RGB channel with the strongest gradient at each pixel.
    best_channel = np.argmax(
        magnitude_squared,
        axis=2,
    )

    indices = best_channel[:, :, None]

    best_dx = np.take_along_axis(
        dx,
        indices,
        axis=2,
    )[:, :, 0]

    best_dy = np.take_along_axis(
        dy,
        indices,
        axis=2,
    )[:, :, 0]

    magnitude = np.sqrt(
        best_dx**2 + best_dy**2
    )

    return best_dx, best_dy, magnitude

# Assign signed orientation bins
def compute_orientation_bins(dx, dy):
    # Compare each gradient against the nine orientation axes.
    dots = (
        dx[:, :, None] * UU
        + dy[:, :, None] * VV
    )

    best_axis = np.argmax(
        np.abs(dots),
        axis=2,
    )

    best_dot = np.take_along_axis(
        dots,
        best_axis[:, :, None],
        axis=2,
    )[:, :, 0]

    # Negative directions occupy bins 9-17
    orientation = (
        best_axis
        + 9 * (best_dot < 0)
    )

    return orientation.astype(np.int32)

# Accumulate spatial orientation histograms
def compute_histograms(image, sbin=8):
    image = prepare_image(image)
    height, width, _ = image.shape

    blocks_y = round_positive(height / sbin)
    blocks_x = round_positive(width / sbin)

    hist = np.zeros(
        (blocks_y, blocks_x, 18),
        dtype=np.float64,
    )

    if (
        blocks_y < 3
        or blocks_x < 3
        or height < 3
        or width < 3
    ):
        return hist

    dx, dy, magnitude = compute_gradients(image)

    # Visible region used by DPM-style HOG
    visible_y = blocks_y * sbin
    visible_x = blocks_x * sbin

    ys = np.arange(
        1,
        visible_y - 1,
    )

    xs = np.arange(
        1,
        visible_x - 1,
    )

    # Clamp gradient sampling near boundaries
    sample_y = np.minimum(
        ys,
        height - 2,
    ) - 1

    sample_x = np.minimum(
        xs,
        width - 2,
    ) - 1

    dx = dx[np.ix_(sample_y, sample_x)]
    dy = dy[np.ix_(sample_y, sample_x)]

    magnitude = magnitude[
        np.ix_(sample_y, sample_x)
    ]

    orientation = compute_orientation_bins(
        dx,
        dy,
    )

    # Pixel positions in the feature grid
    grid_y, grid_x = np.meshgrid(
        ys,
        xs,
        indexing="ij",
    )

    yp = (
        (grid_y + 0.5) / sbin
        - 0.5
    )

    xp = (
        (grid_x + 0.5) / sbin
        - 0.5
    )

    iy = np.floor(yp).astype(np.int32)
    ix = np.floor(xp).astype(np.int32)

    vy = yp - iy
    vx = xp - ix

    # Bilinear spatial voting:
    # each pixel contributes to four cells.
    votes = [
        (
            iy,
            ix,
            (1 - vy) * (1 - vx),
        ),
        (
            iy,
            ix + 1,
            (1 - vy) * vx,
        ),
        (
            iy + 1,
            ix,
            vy * (1 - vx),
        ),
        (
            iy + 1,
            ix + 1,
            vy * vx,
        ),
    ]

    for cy, cx, weight in votes:
        valid = (
            (cy >= 0)
            & (cy < blocks_y)
            & (cx >= 0)
            & (cx < blocks_x)
        )

        np.add.at(
            hist,
            (
                cy[valid],
                cx[valid],
                orientation[valid],
            ),
            magnitude[valid] * weight[valid],
        )

    return hist

# Normalize histograms into 32-channel features
def normalize_histograms(hist):
    height, width, _ = hist.shape

    out_height = max(
        height - 2,
        0,
    )

    out_width = max(
        width - 2,
        0,
    )

    features = np.zeros(
        (
            out_height,
            out_width,
            NUM_FEATURES,
        ),
        dtype=np.float32,
    )

    if out_height == 0 or out_width == 0:
        return features

    # Combine opposite signed orientations
    unsigned_hist = (
        hist[:, :, :9]
        + hist[:, :, 9:18]
    )

    energy = np.sum(
        unsigned_hist**2,
        axis=2,
    )

    # Energy in every 2 x 2 cell block
    block_energy = (
        energy[:-1, :-1]
        + energy[1:, :-1]
        + energy[:-1, 1:]
        + energy[1:, 1:]
    )

    norm = 1.0 / np.sqrt(
        block_energy + EPS
    )

    # Four normalization neighborhoods
    n1 = norm[1:, 1:]
    n2 = norm[:-1, 1:]
    n3 = norm[1:, :-1]
    n4 = norm[:-1, :-1]

    signed_center = hist[
        1:-1,
        1:-1,
        :,
    ]

    unsigned_center = unsigned_hist[
        1:-1,
        1:-1,
        :,
    ]

    # 18 contrast-sensitive features
    h1 = np.minimum(
        signed_center * n1[:, :, None],
        CLIP_VALUE,
    )

    h2 = np.minimum(
        signed_center * n2[:, :, None],
        CLIP_VALUE,
    )

    h3 = np.minimum(
        signed_center * n3[:, :, None],
        CLIP_VALUE,
    )

    h4 = np.minimum(
        signed_center * n4[:, :, None],
        CLIP_VALUE,
    )

    features[:, :, :18] = (
        0.5 * (h1 + h2 + h3 + h4)
    )

    # contrast-insensitive features
    u1 = np.minimum(
        unsigned_center * n1[:, :, None],
        CLIP_VALUE,
    )

    u2 = np.minimum(
        unsigned_center * n2[:, :, None],
        CLIP_VALUE,
    )

    u3 = np.minimum(
        unsigned_center * n3[:, :, None],
        CLIP_VALUE,
    )

    u4 = np.minimum(
        unsigned_center * n4[:, :, None],
        CLIP_VALUE,
    )

    features[:, :, 18:27] = (
        0.5 * (u1 + u2 + u3 + u4)
    )

    # 4 texture-energy features
    features[:, :, 27] = (
        0.2357 * np.sum(h1, axis=2)
    )

    features[:, :, 28] = (
        0.2357 * np.sum(h2, axis=2)
    )

    features[:, :, 29] = (
        0.2357 * np.sum(h3, axis=2)
    )

    features[:, :, 30] = (
        0.2357 * np.sum(h4, axis=2)
    )

    # Truncation feature
    # Interior image cells are not truncated.
    features[:, :, 31] = 0.0
    return features

# Complete DPM HOG extraction
def dpm_hog(image, sbin=8):
    if sbin <= 0:
        raise ValueError("sbin must be positive.")

    hist = compute_histograms(
        image,
        sbin=sbin,
    )

    features = normalize_histograms(
        hist
    )

    return features

# Image resizing
# Faithful translation of the original DPM resize.cc
def resize_along_axis(image, destination_size, axis):
    """
    Resize one spatial axis using the original DPM
    fractional area-weighting algorithm.

    Equivalent to resize1dtran() in resize.cc,
    without explicitly transposing the image.
    """
    source = np.moveaxis(
        image,
        axis,
        0,
    )

    source_size = source.shape[0]

    if destination_size == source_size:
        return image.copy()

    if destination_size <= 0:
        raise ValueError(
            "Destination size must be positive."
        )

    scale = (
        float(destination_size)
        / float(source_size)
    )

    invscale = (
        float(source_size)
        / float(destination_size)
    )

    destination = np.zeros(
        (destination_size,) + source.shape[1:],
        dtype=np.float64,
    )

    # Compute the fractional contributions for each destination pixel.
    for dy in range(destination_size):
        fsy1 = dy * invscale
        fsy2 = fsy1 + invscale
        sy1 = int(np.ceil(fsy1))
        sy2 = int(np.floor(fsy2))

        # First partially overlapping pixel
        if sy1 - fsy1 > 1e-3:
            source_index = sy1 - 1
            alpha = ((sy1 - fsy1) * scale)
            assert 0 <= source_index < source_size

            destination[dy] += (
                alpha * source[source_index]
            )

        # Fully overlapping pixels
        for sy in range(sy1, sy2):
            assert 0 <= sy < source_size
            destination[dy] += (
                scale * source[sy]
            )

        # Last partially overlapping pixel
        if fsy2 - sy2 > 1e-3:
            assert 0 <= sy2 < source_size

            alpha = (
                (fsy2 - sy2) * scale
            )

            destination[dy] += (
                alpha * source[sy2]
            )

    return np.moveaxis(
        destination,
        0,
        axis,
    )

def resize_image(image, scale):
    """
    Resize an RGB image using the original
    Felzenszwalb DPM subsampling algorithm.

    Matches resize.cc:
        1. Double-precision input.
        2. Positive rounding of output dimensions.
        3. Resize along height.
        4. Resize along width.
        5. Double-precision output.
    """

    image = prepare_image(image)
    scale = float(scale)

    if not np.isfinite(scale):
        raise ValueError(
            "Scale must be finite."
        )

    if scale <= 0 or scale > 1:
        raise ValueError(
            "Scale must be in (0, 1]."
        )

    height, width, _ = image.shape

    new_height = round_positive(height * scale)
    new_width = round_positive(width * scale)

    if new_height < 1 or new_width < 1:
        raise ValueError("Resized image dimensions must be positive.")

    if (
        new_height == height
        and new_width == width
    ):
        return image.copy()

    # Original DPM first resizes along height
    resized = resize_along_axis(
        image,
        destination_size=new_height,
        axis=0,
    )

    # Then resizes along width
    resized = resize_along_axis(
        resized,
        destination_size=new_width,
        axis=1,
    )

    return resized

# Feature-map padding
def pad_features(
    features,
    padx,
    pady,
):

    # The extra cell accounts for the boundary removed during HOG extraction.
    px = int(padx) + 1
    py = int(pady) + 1

    padded = np.pad(
        features,
        (
            (py, py),
            (px, px),
            (0, 0),
        ),
        mode="constant",
        constant_values=0,
    )

    # The truncation channel is one in padded regions.
    padded[:py, :, 31] = 1.0
    padded[-py:, :, 31] = 1.0
    padded[:, :px, 31] = 1.0
    padded[:, -px:, 31] = 1.0

    return padded

# Multi-scale feature pyramid
def build_feature_pyramid(
    image,
    sbin=8,
    interval=10,
    padx=8,
    pady=12,
):

    image = prepare_image(image)

    if sbin < 2 or sbin % 2 != 0:
        raise ValueError("sbin must be a positive even integer.")

    if interval <= 0:
        raise ValueError("interval must be positive.")

    height, width, _ = image.shape

    scale_step = 2.0 ** (
        1.0 / interval
    )

    ratio = min(
        height,
        width,
    ) / (5.0 * sbin)

    max_scale = (
        1 + int(
            np.floor(
                np.log(ratio)
                / np.log(scale_step)
            )
        )
    )

    if max_scale < 1:
        raise ValueError("Image too small for feature pyramid.")

    num_levels = max_scale + interval
    levels = [None] * num_levels

    # Generate the first octave and then recursively downsample by one half

    for i in range(interval):
        if i >= max_scale:
            break

        image_scale = (
            1.0 / scale_step**i
        )

        scaled = resize_image(
            image,
            image_scale,
        )

        # Higher-resolution part features
        part_features = dpm_hog(
            scaled,
            sbin=sbin // 2,
        )

        levels[i] = PyramidLevel(
            index=i,
            features=pad_features(
                part_features,
                padx,
                pady,
            ),
            scale=2.0 * image_scale,
            cell_size=sbin // 2,
            image_shape=scaled.shape[:2],
        )

        # Standard-resolution root features
        j = i + interval

        current_image = scaled
        current_scale = image_scale

        while j < num_levels:
            root_features = dpm_hog(
                current_image,
                sbin=sbin,
            )

            levels[j] = PyramidLevel(
                index=j,
                features=pad_features(
                    root_features,
                    padx,
                    pady,
                ),
                scale=current_scale,
                cell_size=sbin,
                image_shape=current_image.shape[:2],
            )

            j += interval

            if j < num_levels:
                current_image = resize_image(
                    current_image,
                    0.5,
                )
                current_scale *= 0.5

    # Retain empty slots if an unusually small image has incomplete octaves
    return FeaturePyramid(
        levels=levels,
        interval=interval,
        sbin=sbin,
        padx=padx,
        pady=pady,
        original_shape=(height, width),
    )

# Build a pyramid using model parameters
def build_model_pyramid(image, model):
    maxsize = np.asarray(
        model.maxsize,
        dtype=int,
    ).ravel()

    pady = int(maxsize[0])
    padx = int(maxsize[1])

    return build_feature_pyramid(
        image=image,
        sbin=int(model.sbin),
        interval=int(model.interval),
        padx=padx,
        pady=pady,
    )

# Tests using synthetic images
def test_synthetic_features():
    print("\nSYNTHETIC FEATURE TEST")

    # Uniform image: no gradients
    uniform = np.full(
        (64, 64, 3),
        128,
        dtype=np.float64,
    )

    features = dpm_hog(
        uniform,
        sbin=8,
    )

    print(
        f"Uniform image shape: "
        f"{features.shape}"
    )

    print(
        f"Maximum feature value: "
        f"{features.max():.6f}"
    )

    assert features.shape == (6, 6, 32)

    assert np.allclose(
        features,
        0.0,
    )

    # Image with horizontal intensity change
    ramp = np.tile(
        np.arange(
            64,
            dtype=np.float64,
        ),
        (64, 1),
    )

    ramp = np.repeat(
        ramp[:, :, None],
        3,
        axis=2,
    )

    features = dpm_hog(
        ramp,
        sbin=8,
    )

    signed_energy = np.sum(
        features[:, :, :18],
        axis=(0, 1),
    )

    dominant_orientation = int(
        np.argmax(signed_energy)
    )

    print(
        f"Horizontal gradient dominant bin: "
        f"{dominant_orientation}"
    )

    assert dominant_orientation == 0

    assert np.all(
        np.isfinite(features)
    )

    # Reverse the gradient
    reversed_features = dpm_hog(
        ramp[:, ::-1, :],
        sbin=8,
    )

    reversed_energy = np.sum(
        reversed_features[:, :, :18],
        axis=(0, 1),
    )

    reversed_bin = int(
        np.argmax(reversed_energy)
    )

    print(
        f"Reversed gradient dominant bin: "
        f"{reversed_bin}"
    )

    assert reversed_bin == 9

    print("Synthetic feature tests passed.")

# Test padding
def test_padding():
    print("\nPADDING TEST")

    features = np.zeros(
        (6, 6, 32),
        dtype=np.float32,
    )

    padded = pad_features(
        features,
        padx=2,
        pady=3,
    )

    print(f"Original shape: {features.shape}")
    print(f"Padded shape:   {padded.shape}")

    assert padded.shape == (14, 12, 32)
    assert padded[0, 0, 31] == 1
    assert padded[4, 3, 31] == 0
    assert np.all(
        padded[:, :, :31] == 0
    )

    print("Padding test passed.")

# Test actual dataset image
def test_real_image():
    from inspect_models import load_dpm_model

    print("\nREAL IMAGE FEATURE TEST")

    image_id = "3000_000061"

    path = IMAGE_DIR / f"{image_id}.jpg"

    image = np.asarray(
        Image.open(path).convert("RGB")
    )

    print(f"Image ID: {image_id}")
    print(f"Image shape: {image.shape}")

    model, _ = load_dpm_model(
        "person_riding_horse"
    )

    features = dpm_hog(
        image,
        sbin=int(model.sbin),
    )

    print(
        f"Unpadded HOG shape: "
        f"{features.shape}"
    )

    print(
        f"Feature range: "
        f"{features.min():.6f} to "
        f"{features.max():.6f}"
    )

    assert features.shape[2] == 32

    assert np.all(
        np.isfinite(features)
    )

    pyramid = build_model_pyramid(
        image,
        model,
    )

    print("\nFEATURE PYRAMID")

    valid_levels = [
        level
        for level in pyramid.levels
        if level is not None
    ]

    print(
        f"Total valid levels: "
        f"{len(valid_levels)}"
    )

    print(
        f"Interval: {pyramid.interval}"
    )

    print(
        f"Padding: "
        f"x={pyramid.padx}, "
        f"y={pyramid.pady}"
    )

    # Print only selected levels to keep terminal output concise.
    selected_indices = [
        0,
        pyramid.interval,
        2 * pyramid.interval,
        len(pyramid.levels) - 1,
    ]

    for i in sorted(set(selected_indices)):
        if i >= len(pyramid.levels):
            continue

        level = pyramid.levels[i]

        if level is None:
            continue

        print(
            f"Level {level.index:2d}: "
            f"scale={level.scale:.4f}, "
            f"shape={level.features.shape}"
        )

        assert level.features.shape[2] == 32

        assert np.all(
            np.isfinite(level.features)
        )

    # Confirm root/part scale relationship
    for i in range(
        pyramid.interval,
        len(pyramid.levels),
    ):

        root = pyramid.levels[i]
        part = pyramid.levels[i - pyramid.interval]

        if root is None or part is None:
            continue

        assert np.isclose(
            part.scale,
            2.0 * root.scale,
        )

    print("Real image feature tests passed.")

# Main
def main():

    print()
    print("DPM FEATURE EXTRACTION TEST")

    test_synthetic_features()
    test_padding()
    test_real_image()

    print("\n")
    print("ALL FEATURE TESTS PASSED")
    print("No detector inference performed.")


if __name__ == "__main__":
    main()
