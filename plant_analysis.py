"""Plant species suggestions and conservative routing to PlantSathi's disease model."""
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

MODEL_REPO = "cpoisson/plantnet300k-resnet18"
MODEL_REVISION = "d15cde6e60e07c40369f597467e63bb99a8034b9"
SPECIES_MODEL = "plantnet_resnet18_int8.onnx"
SPECIES_LABELS = "plantnet300K_species_id_2_name.json"
SPECIES_MIN = 0.70
SPECIES_MARGIN = 0.15
SPECIES_OVERRIDE_MIN = 75.0
DISEASE_MIN = 80.0
_session_lock = Lock()
_logger = logging.getLogger(__name__)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_TAXA = {
    "Malus domestica": "Apple",
    "Prunus avium": "Cherry",
    "Prunus cerasus": "Cherry",
    "Zea mays": "Corn",
    "Vitis vinifera": "Grape",
    "Citrus sinensis": "Orange",
    "Citrus × sinensis": "Orange",
    "Prunus persica": "Peach",
    "Capsicum annuum": "Bell pepper",
    "Solanum tuberosum": "Potato",
    "Rubus idaeus": "Raspberry",
    "Glycine max": "Soybean",
    "Cucurbita pepo": "Squash",
    "Cucurbita maxima": "Squash",
    "Cucurbita moschata": "Squash",
    "Fragaria × ananassa": "Strawberry",
    "Fragaria ananassa": "Strawberry",
    "Solanum lycopersicum": "Tomato",
    "Vaccinium corymbosum": "Blueberry",
    "Vaccinium angustifolium": "Blueberry",
}
_RETAKE = [
    "Photograph a fresh leaf still attached to the plant, in daylight.",
    "Include the whole plant and, if present, a flower or fruit for a stronger identification.",
]


@lru_cache(maxsize=1)
def _species_session():
    import onnxruntime as ort

    local_dir = os.environ.get("PLANTSATHI_SPECIES_DIR")
    if local_dir:
        model_path = Path(local_dir) / SPECIES_MODEL
        labels_path = Path(local_dir) / SPECIES_LABELS
    else:
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(MODEL_REPO, SPECIES_MODEL, revision=MODEL_REVISION)
        labels_path = hf_hub_download(MODEL_REPO, SPECIES_LABELS, revision=MODEL_REVISION)
    with open(labels_path, encoding="utf-8") as file:
        mapping = json.load(file)
    # The published training script uses ImageFolder's lexicographic directory order.
    labels = [mapping[key] for key in sorted(mapping)]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_outputs()[0].shape[-1] != len(labels):
        raise ValueError("Species labels do not match model outputs")
    return session, labels


def softmax(logits):
    result = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return result / result.sum(axis=-1, keepdims=True)


def identify_species(image):
    with _session_lock:
        session, labels = _species_session()
    width, height = image.size
    scale = 256 / min(width, height)
    resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
    x, y = (resized.width - 224) // 2, (resized.height - 224) // 2
    crop = resized.crop((x, y, x + 224, y + 224))
    pixels = np.asarray(crop, dtype=np.float32) / 255
    normal = (pixels - _MEAN) / _STD
    batch = np.ascontiguousarray(np.stack((normal, normal[:, ::-1])).transpose(0, 3, 1, 2))
    logits = session.run(["logits"], {"image": batch})[0]
    probs = softmax(logits)
    average = probs.mean(axis=0)
    top, runner = np.argsort(average)[-2:][::-1]
    if (not np.all(probs.argmax(axis=1) == top) or average[top] < SPECIES_MIN
            or average[top] - average[runner] < SPECIES_MARGIN):
        return None
    return labels[top], round(min(99.0, float(average[top]) * 100), 1)


def _species_result(match, reason, crop=None):
    scientific, score = match
    plant = crop or " ".join(scientific.split()[:2])
    message = (
        f"I think this could be {scientific} ({score:g}% plant match). {reason} "
        "This percentage is the species model’s match score."
    )
    return dict(ok=True, plant=plant, disease="Disease not assessed", healthy=False,
                confidence=score, confidence_kind="species_match", result_type="species_only", health_status="inconclusive",
                is_guess=True, about=message, steps=_RETAKE,
                prevent="Use a fresh photo to assess disease before choosing a treatment.",
                alternatives=[]), 200


def _fail(code, title, message, status=422):
    return dict(ok=False, code=code, title=title, message=message), status


def analyze(image, core):
    if min(image.size) < 32:
        return _fail("small_image", "Photo is too small", "Take a closer photo of the leaf in daylight.")
    sample = image.copy()
    sample.thumbnail((768, 768), Image.Resampling.LANCZOS)
    green, sharpness = core.leaf_checks(sample)
    if sharpness < core.BLUR_MIN:
        return _fail("blurry", "Photo is too blurry", "Hold steady and focus on the leaf. Include the whole plant if possible.")
    hsv = np.asarray(sample.convert("HSV"), dtype=np.float32) / 255
    hue, saturation, value = hsv.transpose(2, 0, 1)
    brown = ((hue >= 10 / 360) & (hue < 45 / 360) & (saturation >= .24) & (value >= .12)).mean()
    dry_or_low_green = green < core.GREEN_MIN or (brown >= .22 and brown > 2 * green)

    try:
        match = identify_species(sample)
        species_unavailable = False
    except Exception:
        _logger.warning("Plant species inference unavailable", exc_info=True)
        match, species_unavailable = None, True

    crop = _TAXA.get(" ".join(match[0].split()[:2])) if match else None
    if match and crop is None and (dry_or_low_green or match[1] >= SPECIES_OVERRIDE_MIN):
        return _species_result(match, "This likely plant is outside PlantSathi’s disease dataset.")
    if dry_or_low_green:
        if match:
            return _species_result(match, "The leaf looks dry or has too little visible green for disease analysis.", crop)
        if species_unavailable:
            return _fail("species_unavailable", "Plant identification is temporarily unavailable",
                         "Try again in a moment or take a fresh leaf photo.", 503)
        return _fail("unclear_species", "Species unclear",
                     "I can’t reliably name the plant from this image. " + " ".join(_RETAKE))

    if core.model is None:
        if match:
            return _species_result(match, "The disease model is temporarily unavailable.", crop)
        return _fail("no_model", "Disease model unavailable", "Try again in a moment.", 503)

    batch = np.concatenate((core.to_batch(sample), core.to_batch(ImageOps.mirror(sample))))
    probs = softmax(core.model.predict(batch, verbose=0).astype("float64"))
    average = probs.mean(axis=0)
    order = average.argsort()[::-1]
    top = order[0]
    key = core.CLASSES[top]
    if key == core.BACKGROUND:
        if match:
            return _species_result(match, "The disease model couldn’t isolate a clear leaf.", crop)
        return _fail("no_leaf", "No clear leaf found", "Fill the frame with one leaf for the disease scan.")
    plant, disease = core.names(key)
    confidence = core.confidence_from_distribution(average, order)
    conflicting_species = match and crop != plant and match[1] >= SPECIES_OVERRIDE_MIN
    if confidence < DISEASE_MIN or not np.all(probs.argmax(axis=1) == top) or conflicting_species:
        if match:
            reason = ("The disease model didn’t produce a reliable result for this photo." if crop
                      else "This likely plant is outside PlantSathi’s disease dataset.")
            return _species_result(match, reason, crop)
        return _fail("uncertain_leaf", "No reliable match",
                     "This may be outside PlantSathi’s disease dataset. " + " ".join(_RETAKE))
    about, steps, prevent = core.CURES.get(key, core.HEALTHY)
    alternatives = [dict(zip(("plant", "disease"), core.names(core.CLASSES[i])),
                         confidence=round(float(average[i]) * 100, 1))
                    for i in order[1:4] if core.CLASSES[i] != core.BACKGROUND]
    return dict(ok=True, plant=plant, disease=disease, healthy=key.endswith("healthy"),
                confidence=confidence, is_guess=False, about=about, steps=steps,
                prevent=prevent, alternatives=alternatives, result_type="disease",
                health_status="healthy" if key.endswith("healthy") else "diseased"), 200
