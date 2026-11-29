
"""PlantSathi backend. Run:  python app.py   (needs plant_disease_recog_model_sr.keras next to it)."""
import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE, "plant_disease_recog_model_sr.keras"))
GREEN_MIN = float(os.environ.get("GREEN_MIN", 0.08))  # min share of leaf-coloured pixels
BLUR_MIN = float(os.environ.get("BLUR_MIN", 12.0))    # min Laplacian variance (sharpness)
IMG_SIZE = (160, 160)                                 # IMG_SIZE from the notebook

# Same order as `train_dataset.class_names` in the notebook (alphabetical folder names).
CLASSES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Background_without_leaves', 'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___Northern_Leaf_Blight',
    'Corn___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy',
]
BACKGROUND = "Background_without_leaves"

# key -> (what it is, [treatment steps], prevention). Check labels / ask your local agriculture officer for doses.
CURES = {
 'Apple___Apple_scab': ("A fungus that leaves olive-green to black scabby spots on leaves and fruit, worst in cool, wet spring weather.",
   ["Rake up and destroy fallen leaves and infected fruit.", "Spray mancozeb, captan or sulfur from green-tip, repeating every 7-10 days while it stays wet.", "Prune the crown open so leaves dry quickly."],
   "Choose scab-resistant varieties and clear leaf litter every autumn."),
 'Apple___Black_rot': ("A fungus that causes purple-ringed leaf spots (frogeye), rotting fruit and cankers on branches.",
   ["Cut out cankers and dead wood, and burn them.", "Remove mummified fruit from the tree and the ground.", "Spray captan or a copper fungicide from bloom, every 10-14 days."],
   "Prune in dry weather and avoid wounding the bark."),
 'Apple___Cedar_apple_rust': ("A fungus that spends part of its life on juniper or cedar and causes bright yellow-orange spots on apple leaves.",
   ["Remove nearby juniper or cedar galls if you can.", "Spray myclobutanil or mancozeb from pink bud, every 7-10 days for about a month.", "Pick off badly spotted leaves."],
   "Plant rust-resistant apple varieties and keep junipers away from the orchard."),
 'Cherry___Powdery_mildew': ("A fungus that coats young leaves with white powder and can curl or stunt new shoots.",
   ["Spray sulfur or potassium bicarbonate at the first white patches, every 7-10 days.", "Prune out infected shoots and open the canopy for airflow.", "Hold back extra nitrogen fertiliser, which pushes soft growth."],
   "Water at the base, not over the leaves, and give trees room."),
 'Corn___Cercospora_leaf_spot Gray_leaf_spot': ("A fungus that makes long, rectangular grey-tan lesions between the leaf veins, common in warm, humid fields.",
   ["Spray a strobilurin + triazole fungicide (azoxystrobin + propiconazole) when lesions reach the upper leaves.", "Plough crop residue under after harvest.", "Rotate with a non-cereal crop such as soybean or pulses."],
   "Use resistant hybrids and avoid planting corn after corn."),
 'Corn___Common_rust': ("A fungus that forms powdery brown-red pustules on both sides of the leaf.",
   ["Spray a triazole or strobilurin fungicide if pustules appear early and spread fast.", "Scout weekly from knee-high stage.", "Keep fields free of volunteer corn."],
   "Plant resistant hybrids and sow early."),
 'Corn___Northern_Leaf_Blight': ("A fungus that causes long, cigar-shaped grey-green lesions that join up and scorch the leaf.",
   ["Spray azoxystrobin or propiconazole at tasseling if lesions are climbing the plant.", "Bury residue after harvest.", "Rotate away from corn for at least a year."],
   "Use resistant hybrids and avoid dense planting."),
 'Grape___Black_rot': ("A fungus that causes brown leaf spots with dark edges and shrivels berries into hard black mummies.",
   ["Remove mummified berries and infected canes and destroy them.", "Spray mancozeb or myclobutanil from bud break until about 4 weeks after bloom.", "Open the canopy so clusters dry fast after rain."],
   "Clear mummies every winter and train vines for airflow."),
 'Grape___Esca_(Black_Measles)': ("A wood-rot disease that causes tiger-stripe leaf patterns and spotted berries. It has no chemical cure.",
   ["Cut out dead or dying arms and remove badly affected vines.", "Seal large pruning wounds with a wound paste.", "Burn infected wood, do not leave it in the vineyard."],
   "Prune in dry weather and avoid large wounds."),
 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': ("A fungus that makes dark, angular spots on older leaves and can drop them early.",
   ["Spray copper oxychloride or mancozeb every 10-14 days.", "Remove and destroy infected leaves.", "Thin the canopy to improve airflow."],
   "Water at the base and keep weeds down."),
 'Orange___Haunglongbing_(Citrus_greening)': ("A bacterial disease spread by the Asian citrus psyllid. It causes blotchy yellow leaves and bitter, lopsided fruit. There is no cure.",
   ["Remove and destroy infected trees so the bacteria cannot spread.", "Control psyllids with neem oil or an insecticide advised locally.", "Report the case to your local agriculture department."],
   "Plant only certified disease-free saplings and scout new flushes for psyllids."),
 'Peach___Bacterial_spot': ("A bacterial disease that causes small, dark, angular leaf spots and a shot-hole look as the spots drop out.",
   ["Spray copper early in the season, as advised locally.", "Prune to open the tree and remove infected twigs.", "Avoid overhead watering."],
   "Choose tolerant varieties and avoid excess nitrogen."),
 'Pepper,_bell___Bacterial_spot': ("A bacterial disease that causes water-soaked leaf spots that turn brown and can raise scabby spots on fruit.",
   ["Spray a copper bactericide mixed with mancozeb every 7-10 days.", "Remove infected plants and debris.", "Do not handle plants while they are wet."],
   "Use clean seed, rotate for 2-3 years and water at the base."),
 'Potato___Early_blight': ("A fungus that makes brown spots with target-like rings, starting on the oldest leaves.",
   ["Spray mancozeb or chlorothalonil every 7-10 days.", "Remove the lowest infected leaves.", "Feed and irrigate evenly, since stressed plants get it worse."],
   "Rotate crops and use certified seed tubers."),
 'Potato___Late_blight': ("A fast-moving water mould that causes dark, greasy patches with white fuzz underneath. It can wipe out a field in days.",
   ["Act now: cut and destroy infected plants, do not compost them.", "Spray metalaxyl + mancozeb or cymoxanil every 5-7 days in humid weather.", "Harvest in dry weather and do not store tubers that look spotted."],
   "Use resistant varieties, hill soil well and avoid overhead watering."),
 'Squash___Powdery_mildew': ("A fungus that coats leaves with white powder, weakening the plant and cutting yield.",
   ["Spray sulfur, neem oil or potassium bicarbonate every 7 days.", "Remove badly covered leaves.", "Give plants full sun and space."],
   "Plant resistant varieties and avoid crowding."),
 'Strawberry___Leaf_scorch': ("A fungus that makes purple spots with brown centres that merge and make leaves look scorched.",
   ["Remove infected leaves after harvest.", "Spray captan or myclobutanil as advised locally.", "Water at the base."],
   "Renew old beds and plant resistant cultivars."),
 'Tomato___Bacterial_spot': ("A bacterial disease that makes small, dark, greasy spots on leaves and rough scabs on fruit.",
   ["Spray copper plus mancozeb every 7-10 days.", "Remove infected leaves and do not work among wet plants.", "Switch to drip irrigation."],
   "Use clean seed and rotate away from tomato and pepper for 2 years."),
 'Tomato___Early_blight': ("A fungus that causes brown spots with ring patterns on older leaves, then yellowing and leaf drop.",
   ["Remove lower leaves that touch the soil.", "Spray chlorothalonil or mancozeb every 7-10 days.", "Mulch and stake plants to keep leaves off the ground."],
   "Rotate crops and water at the base."),
 'Tomato___Late_blight': ("A water mould that causes large, greasy grey-brown patches on leaves and firm brown rot on fruit. It spreads very fast.",
   ["Remove and destroy infected plants right away, do not compost.", "Spray chlorothalonil, copper or metalaxyl + mancozeb every 5-7 days.", "Keep leaves dry and pick healthy fruit early."],
   "Use resistant varieties and avoid planting near potatoes."),
 'Tomato___Leaf_Mold': ("A fungus that shows pale yellow patches on top of the leaf and olive-grey mould underneath, common in humid, closed spaces.",
   ["Open vents or space plants out to cut humidity.", "Remove infected leaves.", "Spray chlorothalonil or copper if it keeps spreading."],
   "Water in the morning and choose resistant varieties."),
 'Tomato___Septoria_leaf_spot': ("A fungus that makes many small round spots with grey centres and dark edges, starting on the lower leaves.",
   ["Strip infected lower leaves and destroy them.", "Spray chlorothalonil, copper or mancozeb every 7-10 days.", "Mulch to stop soil splash."],
   "Rotate for 2 years and avoid overhead watering."),
 'Tomato___Spider_mites Two-spotted_spider_mite': ("Tiny sap-sucking mites that cause pale stippling and fine webbing, worst in hot, dry weather.",
   ["Wash the undersides of leaves with a strong jet of water.", "Spray insecticidal soap or neem oil every 5-7 days.", "Use a miticide such as abamectin only if the attack is severe."],
   "Keep plants well watered and avoid dusty, drought-stressed conditions."),
 'Tomato___Target_Spot': ("A fungus that causes brown spots with concentric rings on leaves and fruit.",
   ["Remove infected leaves and fallen debris.", "Spray chlorothalonil or azoxystrobin every 7-10 days.", "Stake plants and prune for airflow."],
   "Rotate crops and water at the base."),
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus': ("A virus spread by whiteflies. It curls and yellows leaves and stunts the plant. There is no cure.",
   ["Pull out and destroy infected plants.", "Control whiteflies with yellow sticky traps and neem oil.", "Cover seedlings with fine insect net."],
   "Plant resistant varieties and keep weeds, which host whiteflies, under control."),
 'Tomato___Tomato_mosaic_virus': ("A virus that causes a mottled light and dark green pattern and distorted leaves. It has no cure and spreads by touch.",
   ["Remove and destroy infected plants.", "Wash hands and tools with soap or a 10% bleach solution.", "Do not handle tomatoes after touching tobacco."],
   "Use certified seed and resistant varieties."),
}
HEALTHY = ("No sign of disease on this leaf. Keep up what you are doing.",
   ["Water at the base in the morning and keep leaves dry.", "Feed with balanced fertiliser or compost as the crop needs.", "Check leaves weekly, including the undersides, so problems are caught early."],
   "Remove fallen leaves and keep tools clean.")

ODD = {  # folder names that need a friendlier label
    "Cercospora_leaf_spot Gray_leaf_spot": "Gray leaf spot (Cercospora)", "Esca_(Black_Measles)": "Esca (Black measles)",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf blight (Isariopsis)", "Haunglongbing_(Citrus_greening)": "Citrus greening (Huanglongbing)",
    "Spider_mites Two-spotted_spider_mite": "Spider mites", "Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus",
    "Tomato_mosaic_virus": "Mosaic virus"}


def names(key):
    plant, disease = key.split("___")
    plant = "Bell pepper" if plant.startswith("Pepper") else plant.replace("_", " ")
    return plant, "Healthy" if disease == "healthy" else ODD.get(disease, disease.replace("_", " "))


# ---------- model ----------
model = None


def load_model():
    global model
    m = tf.keras.models.load_model(MODEL_PATH, compile=False)
    # Training used a sigmoid head, but Keras computed the loss on the pre-sigmoid logits (softmax CE).
    # So the true class probabilities are softmax(logits). Drop the sigmoid to read the logits directly.
    m.layers[-1].activation = tf.keras.activations.linear
    m.predict(np.zeros((1, *IMG_SIZE, 3), "float32"), verbose=0)  # warm-up
    model = m


def to_batch(img):
    """Match the notebook's 160 x 160 RGB input, without additional normalisation."""
    resized = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype="float32")[None]


def confidence_from_distribution(probs, order):
    """Return a conservative confidence estimate, not an overconfident raw softmax score.

    Softmax confidence alone can be high for a plant outside the training classes. Including
    the gap to the runner-up makes close calls visibly lower and never reports 100%.
    """
    top = float(probs[order[0]])
    runner_up = float(probs[order[1]])
    margin = max(0.0, top - runner_up)
    estimate = 100.0 * (0.55 * top + 0.45 * margin)
    return round(float(np.clip(estimate, 1.0, 98.0)), 1)


def leaf_checks(img):
    """Cheap sanity checks. Returns (green_share, sharpness)."""
    h, s, v = [np.asarray(c, "float32") / 255 for c in img.convert("HSV").split()]
    green = float(((h >= 45 / 360) & (h <= 170 / 360) & (s >= .15) & (v >= .12)).mean())  # green..yellow-green hues
    g = np.asarray(img.convert("L"), "float32")
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return green, float(lap.var())


# ---------- web ----------
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


def fail(code, title, message, status=422):
    return jsonify(ok=False, code=code, title=title, message=message), status


@app.errorhandler(413)
def too_big(_):
    return fail("too_big", "Photo is too large", "Choose an image under 12 MB.", 413)


@app.get("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.get("/api/info")
def info():
    crops = sorted({names(k)[0] for k in CLASSES if k != BACKGROUND})
    return jsonify(crops=crops, diseases=len(CURES))


@app.post("/api/predict")
def predict():
    if model is None:
        return fail("no_model", "Model not loaded", f"Put {os.path.basename(MODEL_PATH)} next to app.py and restart.", 503)
    f = request.files.get("image")
    if not f:
        return fail("no_file", "No photo received", "Choose a leaf photo and try again.", 400)
    try:
        img = ImageOps.exif_transpose(Image.open(f.stream)).convert("RGB")
    except Exception:
        return fail("bad_file", "Can't read this file", "Upload a JPG, PNG or WebP photo.", 400)
    green, sharp = leaf_checks(img)
    if green < GREEN_MIN:
        return fail("not_leaf", "This doesn't look like a leaf",
                    "I couldn't find enough leaf colour. Photograph one leaf up close, in daylight.")
    if sharp < BLUR_MIN:
        return fail("blurry", "Photo is too blurry", "Hold steady, tap to focus on the leaf and try again.")

    logits = model.predict(to_batch(img), verbose=0)[0].astype("float64")
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    order = probs.argsort()[::-1]
    top = int(order[0])
    key = CLASSES[top]

    if key == BACKGROUND:
        return fail("no_leaf", "No leaf found", "I only see background. Fill the frame with a single leaf.")
    plant, disease = names(key)
    about, steps, prevent = CURES.get(key, HEALTHY)
    confidence = confidence_from_distribution(probs, order)
    is_guess = confidence < 65.0
    if is_guess:
        about = ("This is the closest match among the crops PlantSathi knows, but the leaf may be a different plant or disease. "
                 "Compare the symptoms before using any treatment. " + about)
        steps = ["Retake one close, well-lit photo of a single leaf, including both sides if possible.",
                 "Compare the visible spots, colour and leaf shape with a trusted local source.",
                 "Ask a local agriculture officer before applying a spray based on this estimate."]
        prevent = "This is a tentative match. Do not treat the result as a diagnosis until it is verified."
    alts = [dict(zip(("plant", "disease"), names(CLASSES[i])), confidence=round(float(probs[i]) * 100, 1))
            for i in order[1:4] if CLASSES[i] != BACKGROUND]
    return jsonify(ok=True, plant=plant, disease=disease, healthy=key.endswith("healthy"),
                   confidence=confidence, is_guess=is_guess, about=about, steps=steps, prevent=prevent, alternatives=alts)


try:
    load_model()
    print(f"[PlantSathi] model loaded: {MODEL_PATH}")
except Exception as e:  # server still starts so the page loads and shows a clear message
    print(f"[PlantSathi] could not load model ({e}). Put the .keras file next to app.py.")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
