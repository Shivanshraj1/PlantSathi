<p align="center">
  <img src="assets/banner.svg" alt="PlantSathi. Aapke Paudhon Ka Smart Saathi. It's your PlantSathi that u requires more than your jeevansathi" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/TensorFlow-EfficientNetB4-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow EfficientNetB4">
  <img src="https://img.shields.io/badge/Flask-backend-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/Tailwind_CSS-frontend-06B6D4?logo=tailwindcss&logoColor=white" alt="Tailwind CSS">
</p>

<p align="center">
  <a href="https://shivansh11-plantsathi.hf.space/"><img src="https://img.shields.io/badge/Live_Demo-Open_PlantSathi-2ea44f?style=for-the-badge&logo=huggingface&logoColor=white" alt="Live demo"></a>
</p>

## Glimpses

<p align="center">
  <img src="assets/Planthome.png" alt="PlantSathi home page" width="80%">
</p>
<p align="center">
  <img src="assets/Scan.png" alt="PlantSathi leaf scan and result" width="80%">
</p>

Plants cannot say "I am not well". They show it through their leaves. **It's your PlantSathi that u requires more than your jeevansathi.**

PlantSathi reads a leaf photo and tells you what plant it is, whether it is healthy or sick, how sure it is, and what you can do to help it.

## Why I built it
Agriculture is the backbone of India. Millions of families depend on their crops, and a plant disease that is noticed late can destroy a season's work. Many farmers and home gardeners cannot reach an expert quickly.

We built PlantSathi as our B.Tech CSE (AI/ML) minor project at Dev Bhoomi Uttarakhand University to make a first check easy: take a photo of a leaf, and get the likely disease and simple steps to act on.
## How to use
1. Take a clear photo of one leaf, front side up, in daylight
2. Upload it on the page
3. Read the result and the treatment steps
4. Tap **Save plant** to keep it in "My garden"

## Features
- Detects 26 diseases and healthy leaves across 14 crops (39 classes including a "background" class)
- Shows a confidence score and the next most likely matches
- Gives simple treatment and prevention steps for every disease
- Suggests species from a second, CPU-based Pl@ntNet-300K model for dry or unsupported leaves when the match is strong enough.
- Shows the species match score separately from a disease result. Blurry or inconclusive uploads get retake guidance.
- Animated leaf scanner, result card and error messages
- Light and dark theme, works on phones
- "My garden" saves your scans in your own browser only. No account needed.

## Plants it knows
Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell pepper, Potato, Raspberry, Soybean, Squash, Strawberry and Tomato.

## How it works
1. The browser sends your photo to a Flask API
2. The backend checks sharpness and leaf colour, and runs species recognition. Dry or unsupported leaves can receive a species-only result.
3. The photo is resized to 160x160 RGB and passed to an EfficientNetB4 model (transfer learning)
4. The model output goes through softmax to give the confidence score
5. The result is matched with disease and treatment information and shown on the page

## Tech stack
| Part | Tools |
| --- | --- |
| Model | TensorFlow / Keras, EfficientNetB4, trained in Google Colab |
| Backend | Python, Flask, Pillow, NumPy |
| Frontend | One HTML file, Tailwind CSS, vanilla JavaScript, inline SVG animation |

## Model results
- **95.95% test accuracy** on the held-out split of the training dataset
- The dataset is a PlantVillage-based set with augmentation. Its photos are clean, single leaves on plain backgrounds, and the split was made after augmentation, so similar images can appear in both train and test.
- So this number is likely higher than real-world accuracy. It has not been measured on field photos yet.

## Honest limitations
- The disease classifier covers the 14 crops above. A separate 1,081-species model can suggest a plant identity, but a match score is not a calibrated probability or a diagnosis.
- The model was not trained on non-leaf images (faces, objects). The non-leaf checks are simple rules, so some bad photos may get through.
- Treatment text is general advice and has no dosages. Always read the product label and ask a local agriculture officer before spraying.

## Run it on your computer
1. Install **Python 3.12** (TensorFlow does not support the newest Python versions yet)
2. Download this repo and put the trained model file `plant_disease_recog_model_sr.keras` next to `app.py`
3. Open a terminal in the project folder and run:

       py -3.12 -m venv venv
       venv\Scripts\activate
       pip install -r requirements.txt
       python app.py

   On Mac or Linux, use `python3.12 -m venv venv` and `source venv/bin/activate`.
4. Wait for `[PlantSathi] model loaded`, then open http://localhost:5000

## Project files
| File | What it is |
| --- | --- |
| `app.py` | Flask backend: image checks, model prediction, treatment data |
| `index.html` | The whole website in one file |
| `assets/banner.svg` | Animated header used in this README |
| `requirements.txt` | Python packages |

---

<p align="center"><b>Made with love ❤️</b></p>

<p align="center">
  <a href="https://github.com/Shivanshraj1"><img src="https://img.shields.io/badge/GitHub-Shivanshraj1-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://linkedin.com/in/shivansh-rajput"><img src="https://img.shields.io/badge/LinkedIn-Shivansh_Rajput-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"></a>
</p>
