<<<<<<< HEAD
# Food Calorie Estimator — Pattern Recognition

A Python/Flask project using hand-crafted HSV histogram, HOG and LBP image features, KNN and SVM classifiers, and K-Means clustering. No pretrained networks or transfer learning are used.

## Requirements
- Python 3.10+
- Food-101 dataset downloaded separately
- Completed nutrition CSV (all values must be sourced and cited)

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r backend/requirements.txt
```

Download Food-101 from https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/ and extract it so these paths exist:
```
data/food-101/images/
data/food-101/meta/train.txt
data/food-101/meta/test.txt
```
The project reads only these 12 classes: pizza, sushi, french_fries, ice_cream, donuts, waffles, caesar_salad, fried_rice, omelette, edamame, spaghetti_bolognese, hamburger.

Fill `data/nutrition/calories_table.csv` for every class. Required columns: `kcal_per_100g`, `default_serving_g`, `source_url`. Use USDA FoodData Central (https://fdc.nal.usda.gov/) and cite the exact food entry used. **Training is intentionally blocked while any row is blank.** Do not invent nutrition values.

## Run
```bash
cd backend
python app.py
```
Open http://127.0.0.1:5000. From Overview, check the dataset, then train. Training is computationally expensive because it extracts features from the subset and performs GridSearchCV.

## API
- `GET /api/status`
- `GET /api/metrics`
- `POST /api/train`
- `POST /api/predict-image` (multipart: `file`, `model`, optional `grams`)
- `POST /api/validate` (JSON: `model`, `n`)
- `GET /api/history.csv`
- `POST /api/reset` (JSON: `wipe_models` boolean)

## Important interpretation
- Classification metrics evaluate food class recognition, not calorie estimation.
- Image-only calorie estimation cannot infer portion mass. The user supplies grams or the system uses a clearly identified default serving.
- K-Means metrics (Silhouette, ARI, NMI) evaluate clusters; K-Means does not produce a supervised class confidence.
- Food-101 labels contain some noise. The dataset is academic-use imagery; retain dataset attribution and review its terms.
- Results are approximate educational estimates, not dietary or medical advice.

## Output files
Training creates `artifacts/models/`, `artifacts/processed/`, and `artifacts/metrics.json`. Do not commit the dataset or generated artifacts to the source ZIP.

## Team workflow
Use GitHub branches and commits so each member's work is visible. Keep the dataset, artifacts, virtual environment and caches out of version control.
=======
# FoodCalorieEstimator
>>>>>>> 9b2d2b06aa89935078e5af14181b55c12ae7bcc8
# Pattern-Recognition-Project
