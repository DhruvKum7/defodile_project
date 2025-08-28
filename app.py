from flask import Flask, render_template, request
import os
import numpy as np
import pandas as pd
from urllib.parse import urlparse

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix  # sparse combine (memory-safe)

app = Flask(__name__)

# ---------- Load CSV safely (works regardless of where you run Flask) ----------
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "recipe_final (1).csv")
data = pd.read_csv(CSV_PATH)

from urllib.parse import quote, urlparse

def gs_to_https(u: str) -> str:
    u = (u or "").strip()
    if u.startswith("gs://"):
        # gs://bucket/path -> https://firebasestorage.googleapis.com/v0/b/bucket/o/path?alt=media
        no_gs = u.replace("gs://", "", 1)
        bucket, path = no_gs.split("/", 1)
        return f"https://firebasestorage.googleapis.com/v0/b/{bucket}/o/{quote(path, safe='')}?alt=media"
    return u

def is_http(u: str) -> bool:
    try:
        p = urlparse(u)
        return p.scheme in ("http", "https") and bool(p.netloc)
    except:
        return False

# Convert + fallback
data["image_url"] = (
    data["image_url"].fillna("").astype(str).str.strip()
    .apply(gs_to_https)
    .apply(lambda u: u if is_http(u) else "https://placehold.co/600x400?text=No+Image")
)


# ---------- Basic cleanup ----------
# Ensure required columns exist
REQUIRED_COLS = [
    "recipe_name", "ingredients_list", "image_url",
    "calories", "fat", "carbohydrates", "protein", "cholesterol", "sodium", "fiber"
]
missing = [c for c in REQUIRED_COLS if c not in data.columns]
if missing:
    raise ValueError(f"CSV is missing required columns: {missing}")

# Fill NA and strip text columns used by vectorizer / template
data["ingredients_list"] = data["ingredients_list"].fillna("").astype(str).str.strip()
data["image_url"] = data["image_url"].fillna("").astype(str).str.strip()

# Numeric columns and order (used by scaler)
NUM_COLS = ["calories", "fat", "carbohydrates", "protein", "cholesterol", "sodium", "fiber"]

# ---------- Vectorize ingredients (sparse) ----------
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",  # optional; remove if you want exact matching
    max_features=5000      # cap vocab to control memory (tune as needed)
)
X_ingredients = vectorizer.fit_transform(data["ingredients_list"])

# ---------- Scale numeric features ----------
scaler = StandardScaler().fit(data[NUM_COLS])  # fit on DataFrame with column names
X_numerical = scaler.transform(data[NUM_COLS])  # returns ndarray

# Convert numeric to sparse and combine with text features (avoid toarray())
X_numerical_sparse = csr_matrix(X_numerical)
X_combined = hstack([X_numerical_sparse, X_ingredients], format="csr")

# ---------- Train KNN on combined features ----------
knn = NearestNeighbors(n_neighbors=20, metric="euclidean")
knn.fit(X_combined)

def is_http_url(u: str) -> bool:
    try:
        p = urlparse(str(u).strip())
        return p.scheme in ("http", "https") and bool(p.netloc)
    except Exception:
        return False

def recommend_recipes(input_features):
    """
    input_features: [calories, fat, carbohydrates, protein, cholesterol, sodium, fiber, ingredients(str)]
    """
    # Build a one-row DataFrame so scaler sees the same column names (fixes the warning)
    numeric_dict = {k: float(v) for k, v in zip(NUM_COLS, input_features[:7])}
    x_num_df = pd.DataFrame([numeric_dict], columns=NUM_COLS)
    x_num_scaled = scaler.transform(x_num_df)                 # ndarray
    x_num_scaled_sparse = csr_matrix(x_num_scaled)            # make it sparse

    # Vectorize the ingredients text (sparse)
    x_ingr = vectorizer.transform([str(input_features[7])])

    # Combine (still sparse)
    x_query = hstack([x_num_scaled_sparse, x_ingr], format="csr")

    # Query neighbors
    dists, idx = knn.kneighbors(x_query)
    recs = data.iloc[idx[0]].copy()

    # Sanitize/patch image URLs so the template never breaks
    recs["image_url"] = recs["image_url"].apply(
        lambda u: u if is_http_url(u) else "https://placehold.co/600x400?text=No+Image"
    )

    # Return only needed fields
    return recs[["recipe_name", "ingredients_list", "image_url"]].head(5)

# Optional: truncate helper passed to Jinja
def truncate(text, length):
    text = str(text)
    return text if len(text) <= length else text[:length] + "..."

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Parse inputs safely
        def f(name): return float(request.form.get(name, "0") or 0)
        calories = f("calories")
        fat = f("fat")
        carbohydrates = f("carbohydrates")
        protein = f("protein")
        cholesterol = f("cholesterol")
        sodium = f("sodium")
        fiber = f("fiber")
        ingredients = (request.form.get("ingredients") or "").strip()

        input_features = [calories, fat, carbohydrates, protein, cholesterol, sodium, fiber, ingredients]
        recommendations = recommend_recipes(input_features)
        return render_template(
            "index.html",
            recommendations=recommendations.to_dict(orient="records"),
            truncate=truncate
        )
    return render_template("index.html", recommendations=[])

if __name__ == "__main__":
    # For local dev only
    app.run(debug=True)
