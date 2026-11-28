"""
Customer Segmentation using K-Means.
Run from the project folder: python src/segment_customers.py
Outputs are saved in the outputs/ folder.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customers.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

numeric_features = ["Age", "AnnualIncome", "AnnualSpend",
                    "StoreVisitsPerMonth", "OrdersPerYear"]
categorical_features = ["Gender", "CityTier"]

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# Four clusters are used as a clear beginner-friendly starting point.
model = Pipeline([
    ("preprocess", preprocessor),
    ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=10))
])

df["Segment"] = model.fit_predict(df[numeric_features + categorical_features])

# Create readable segment descriptions based on average behavior.
profile = df.groupby("Segment").agg(
    Customers=("CustomerID", "count"),
    AverageAge=("Age", "mean"),
    AverageIncome=("AnnualIncome", "mean"),
    AverageAnnualSpend=("AnnualSpend", "mean"),
    AverageVisitsPerMonth=("StoreVisitsPerMonth", "mean"),
    AverageOrdersPerYear=("OrdersPerYear", "mean")
).round(1)

def describe(row):
    if row["AverageAnnualSpend"] >= df["AnnualSpend"].quantile(.70) and row["AverageVisitsPerMonth"] >= df["StoreVisitsPerMonth"].median():
        return "High-value loyal customers"
    if row["AverageVisitsPerMonth"] < df["StoreVisitsPerMonth"].median():
        return "Low-engagement customers"
    if row["AverageAnnualSpend"] < df["AnnualSpend"].median():
        return "Budget-conscious customers"
    return "Regular customers"

profile["SegmentName"] = profile.apply(describe, axis=1)
name_map = profile["SegmentName"].to_dict()
df["SegmentName"] = df["Segment"].map(name_map)

df.to_csv(OUT / "customer_segments.csv", index=False)
profile.to_csv(OUT / "segment_summary.csv")

# PCA projection for a 2D visualization.
X = model.named_steps["preprocess"].transform(df[numeric_features + categorical_features])
X = X.toarray() if hasattr(X, "toarray") else X
coords = PCA(n_components=2, random_state=42).fit_transform(X)

plt.figure(figsize=(9, 6))
for segment in sorted(df["Segment"].unique()):
    mask = df["Segment"].to_numpy() == segment
    plt.scatter(coords[mask, 0], coords[mask, 1], label=name_map[segment], alpha=.7)
plt.title("Customer Segments (PCA view)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "customer_segments.png", dpi=160)
plt.close()

print("Segmentation complete!")
print(f"Files saved in: {OUT}")
print("\\nSegment summary:")
print(profile.to_string())
