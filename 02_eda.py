from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_FILE = Path("Concrete_Cleaned.csv")
if not DATA_FILE.exists():
    raise FileNotFoundError("Run 01_prepare_data.py first.")

df = pd.read_csv(DATA_FILE)
print("Shape:", df.shape)
print("\nSummary statistics:\n", df.describe().round(2))
print("\nMissing values:\n", df.isna().sum())

# Histograms
df.hist(figsize=(14, 10), bins=20, edgecolor="black")
plt.suptitle("Distributions of Concrete Dataset Features", y=1.02)
plt.tight_layout()
plt.savefig("eda_histograms.png", dpi=300, bbox_inches="tight")
plt.show()

# Correlation heatmap
plt.figure(figsize=(11, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

# Input features versus target
features = [c for c in df.columns if c != "Concrete_Strength"]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for feature, ax in zip(features, axes.flat):
    sns.scatterplot(data=df, x=feature, y="Concrete_Strength", alpha=0.6, ax=ax)
    ax.set_title(f"{feature} vs Strength")
plt.tight_layout()
plt.savefig("eda_scatterplots.png", dpi=300, bbox_inches="tight")
plt.show()

# Boxplots for possible unusual values. Do not automatically remove outliers.
plt.figure(figsize=(14, 6))
sns.boxplot(data=df[features], orient="h")
plt.title("Input Feature Boxplots")
plt.tight_layout()
plt.savefig("eda_feature_boxplots.png", dpi=300, bbox_inches="tight")
plt.show()
