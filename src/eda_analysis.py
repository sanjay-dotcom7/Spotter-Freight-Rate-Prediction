
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------
# 1. Load dataset
# ----------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(ROOT, "train-test.csv")
OUTPUT_DIR = os.path.join(ROOT, "eda_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

sns.set_theme(style="whitegrid")

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())

# ----------------------------------
# 2. Missing value analysis
# ----------------------------------

print("\n========== MISSING VALUES ==========")
missing = df.isnull().sum()
print(missing[missing > 0])

plt.figure(figsize=(10, 5))
missing[missing > 0].sort_values().plot(
    kind="bar", color="steelblue"
)
plt.title("Missing Values by Column")
plt.xlabel("Columns")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_missing_values.png"), dpi=300)
plt.show()

# ----------------------------------
# 3. Target variable distribution
# ----------------------------------

plt.figure(figsize=(10, 5))
sns.histplot(df["posted_rate"].dropna(), bins=50, kde=True)
plt.title("Distribution of Freight Rates")
plt.xlabel("Posted Rate")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_rate_distribution.png"), dpi=300)
plt.show()

# ----------------------------------
# 4. Correlation heatmap
# ----------------------------------

numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

plt.figure(figsize=(12, 8))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_correlation_heatmap.png"), dpi=300)
plt.show()

# ----------------------------------
# 5. Average rate by equipment
# ----------------------------------

equipment_rate = df.groupby("equipment")["posted_rate"].mean().sort_values()

print("\n========== AVERAGE RATE BY EQUIPMENT ==========")
print(equipment_rate)

plt.figure(figsize=(8, 5))
sns.barplot(
    x=equipment_rate.index,
    y=equipment_rate.values
)
plt.title("Average Freight Rate by Equipment")
plt.xlabel("Equipment Type")
plt.ylabel("Average Posted Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_equipment_rate.png"), dpi=300)
plt.show()

# ----------------------------------
# 6. Monthly average freight rate
# ----------------------------------

df["month"] = df["date"].dt.month

monthly_rate = df.groupby("month")["posted_rate"].mean()

print("\n========== MONTHLY AVERAGE RATE ==========")
print(monthly_rate)

plt.figure(figsize=(10, 5))
sns.lineplot(
    x=monthly_rate.index,
    y=monthly_rate.values,
    marker="o"
)
plt.title("Monthly Average Freight Rate")
plt.xlabel("Month")
plt.ylabel("Average Posted Rate")
plt.xticks(range(1, 11))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_monthly_rate.png"), dpi=300)
plt.show()

# ----------------------------------
# 7. Distance vs freight rate
# ----------------------------------

sample = df.sample(min(5000, len(df)), random_state=42)

plt.figure(figsize=(10, 5))
sns.scatterplot(
    data=sample,
    x="distance",
    y="posted_rate",
    alpha=0.5
)
plt.title("Distance vs Freight Rate")
plt.xlabel("Distance (Miles)")
plt.ylabel("Posted Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_distance_vs_rate.png"), dpi=300)
plt.show()

# ----------------------------------
# 8. Freight rate by equipment
# ----------------------------------

plt.figure(figsize=(9, 5))
sns.boxplot(
    data=df,
    x="equipment",
    y="posted_rate"
)
plt.title("Freight Rate Distribution by Equipment")
plt.xlabel("Equipment Type")
plt.ylabel("Posted Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "07_equipment_boxplot.png"), dpi=300)
plt.show()

# ----------------------------------
# 9. Save EDA summary
# ----------------------------------

summary = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values,
    "Data Type": df.dtypes.astype(str).values
})

summary.to_csv(
    os.path.join(OUTPUT_DIR, "eda_summary.csv"),
    index=False
)

print("\nEDA completed successfully!")
print("All graphs saved in:", OUTPUT_DIR)
