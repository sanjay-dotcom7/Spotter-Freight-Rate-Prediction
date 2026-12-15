
import pandas as pd
import matplotlib.pyplot as plt
import os

# Project directory
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(ROOT, "december_predictions.csv")
OUTPUT_DIR = os.path.join(ROOT, "eda_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load predictions
df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"])

# Sort by date
df = df.sort_values("date")

# Calculate summary
average_rate = df["predicted_rate"].mean()
minimum_rate = df["predicted_rate"].min()
maximum_rate = df["predicted_rate"].max()

print("DECEMBER FREIGHT RATE SUMMARY")
print("--------------------------------")
print(f"Total predictions : {len(df)}")
print(f"Average rate      : ${average_rate:.2f}")
print(f"Minimum rate      : ${minimum_rate:.2f}")
print(f"Maximum rate      : ${maximum_rate:.2f}")

# Create chart
plt.figure(figsize=(12, 6))

plt.plot(
    df["date"],
    df["predicted_rate"],
    marker="o",
    linewidth=2,
    markersize=5,
    label="Predicted Freight Rate"
)

# Average rate reference line
plt.axhline(
    average_rate,
    linestyle="--",
    linewidth=1.5,
    label=f"Average Rate: ${average_rate:.2f}"
)

plt.title(
    "Daily Freight Rate Prediction - December 2025",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Date", fontsize=11)
plt.ylabel("Predicted Freight Rate ($)", fontsize=11)

plt.xticks(
    df["date"],
    df["date"].dt.strftime("%d"),
    rotation=0
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

# Save chart
output_path = os.path.join(
    OUTPUT_DIR,
    "december_prediction_chart.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nChart saved successfully:", output_path)
