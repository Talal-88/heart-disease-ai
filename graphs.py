import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("heart.csv")

# Drop patientid if exists
if "patientid" in df.columns:
    df = df.drop("patientid", axis=1)

# -----------------------------
# FIGURE 1: Target Distribution
# -----------------------------
plt.figure()
df["target"].value_counts().plot(kind="bar")
plt.title("Distribution of Heart Disease Classes")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Count")
plt.xticks(rotation=0)

plt.savefig("figure1.png")
plt.show()


# -----------------------------
# FIGURE 2: Age Distribution
# -----------------------------
plt.figure()
plt.hist(df["age"], bins=20)
plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.savefig("figure2.png")
plt.show()


# -----------------------------
# FIGURE 3: Cholesterol Distribution
# -----------------------------
plt.figure()
plt.hist(df["serumcholestrol"], bins=20)
plt.title("Cholesterol Distribution")
plt.xlabel("Cholesterol Level")
plt.ylabel("Frequency")

plt.savefig("figure3.png")
plt.show()

print("Graphs generated and saved successfully!")