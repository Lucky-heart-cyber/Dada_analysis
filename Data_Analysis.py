import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Task 1: Load and Explore the Dataset
# -------------------------------------------------

# Load the dataset (You can replace with your own CSV file path)
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(url)

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Check data types and missing values
print("\nDataset Info:")
print(df.info())

print("\nMissing values in each column:")
print(df.isnull().sum())

# Clean dataset (drop rows with missing values, if any)
df = df.dropna()

# -------------------------------------------------
# Task 2: Basic Data Analysis


print("\nBasic Statistics:")
print(df.describe())


grouped = df.groupby("species")["petal_length"].mean()
print("\nAverage Petal Length per Species:")
print(grouped)

print("\nInteresting Findings:")
print("→ Setosa species tend to have smaller petal lengths compared to Versicolor and Virginica.")
print("→ Virginica species have the largest petals on average.")


# Task 3: 


plt.figure(figsize=(6,4))
plt.plot(df["petal_length"], label="Petal Length", color="blue")
plt.title("Line Chart - Petal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length")
plt.legend()
plt.show()

# 2️⃣ Bar Chart (Average petal length per species)
plt.figure(figsize=(6,4))
grouped.plot(kind="bar", color="green")
plt.title("Bar Chart - Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.show()

# 3️⃣ Histogram (Petal length distribution)
plt.figure(figsize=(6,4))
plt.hist(df["petal_length"], bins=20, color="orange", edgecolor="black")
plt.title("Histogram - Petal Length Distribution")
plt.xlabel("Petal Length")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter Plot (Sepal length vs. Petal length)
plt.figure(figsize=(6,4))
plt.scatter(df["sepal_length"], df["petal_length"], color="red")
plt.title("Scatter Plot - Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.show()
