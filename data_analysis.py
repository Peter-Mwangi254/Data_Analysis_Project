import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    print("=== Ubuntu Data Analysis Tool ===")
    print("Exploring the Iris Dataset\n")

    try:
        # Load the Iris dataset
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df["species"] = [iris.target_names[i] for i in iris.target]

        # Display first few rows
        print("Preview of the dataset:")
        print(df.head(), "\n")

        # Check for missing values
        print("Missing values in the dataset:")
        print(df.isnull().sum(), "\n")

        # Basic statistics
        print("Basic statistics:")
        print(df.describe(), "\n")

        # Grouping example: average petal length per species
        group_mean = df.groupby("species")["petal length (cm)"].mean()
        print("Average Petal Length per Species:")
        print(group_mean, "\n")

        # ------------------- VISUALIZATIONS -------------------

        # 1️⃣ Line Chart – Simulated trend over index
        plt.figure(figsize=(8, 5))
        plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
        plt.plot(df.index, df["petal length (cm)"], label="Petal Length", color="orange")
        plt.title("Line Chart: Sepal vs Petal Length Trend")
        plt.xlabel("Index")
        plt.ylabel("Length (cm)")
        plt.legend()
        plt.show()

        # 2️⃣ Bar Chart – Average Petal Length per Species
        plt.figure(figsize=(6, 4))
        sns.barplot(x=group_mean.index, y=group_mean.values, palette="viridis")
        plt.title("Bar Chart: Average Petal Length per Species")
        plt.xlabel("Species")
        plt.ylabel("Average Petal Length (cm)")
        plt.show()

        # 3️⃣ Histogram – Distribution of Sepal Length
        plt.figure(figsize=(6, 4))
        plt.hist(df["sepal length (cm)"], bins=20, color="green", edgecolor="black")
        plt.title("Histogram: Sepal Length Distribution")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Frequency")
        plt.show()

        # 4️⃣ Scatter Plot – Sepal Length vs Petal Length
        plt.figure(figsize=(6, 4))
        sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species", palette="cool")
        plt.title("Scatter Plot: Sepal vs Petal Length by Species")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Petal Length (cm)")
        plt.legend()
        plt.show()

        print("Analysis complete! Visualizations displayed successfully.")

    except FileNotFoundError:
        print("✗ Error: Dataset file not found.")
    except Exception as e:
        print(f"✗ An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
