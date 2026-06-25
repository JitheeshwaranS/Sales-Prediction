import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/advertising.csv")
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="TV",
    y="Sales"
)
plt.title("TV Advertising vs Sales")
plt.savefig("results/tv_sales.png")
print("Graph saved successfully!")
plt.show()