import pandas as pd
import numpy as np

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("Student.csv")
print("Original Data:\n", df)

# -------------------------------
# 2. Preprocessing
# -------------------------------
print("\nMissing Values:\n", df.isnull())

df.fillna(df.mean(numeric_only=True), inplace=True)
df.drop_duplicates(inplace=True)

print("\nAfter Preprocessing:\n", df)

# -------------------------------
# 3. Outlier Detection (IQR)
# -------------------------------
Q1 = df["Weight"].quantile(0.25)
Q3 = df["Weight"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Weight"] >= lower) & (df["Weight"] <= upper)]

print("\nAfter Removing Outliers:\n", df)

# -------------------------------
# 4. Statistics
# -------------------------------
print("\nMean:\n", df.mean())
print("\nStd Dev:\n", df.std())
print("\nPercentiles:\n", df.quantile([0.25, 0.5, 0.75]))

# -------------------------------
# 5. Frequency Distribution
# -------------------------------
print("\nFrequency:\n", df["Weight"].value_counts())
print("\nGrouped Frequency:\n", pd.cut(df["Weight"], bins=5).value_counts())

# -------------------------------
# 6. Data Manipulation
# -------------------------------
print("\nSummary:\n", df.describe())
print("\nSorted:\n", df.sort_values(by="Weight"))
print("\nSubset:\n", df[["Age", "Weight"]])

df2 = pd.DataFrame({"Age":[18,19,20], "Grade":["A","B","A"]})
print("\nMerged:\n", pd.merge(df, df2, on="Age", how="left"))

# -------------------------------
# 7. Normal Curve
# -------------------------------
from scipy.stats import norm

mean = df["Weight"].mean()
std = df["Weight"].std()

x = np.linspace(df["Weight"].min(), df["Weight"].max(), 100)
y = norm.pdf(x, mean, std)

import matplotlib.pyplot as plt
plt.figure()
plt.plot(x, y)
plt.title("Normal Curve")
plt.show()

# -------------------------------
# 8. Hypothesis Testing (t-test)
# -------------------------------
from scipy.stats import ttest_1samp

t_stat, p = ttest_1samp(df["Weight"], 65)
print("\nt-test p-value:", p)

# -------------------------------
# 9. Chi-Square
# -------------------------------
from scipy.stats import chi2_contingency

df["Category"] = ["Low" if w < 65 else "High" for w in df["Weight"]]
table = pd.crosstab(df["Category"], df["Age"])

chi2, p, dof, exp = chi2_contingency(table)
print("Chi-square p-value:", p)

# -------------------------------
# 10. ANOVA
# -------------------------------
from scipy.stats import f_oneway

g1 = df[df["Age"] < 20]["Weight"]
g2 = df[df["Age"] >= 20]["Weight"]

f, p = f_oneway(g1, g2)
print("ANOVA p-value:", p)

# -------------------------------
# 11. Linear Regression
# -------------------------------
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

X = df[["Height"]]
y = df["Weight"]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

print("MAE:", mean_absolute_error(y, y_pred))
print("MSE:", mean_squared_error(y, y_pred))

# -------------------------------
# 12. Visualization (Matplotlib)
# -------------------------------
import matplotlib.pyplot as plt

plt.figure()
plt.hist(df["Weight"])
plt.title("Histogram")
plt.show()

plt.figure()
plt.scatter(df["Height"], df["Weight"])
plt.title("Scatter")
plt.show()

# -------------------------------
# 13. Visualization (Seaborn)
# -------------------------------
import seaborn as sns

sns.boxplot(data=df)
plt.title("Boxplot")
plt.show()

sns.heatmap(df.corr(), annot=True)
plt.title("Heatmap")
plt.show()
