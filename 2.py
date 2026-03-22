data = {
    "Name": ["kunal", "uday", "lalit", "naresh"],
    "Age": [21, 24, 22, 23],
    "Marks": [85, 75, 95, 285]   # 285 = outlier 🔥
}

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df=pd.DataFrame(data)
print("Original Data \n")
print(df)

#missing values

print("Missing Values \n")
print(df.isnull().sum())

#remove duplicates
df.drop_duplicates(inplace=True)

#Outlier Detection

Q1=df["Marks"].quantile(0.25)
Q3=df["Marks"].quantile(0.75)

IQR=Q3-Q1

lower=Q1-1.5*IQR
upper=Q3+1.5*IQR

df_clean=df[(df["Marks"]>=lower) & (df["Marks"]<=upper)]

print("After Removing Outlier\n")
print(df_clean)

#visualization
plt.hist(df_clean["Marks"])
plt.title("Marks Distribution")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.show()
