import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv("student.csv")
print(df)
# df.info()
# df.describe()

df.fillna(df.mean(numeric_only=True), inplace=True)
df.drop_duplicates(inplace=True)

#Outlier Detection (IQR METHOD)

Q1=df["Weight"].quantile(0.25)
Q3=df["Weight"].quantile(0.75)

IQR = Q3 - Q1

lower= Q1-1.5*IQR
upper=Q3+1.5*IQR

#Remove Outlier

df_clean=df[(df["Weight"]>=lower)&(df["Weight"]<=upper)]
print("\nAfter removing outliers:")
print(df_clean)



#visualisation

plt.hist(df_clean["Weight"])
plt.xlabel("Age")
plt.ylabel("Weight")
plt.title("Age Vs Weight")
plt.show()

#scatterplot
plt.scatter(df_clean["Age"],df_clean["Weight"])
plt.xlabel("Age")
plt.ylabel("Weight")
plt.title("Age vs Weight")
plt.show()


#boxplot
sns.boxplot(x=df_clean["Weight"])
plt.title("Boxplot of Weight")
plt.show()



















