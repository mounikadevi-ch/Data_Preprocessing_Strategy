# ============================================================
# Data Preprocessing and Feature Engineering Strategy Project
# Dataset: Titanic
# Author: Your Name
# ============================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import PCA

# ------------------------------------------------------------
# STEP 1: Load Dataset
# ----------------------------------------------------------
df = pd.read_csv("titanic.csv")
print("=" * 60)
print("First Five Rows")
print(df.head())

# ------------------------------------------------------------
# STEP 2: Dataset Information
# ------------------------------------------------------------
print("\nDataset Information")
print(df.info())

print("\nShape:", df.shape)

print("\nColumn Names")
print(df.columns)

print("\nDescriptive Statistics")
print(df.describe())

# ------------------------------------------------------------
# STEP 3: Missing Values
# ------------------------------------------------------------
print("\nMissing Values")
print(df.isnull().sum())

plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()

# ------------------------------------------------------------
# STEP 4: Handle Missing Values
# ------------------------------------------------------------

# Age → Median
age_imputer = SimpleImputer(strategy="median")
df["Age"] = age_imputer.fit_transform(df[["Age"]])

# Embarked → Most Frequent
embarked_imputer = SimpleImputer(strategy="most_frequent")
df["Embarked"] = embarked_imputer.fit_transform(df[["Embarked"]]).ravel()

# Cabin → Drop
if "Cabin" in df.columns:
    df.drop("Cabin", axis=1, inplace=True)

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# ------------------------------------------------------------
# STEP 5: Remove Duplicate Records
# ------------------------------------------------------------
duplicates = df.duplicated().sum()
print("\nDuplicate Rows:", duplicates)

df.drop_duplicates(inplace=True)

print("Shape After Removing Duplicates:", df.shape)

# ------------------------------------------------------------
# STEP 6: Outlier Detection
# ------------------------------------------------------------

plt.figure(figsize=(8,4))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outliers")
plt.show()

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

print("\nShape After Removing Outliers")
print(df.shape)

# ------------------------------------------------------------
# STEP 7: Feature Engineering
# ------------------------------------------------------------

# Family Size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Age Groups
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0,12,20,40,60,100],
    labels=["Child","Teen","Adult","MiddleAge","Senior"]
)

# ------------------------------------------------------------
# STEP 8: Label Encoding
# ------------------------------------------------------------
encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])

# ------------------------------------------------------------
# STEP 9: One Hot Encoding
# ------------------------------------------------------------

df = pd.get_dummies(df, columns=["Embarked", "AgeGroup"], drop_first=True)

# ------------------------------------------------------------
# STEP 10: Drop Unnecessary Columns
# ------------------------------------------------------------

columns_to_drop = ["PassengerId", "Name", "Ticket"]

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# ------------------------------------------------------------
# STEP 11: Feature Scaling
# ------------------------------------------------------------

scaler = StandardScaler()

numerical_columns = ["Age", "Fare", "FamilySize"]

df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

# ------------------------------------------------------------
# STEP 12: Correlation Heatmap
# ------------------------------------------------------------

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# ------------------------------------------------------------
# STEP 13: Feature Selection
# ------------------------------------------------------------

X = df.drop("Survived", axis=1)
y = df["Survived"]

selector = SelectKBest(score_func=chi2, k=5)

X_positive = X.copy()

# chi2 requires non-negative values
X_positive = X_positive - X_positive.min()

X_selected = selector.fit_transform(X_positive, y)

selected_columns = X.columns[selector.get_support()]

print("\nSelected Features")
print(selected_columns)

# ------------------------------------------------------------
# STEP 14: PCA
# ------------------------------------------------------------

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_selected)

print("\nPCA Shape")
print(X_pca.shape)

# ------------------------------------------------------------
# STEP 15: Visualization
# ------------------------------------------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df["Age"], bins=20)
plt.title("Age Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=y)
plt.title("PCA Visualization")
plt.show()

# ------------------------------------------------------------
# STEP 16: Save Clean Dataset
# ------------------------------------------------------------

df.to_csv("cleaned_titanic.csv", index=False)

print("\nCleaned dataset saved as cleaned_titanic.csv")

print("\nProject Completed Successfully!")