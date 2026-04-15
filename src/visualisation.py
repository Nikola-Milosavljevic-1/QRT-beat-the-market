import pandas as pd
import numpy as np


X_train = pd.read_csv("X_train_9xQjqvZ.csv")
y_train = pd.read_csv("y_train_Ppwhaz8.csv")
X_test = pd.read_csv("X_test_1zTtEnD.csv")


# print(X_train.shape)
# print(X_train.head())
# print(X_train.dtypes)

# print(y_train.shape)
# print(y_train.head())
# print(y_train.dtypes)

y_bin = (y_train['target'] > 0 ).astype(int)

print("=== Équilibre des classes ===")
print(y_bin.value_counts())
print(f"% positifs : {y_bin.mean():.4f}")

print("\n Valeurs manquantes X_train")
missing = X_train.isnull().sum()
print(missing[missing > 0])

print("\n Stats descriptives RET ")
ret_cols = [f'RET_{i}' for i in range (1, 32)]
print(X_train[ret_cols].describe().round(4))

print("\n Nombre d'allocations uniques ")
print(X_train['ALLOCATION'].nunique())

print("\n Nombre de dates uniques ")
print(X_train['TS'].nunique())

print("\n Distribution du GROUP ")
print(X_train['GROUP'].value_counts())