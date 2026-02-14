import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
#train split the data


df= pd.read_csv('insurance.csv')


'''#display first few rows of the dataframe
print(df.head())
#display summary statistics of the dataframe
print(df.describe())
print(df.info())
print(df.shape)
print(df.duplicated().sum())
'''

# Check for missing values
# print(df.isnull().sum())
#drop null values
df = df.dropna()
'''
print(df.isnull().sum().sum())
print(df.shape)'''


'''#numerical feature histograms
numeric__cols=['age', 'bmi', 'bloodpressure', 'children', 'claim']
df[numeric__cols].hist(bins=15, figsize=(15, 10),color='blue', edgecolor='black')
plt.suptitle('Histograms of Numeric Features', fontsize=16)
plt.show()
'''

#categorical feature count plots 
'''categorical_cols=['gender','diabetic', 'smoker', 'region']
plt.figure(figsize=(15, 10))    
for i, col in enumerate(categorical_cols):
    plt.subplot(2, 2, i+1)
    df[col].value_counts().plot(kind='bar',color=plt.cm.Set2.colors)
    plt.title(f'Count of {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
plt.tight_layout()
plt.show()'''
'''#smoker clain analysis
df.groupby(['gender','smoker'])['claim'].mean().round(2)
sns.barplot(data=df, x='gender', y='claim', hue='smoker', palette='Set2')
plt.title('Average Claim Amount by Gender and Smoking Status')
plt.xlabel('Gender')
plt.ylabel('Average Claim Amount')                  
plt.show()

#diabetic vs non-diabetic claim analysis
df.groupby(['gender','diabetic'])['claim'].mean().round(2)
sns.barplot(data=df, x='gender',y='claim', hue='diabetic', palette='Set3')
plt.title('Average Claim Amount by Diabetic Status')
plt.xlabel('Diabetic Status')
plt.ylabel('Average Claim Amount')
plt.show()
# diabetic by region claim analysis
df.groupby(['region','diabetic'])['claim'].mean().round(2)
sns.barplot(data=df, x='region', y='claim', hue='diabetic', palette='Set1')
plt.title('Average Claim Amount by Region and Diabetic Status') 
plt.xlabel('Region')
plt.ylabel('Average Claim Amount')
plt.show()
'''
# print(df['children'].value_counts())
#pivot table for diabetics vs claim
pivot_table=df.pivot_table(values='claim',index='diabetic', columns='region', aggfunc=np.mean).round(2)
# print(pivot_table)# it is not tat important for claim
# sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap='YlGnBu')
# plt.title('Average Claim Amount by Diabetic Status and Region')
# plt.xlabel('Region')
# plt.ylabel('Diabetic Status')
# plt.show()
# correlation between numerical features
# correlation_matrix = df[['age', 'bmi', 'bloodpressure', 'children', 'claim']].corr()
# sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
# plt.title('Correlation Matrix of Numerical Features')     
# plt.show()


# # scatter plot of age based on gender vs claim 
# sns.scatterplot(data=df, x='age', y='claim', hue='gender')
# plt.title('Age vs Claim Amount by Gender')
# plt.xlabel('Age')
# plt.ylabel('Claim Amount')
# plt.show()
#************************************ end of exploratory data analysis


#data pre processing
# =========================
# FULL CORRECTED TRAINING CODE
# - Fixes region encoder bug
# - Fixes SettingWithCopy issue
# - Fixes scaling leakage (split BEFORE scaling)
# - Uses OneHotEncoder for categoricals (better than LabelEncoder for ML)
# - Trains + compares models safely
# - Saves ONE final pipeline: best_pipeline.pkl (use directly on raw inputs)
# =========================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from xgboost import XGBRegressor

# -------------------------
# 0) Columns
# -------------------------
target_col = "claim"
feature_cols = ["age", "gender", "bmi", "bloodpressure", "diabetic", "children", "smoker", "region"]

numeric_features = ["age", "bmi", "bloodpressure", "children"]
categorical_features = ["gender", "diabetic", "smoker", "region"]

# -------------------------
# 1) Prepare X, y
# -------------------------
print(df.columns)

X = df[feature_cols].copy()
y = df[target_col].copy()

print(X.head())

# -------------------------
# 2) Train/Test Split (BEFORE scaling -> no leakage)
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# -------------------------
# 3) Preprocessing (safe & production-ready)
#    - Numeric: impute + scale
#    - Categorical: impute + one-hot
# -------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

# -------------------------
# 4) Evaluation Helper
# -------------------------
def evaluate_pipeline(pipe, X_test, y_test):
    y_pred = pipe.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    return {
        "R2 Score": r2,
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse
    }

results = {}
best_objects = {}  # store fitted pipelines by name

# -------------------------
# 5) Linear Regression (Pipeline)
# -------------------------
print("*****************************Linear Regression Performance:")
lr_pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", LinearRegression())
])
lr_pipe.fit(X_train, y_train)
results["Linear Regression"] = evaluate_pipeline(lr_pipe, X_test, y_test)
best_objects["Linear Regression"] = lr_pipe
print("Linear regression trained successfully")

# -------------------------
# 6) Polynomial Regression
#    NOTE: Polynomial on one-hot expanded features can get huge fast,
#    so we keep it small and use Ridge to stabilize.
# -------------------------
print("\n*****************************Polynomial Regression Performance:")
poly_degree = 2

poly_pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
    ("model", Ridge(alpha=1.0, random_state=42))
])
poly_pipe.fit(X_train, y_train)
results[f"Polynomial Regression (degree={poly_degree})"] = evaluate_pipeline(poly_pipe, X_test, y_test)
best_objects[f"Polynomial Regression (degree={poly_degree})"] = poly_pipe
print("Polynomial regression trained successfully")

# -------------------------
# 7) Random Forest + GridSearch
# -------------------------
print("\n*****************************Random Forest Regressor Performance:")
rf_pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", RandomForestRegressor(random_state=42))
])

rf_params = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}

rf_grid = GridSearchCV(
    estimator=rf_pipe,
    param_grid=rf_params,
    cv=5,
    n_jobs=-1,
    verbose=2
)
rf_grid.fit(X_train, y_train)
best_rf_pipe = rf_grid.best_estimator_
results["Random Forest Regressor"] = evaluate_pipeline(best_rf_pipe, X_test, y_test)
best_objects["Random Forest Regressor"] = best_rf_pipe
print("Random Forest trained successfully", rf_grid.best_params_)

# -------------------------
# 8) SVR + GridSearch
# -------------------------
print("\n*****************************Support Vector Regressor Performance:")
svr_pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", SVR())
])

svr_params = {
    "model__kernel": ["linear", "rbf"],
    "model__C": [0.1, 1, 10],
    "model__gamma": ["scale", "auto"]
}

svr_grid = GridSearchCV(
    estimator=svr_pipe,
    param_grid=svr_params,
    cv=5,
    n_jobs=-1,
    verbose=2
)
svr_grid.fit(X_train, y_train)
best_svr_pipe = svr_grid.best_estimator_
results["Support Vector Regressor"] = evaluate_pipeline(best_svr_pipe, X_test, y_test)
best_objects["Support Vector Regressor"] = best_svr_pipe
print("SVR trained successfully", svr_grid.best_params_)

# -------------------------
# 9) XGBoost + GridSearch
# -------------------------
print("\n*****************************XGBoost Regressor Performance:")
xgb_pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", XGBRegressor(
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1
    ))
])

xgb_params = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 6],
    "model__learning_rate": [0.01, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0]
}

xgb_grid = GridSearchCV(
    estimator=xgb_pipe,
    param_grid=xgb_params,
    cv=5,
    n_jobs=-1,
    verbose=2
)
xgb_grid.fit(X_train, y_train)
best_xgb_pipe = xgb_grid.best_estimator_
results["XGBoost Regressor"] = evaluate_pipeline(best_xgb_pipe, X_test, y_test)
best_objects["XGBoost Regressor"] = best_xgb_pipe
print("XGBoost trained successfully", xgb_grid.best_params_)

# -------------------------
# 10) Compare + Save Best
# -------------------------
results_df = pd.DataFrame.from_dict(results, orient="index").sort_values(by="R2 Score", ascending=False)
print("\nModel Performance Comparison:")
print(results_df)

best_model_name = results_df["R2 Score"].idxmax()
best_pipeline = best_objects[best_model_name]
best_r2 = results_df.loc[best_model_name, "R2 Score"]

print(f"\nBest Model: {best_model_name} with R2 Score: {best_r2:.4f}")

joblib.dump(best_pipeline, "best_pipeline.pkl")
print(f"Top model '{best_model_name}' saved successfully as best_pipeline.pkl")

# Optional: also save results table
joblib.dump(results_df, "model_results.pkl")
print("Saved model results as model_results.pkl")

# =========================
# HOW TO USE LATER:
# loaded = joblib.load("best_pipeline.pkl")
# preds = loaded.predict(new_df_with_same_columns)
# =========================
