from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

df = pd.read_csv(Path(__file__).resolve().parent.parent / "data.csv")
print("head - ", df.head())     #   - head() displays the first five rows.
print("shape - ", df.shape)     # - shape displays rows and columns.
print("info - ", df.info())    #  - info() displays column names and data types.
print("describe - ", df.describe())        # - describe() displays statistical information.
print()

# Check missing values
print(df.isnull().sum())

# Check duplicate records
print("Duplicates:", df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows where the balcony count is missing
df = df.dropna(subset=["Balconies"])

print(df.shape)

# perform EDA
# price distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['Balconies'], bins=30, kde=True)
plt.title('Balconies Distribution')
plt.xlabel('Balconies')
plt.ylabel('Frequency')

plt.figure(figsize=(10, 6))
sns.scatterplot(x='Balconies', y='Bedrooms', data=df)
plt.title('Balconies vs Bedrooms')
plt.xlabel('Balconies')
plt.ylabel('Bedrooms')

heatmap_columns = [
    "Balconies",
    "Bedrooms",
    "Bathrooms",
    "Floors",
    "Property_Age_Years",
    "Builtup_Area_sqft",
    "Carpet_Area_sqft",
    "Plot_Area_sqft",
    "SalePrice",
]
plt.figure(figsize=(10, 8))
sns.heatmap(
    df[heatmap_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
)
plt.title('Correlation Matrix')

#plt.show()

# Train on the fields collected by the frontend form.
feature_columns = [
    "Location_Zone",
    "Property_Type",
    "Builtup_Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Floors",
    "Furnishing_Status",
    "Property_Age_Years",
]
categorical_columns = [
    "Location_Zone",
    "Property_Type",
    "Furnishing_Status",
]
numeric_columns = [
    "Builtup_Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Floors",
    "Property_Age_Years",
]

X = df[feature_columns]
y = df["SalePrice"]
print("input features - ", X.head())
print("target variable - ", y.head())

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Check the shape of training and testing data
print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)
print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)

def make_model(regressor):
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("numeric", "passthrough", numeric_columns),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


models = {
    "Linear Regression": make_model(LinearRegression()),
    "Decision Tree": make_model(DecisionTreeRegressor(random_state=42)),
    "Random Forest": make_model(
        RandomForestRegressor(n_estimators=100, random_state=42)
    ),
}

results = {}

for name, model in models.items():
    print("\n----------------------------")
    print("Model:", name)
    print("----------------------------")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
    }

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

results_df = pd.DataFrame(results).T
print("\n========== MODEL COMPARISON ==========")
print(results_df)

best_model_name = results_df["RMSE"].idxmin()
best_model = models[best_model_name]
print("\nBest Model:", best_model_name)

model_path = Path(__file__).resolve().parent.parent / "model.pkl"
joblib.dump(best_model, model_path)
print("\nBest model saved successfully as model.pkl")


