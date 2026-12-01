# %% Cell 1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# %% Cell 2
data = pd.read_csv("daily_weather.csv")
data.head()

# %% Cell 3
df.shape

# %% Cell 4
data.info()

# %% Cell 5
data.describe()

# %% Cell 6
data.isnull().sum()

# %% Cell 7
data = data.drop("number", axis=1)

# %% Cell 8
before_rows = data.shape[0]

data = data.dropna()

after_rows = data.shape[0]

print("Rows before cleaning:", before_rows)
print("Rows after cleaning:", after_rows)
print("Deleted rows:", before_rows - after_rows)

# %% Cell 9
correlation = data.corr(numeric_only=True)

plt.figure(figsize=(10, 8))
plt.imshow(correlation, interpolation="nearest")
plt.colorbar()

plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# %% Cell 10
clean_data = data.copy()

clean_data["high_humidity_label"] = (
    clean_data["relative_humidity_3pm"] > 24.99
).astype(int)

clean_data[["relative_humidity_3pm", "high_humidity_label"]].head()

# %% Cell 11
morning_features = [
    "air_pressure_9am",
    "air_temp_9am",
    "avg_wind_direction_9am",
    "avg_wind_speed_9am",
    "max_wind_direction_9am",
    "max_wind_speed_9am",
    "rain_accumulation_9am",
    "rain_duration_9am",
    "relative_humidity_9am"
]

X = clean_data[morning_features]
y = clean_data["high_humidity_label"]

# %% Cell 12
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=324
)

# %% Cell 13
model = DecisionTreeClassifier(
    max_leaf_nodes=10,
    random_state=0
)

model.fit(X_train, y_train)

# %% Cell 14
y_pred = model.predict(X_test)

y_pred[:10]

# %% Cell 15
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

results.head(10)

# %% Cell 16
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100)

# %% Cell 17
cm = confusion_matrix(y_test, y_pred)

print(cm)

# %% Cell 18
print(classification_report(y_test, y_pred))

# %% Cell 19
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Low Humidity", "High Humidity"],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.show()
