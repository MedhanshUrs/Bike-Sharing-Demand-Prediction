import pandas as pd

# Load dataset
dataset = pd.read_csv("bike_sharing_data.csv")

print(dataset[['dteday', 'weekday', 'holiday', 'workingday']].head(7))

# Convert dates
dataset['dteday'] = pd.to_datetime(
    dataset['dteday'],
    format="%d-%m-%Y"
)

# Fix weekday column
# Mon=1...Sat=6, Sun=0
dataset['weekday'] = dataset['dteday'].dt.weekday + 1
dataset['weekday'] = dataset['weekday'] % 7

# Fix workingday column
dataset['workingday'] = (
    (dataset['weekday'].isin([1, 2, 3, 4, 5])) &
    (dataset['holiday'] == 0)
).astype(int)

# Convert date back to "DD-MM-YYYY" format
dataset['dteday'] = dataset['dteday'].dt.strftime("%d-%m-%Y")

# Save back to CSV (new file to avoid overwriting original)
dataset.to_csv(
    "Internship_2/bike_sharing_data_fixed.csv",
    index=False
)

print(dataset[['dteday', 'weekday', 'holiday', 'workingday']].head(7))