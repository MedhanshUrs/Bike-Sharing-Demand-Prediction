import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np

# ----- DATA UNDERSTANDING AND VISUALIZATION -----
# Loading old dataset with issues
wrong_dataset = pd.read_csv(
    "bike_sharing_data.csv"
)
print(wrong_dataset.head(7))
print(wrong_dataset.shape)
print(wrong_dataset.columns)
print(wrong_dataset.describe())
wrong_dataset.info()

# Loading fixed dataset
dataset = pd.read_csv(
    "bike_sharing_data_fixed.csv"
)
print(dataset.head(7))
print(dataset.shape)
print(dataset.columns)
print(dataset.describe())
dataset.info()

# Assigning string values to different seasons instead of numeric values
dataset['season'] = dataset['season'].map({
    1: 'spring',
    2: 'summer',
    3: 'fall',
    4: 'winter'
})
print(dataset['season'].astype('category').value_counts())

#0 - 2018, 1 - 2019
print(dataset['yr'].astype('category').value_counts())

# Assigning string values to different months instead of numeric values
dataset['mnth'] = dataset['mnth'].map({
    1: 'Jan',
    2: 'Feb',
    3: 'Mar',
    4: 'Apr',
    5: 'May',
    6: 'Jun',
    7: 'Jul',
    8: 'Aug',
    9: 'Sep',
    10: 'Oct',
    11: 'Nov',
    12: 'Dec'
})
print(dataset['mnth'].astype('category').value_counts())

print(dataset['holiday'].astype('category').value_counts())

# Assigning string values to different weekdays instead of numeric values
dataset['weekday'] = dataset['weekday'].map({
    1: 'Mon',
    2: 'Tue',
    3: 'Wed',
    4: 'Thu',
    5: 'Fri',
    6: 'Sat',
    0: 'Sun'
})
print(dataset['weekday'].astype('category').value_counts())

print(dataset['workingday'].astype('category').value_counts())

# 1: Cloudy, few clouds, partly cloudy
# 2: Mist
# 3: Light Snow, Heavy Rain
dataset['weathersit'] = dataset['weathersit'].map({
    1: 'A',
    2: 'B',
    3: 'C'
})
print(dataset['weathersit'].astype('category').value_counts())

# ----- Data Visualization -----
# Importing libs
import matplotlib.pyplot as plt
import seaborn as sns

# Bar chart of non-working vs working day counts
#Figure 4
old_counts = wrong_dataset['workingday'].value_counts().sort_index()
fixed_counts = dataset['workingday'].value_counts().sort_index()
x = np.arange(len(old_counts))
width = 0.35
fig, ax = plt.subplots(figsize=(6, 4))
bars1 = ax.bar(
    x - width/2,
    old_counts,
    width,
    label='Old Dataset'
)
bars2 = ax.bar(
    x + width/2,
    fixed_counts,
    width,
    label='Fixed Dataset'
)
for bar in bars1:
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 2,
        f'{int(bar.get_height())}',
        ha='center',
        va='bottom'
    )

for bar in bars2:
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 2,
        f'{int(bar.get_height())}',
        ha='center',
        va='bottom'
    )
ax.set_xticks(x)
ax.set_xticklabels(['Non-Working Day', 'Working Day'])
ax.set_ylabel('Count')
ax.set_title('Non-Working vs Working Day Counts')
ax.legend()
plt.tight_layout()
plt.show()

# Temperature
# Figure 5
sns.histplot(dataset['temp'], kde=True, stat='density')
plt.show()

# Actual Temperature
"""sns.histplot(dataset['atemp'], kde=True, stat='density')
plt.show()"""

# Windspeed
# Figure 6
sns.histplot(dataset['windspeed'], kde=True, stat='density')
plt.show()

# Target Variable: Count of total rental bikes including both casual and registered
# Figure 7
sns.histplot(dataset['cnt'], kde=True, stat='density')
plt.show()

# Convert date column to datetime
dataset['dteday'] = dataset['dteday'].astype('datetime64[ns]')
dataset_categorical = dataset.select_dtypes(
    exclude=['float64', 'int64', 'datetime64[ns]']
)

print(dataset_categorical.columns)
print(dataset_categorical)

# Figures 8-10
plt.figure(figsize=(18, 5))
plt.subplot(1, 3, 1)
sns.boxplot(x='season', y='cnt', data=dataset)
plt.subplot(1, 3, 2)
sns.boxplot(x='mnth', y='cnt', data=dataset)
plt.subplot(1, 3, 3)
sns.boxplot(x='weekday', y='cnt', data=dataset)
plt.show()

# Figures 11-13
plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
sns.boxplot(x='holiday', y='cnt', data=dataset)
plt.subplot(1, 3, 2)
sns.boxplot(x='workingday', y='cnt', data=dataset)
plt.subplot(1, 3, 3)
sns.boxplot(x='weathersit', y='cnt', data=dataset)
plt.show()

# Extra
"""plt.subplot(3,3,6)
sns.boxplot(x='yr', y='cnt', data=dataset)"""

intVarList = ['casual', 'registered', 'cnt']
for var in intVarList:
    dataset[var] = dataset[var].astype('float')
#dataset.info()

dataset_numeric = dataset.select_dtypes(include=['float64'])
print(dataset_numeric.head())

"""sns.pairplot(dataset_numeric)
plt.show()"""

cor = dataset_numeric.corr()
print(cor)

# Heatmap
mask = np.array(cor)
mask[np.tril_indices_from(mask)] = False
fig, ax = plt.subplots()
fig.set_size_inches(10, 10)
sns.heatmap(
    cor,
    mask=mask,
    vmax=1,
    square=True,
    annot=True
)
plt.show()

# Removing atemp as it is highly correlated with temp
dataset.drop(['atemp'], axis=1, inplace=True)
print(dataset.head())

# ----- DATA PREPARATION -----
dataset_categorical = dataset.select_dtypes(include=['object'])
print(dataset_categorical.head())
dataset_dummies = pd.get_dummies(
    dataset_categorical,
    drop_first=True
)
# Ensuring that all dummy and numeric colums are numeric type for modelling

dataset_dummies = dataset_dummies.astype(int)
print(dataset_dummies.head())

# Dropping categorical values
dataset.drop(list(dataset_categorical.columns), axis=1, inplace=True)
print(dataset)

# Concatenating dummies with original dataset
dataset = pd.concat([dataset, dataset_dummies], axis=1)
dataset.drop(['instant', 'dteday'], axis=1, inplace=True)

print(dataset.head())

# ----- MODEL BUILDING & EVALUATION -----
from sklearn import linear_model
from sklearn.linear_model import LinearRegression

# Splitting dataframe into train and test datasets
from sklearn.model_selection import train_test_split
np.random.seed(0)
df_train, df_test = train_test_split(
    dataset,
    train_size=0.7,
    test_size=0.3,
    random_state=100
)
print(df_train)

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
# Apply scaler to all the columns except dummy variables
var = ['temp', 'hum', 'windspeed', 'casual', 'registered', 'cnt']
df_train[var] = scaler.fit_transform(df_train[var])
#print(df_train)
print(df_train.describe())

# Checking correlation coefficients to see which variables are highly correlated
"""plt.figure(figsize=(30, 30))
sns.heatmap(
    df_train.corr(),
    annot=True,
    cmap='YlGnBu'
)
plt.show()"""

# Dividing into X & Y
y_train = df_train.pop('cnt')
X_train = df_train.drop(['casual', 'registered'], axis=1)
print(X_train.head())
#np.asarray(X_train)

import statsmodels.api as sm
X_train_lm = sm.add_constant(X_train)
lr = sm.OLS(y_train, X_train_lm).fit()
print(lr.params)

lm = LinearRegression()
lm.fit(X_train, y_train)
print(lm.coef_)
print(lm.intercept_)
print(lr.summary())

# Import RFE
from sklearn.feature_selection import RFE
lm = LinearRegression()

rfe1 = RFE(estimator=lm, n_features_to_select=15)
rfe1.fit(X_train, y_train)
print(rfe1.support_)
print(rfe1.ranking_)

col1 = X_train.columns[rfe1.support_]
print(col1)

X_train_rfe1 = X_train[col1]
X_train_rfe1 = sm.add_constant(X_train_rfe1)
lm1 = sm.OLS(y_train, X_train_rfe1).fit()
print(lm1.summary())

from statsmodels.stats.outliers_influence import variance_inflation_factor
a = X_train_rfe1.drop('const', axis=1)

# Extracting VIF
vif = pd.DataFrame()
vif['Features'] = a.columns
vif['VIF'] = [
    variance_inflation_factor(a.values, i)
    for i in range(a.shape[1])
]
vif['VIF'] = round(vif['VIF'], 2)
vif = vif.sort_values(by='VIF', ascending=False)
print(vif)

lm = LinearRegression()
rfe2 = RFE(estimator=lm, n_features_to_select=6)

#Fit with 6 features
rfe2.fit(X_train, y_train)
print(rfe2.support_)
print(rfe2.ranking_)

col2 = X_train.columns[rfe2.support_]

X_train_rfe2 = X_train[col2]
X_train_rfe2 = sm.add_constant(X_train_rfe2)
lm2 = sm.OLS(y_train, X_train_rfe2).fit()
print(lm2.summary())

# Extracting VIF except for constant
b = X_train_rfe2.drop('const', axis=1)
vif1 = pd.DataFrame()
vif1['Features'] = b.columns
vif1['VIF'] = [
    variance_inflation_factor(b.values, i)
    for i in range(b.shape[1])
]
vif1['VIF'] = round(vif1['VIF'], 2)
vif1 = vif1.sort_values(by='VIF', ascending=False)
print(vif1)

y_train_cnt = lm2.predict(X_train_rfe2)

# Exploratory Residual Graph
"""fig = plt.figure()
sns.histplot(
    (y_train, y_train_cnt),
    kde=True,
    stat='density',
    bins=20
)
plt.show()"""

df_test[var] = scaler.transform(df_test[var])
print(df_test)
y_test = df_test.pop('cnt')
X_test = df_test.drop(['casual', 'registered'], axis=1)
print(X_test.head())

c = X_train_rfe2.drop('const', axis=1)
col2 = c.columns
X_test_rfe2 = X_test[col2]
X_test_rfe2 = sm.add_constant(X_test_rfe2)
print(X_test_rfe2.info())

# Figure 15
plt.figure()
sns.heatmap(
    dataset[col2].corr(),
    cmap='YlGnBu',
    annot=True
)
plt.show()

y_pred = lm2.predict(X_test_rfe2)
# Figure 16
residuals = y_test - y_pred
sns.histplot(
    residuals,
    kde=True,
    stat='density',
    bins=20
)
plt.xlabel("Residuals")
plt.title("Histogram of residuals")
plt.show()

# Figure 17
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("y_test")
plt.ylabel("y_pred")
plt.show()

from sklearn.metrics import r2_score
r2 = r2_score(y_test, y_pred)
print(r2)