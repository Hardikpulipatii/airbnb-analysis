import pandas as pd

df = pd.read_csv("C:/Users/hardi/Downloads/listings.csv")

# cleaning
df.drop(columns=['neighbourhood_group'], inplace=True)
df.drop(columns=['license'], inplace=True)

df['price'] = df['price'].fillna(df['price'].median())
df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
df['host_name'] = df['host_name'].fillna("Unknown")

df['last_review'] = pd.to_datetime(df['last_review'])


# feature engineering
df['estimated_revenue'] = df['price'] * df['availability_365']

df['review_year'] = df['last_review'].dt.year
df['review_month'] = df['last_review'].dt.month

# ======================
# EDA (Exploratory Data Analysis)
# ======================

# Analysis 1: Top Neighbourhoods by Revenue

top_areas = df.groupby('neighbourhood')['estimated_revenue'] \
              .sum() \
              .sort_values(ascending=False) \
              .head(10)

print(top_areas)

#Visualization
import matplotlib.pyplot as plt

top_areas.plot(kind='bar')

plt.title("Top 10 Neighbourhoods by Revenue")
plt.xlabel("Neighbourhood")
plt.ylabel("Estimated Revenue")
plt.xticks(rotation=45)

plt.show()

# Analysis 2: Revenue by Room Type

room_revenue = df.groupby('room_type')['estimated_revenue'] \
                 .sum() \
                 .sort_values(ascending=False)

print(room_revenue)

# Visualization for Analysis 2: Revenue by Room Type

room_revenue.plot(kind='bar')

plt.title("Revenue by Room Type")
plt.xlabel("Room Type")
plt.ylabel("Estimated Revenue")

plt.show()

# Analysis 3: Price vs Number of Reviews

plt.scatter(df['price'], df['number_of_reviews'])

plt.title("Price vs Number of Reviews")
plt.xlabel("Price")
plt.ylabel("Number of Reviews")

plt.show()

# Analysis 4: Correlation Heatmap

import seaborn as sns

# select only numeric columns
numeric_df = df.select_dtypes(include=['float64', 'int64'])

# create heatmap
sns.heatmap(numeric_df.corr(), annot=True)

plt.title("Correlation Heatmap")

plt.show()

# final check
print(df.isnull().sum())
print(df['last_review'].dtype)
print(df[['price', 'availability_365', 'estimated_revenue']].head())
print(df[['last_review', 'review_year', 'review_month']].head())