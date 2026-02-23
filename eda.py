import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('default')

# Load CSV
df = pd.read_csv("ecommerce.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nColumn Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Convert date column
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

# Fill missing discount with 0
df["discount"] = df["discount"].fillna(0)

# Drop rows with missing price or quantity
df.dropna(subset=["price", "quantity"], inplace=True)

print("Data cleaned successfully!")

# Create revenue column
df["revenue"] = df["price"] * df["quantity"] * (1 - df["discount"]/100)

print(df.head())

print("\nDescriptive Statistics:")
print(df.describe())

print("\nCategory Distribution:")
print(df["category"].value_counts())

print("\nRegion Distribution:")
print(df["region"].value_counts())

# Revenue Distribution
plt.figure()
plt.hist(df["revenue"], bins=30)
plt.title("Revenue Distribution")
plt.xlabel("Revenue")
plt.ylabel("Frequency")
plt.show()

# Category Distribution
plt.figure()
df["category"].value_counts().plot(kind="bar")
plt.title("Category Distribution")
plt.xlabel("Category")
plt.ylabel("Count")
plt.show()

# Monthly Trend
df["month"] = df["order_date"].dt.to_period("M")
monthly_revenue = df.groupby("month")["revenue"].sum()

plt.figure()
monthly_revenue.plot()
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.show()

# Top Products
top_products = (
    df.groupby("product_name")["revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
)

print("\nTop 5 Products by Revenue:")
print(top_products)

# Top Customers
top_customers = (
    df.groupby("customer_name")["revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Customers by Spending:")
print(top_customers)

# Revenue by Region
region_revenue = (
    df.groupby("region")["revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nRevenue by Region:")
print(region_revenue)

# Revenue by Category
category_revenue = (
    df.groupby("category")["revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nRevenue by Category:")
print(category_revenue)

# Scatter Plot
plt.figure()
plt.scatter(df["age"], df["revenue"])
plt.title("Age vs Revenue")
plt.xlabel("Age")
plt.ylabel("Revenue")
plt.show()

# Save processed file
df.to_csv("processed_ecommerce_data.csv", index=False)

print("\nProcessed file saved successfully!")