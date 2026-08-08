# ============================================================
# RESTAURANT DATA SCIENCE ANALYSIS PROJECT
# Cognifyz - Level 2 & Level 3 Tasks
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_FOLDER = Path(__file__).resolve().parent

print("=" * 70)
print("RESTAURANT DATA SCIENCE ANALYSIS")
print("=" * 70)

print("\nProject Folder:")
print(PROJECT_FOLDER)


# ============================================================
# 2. FIND DATASET AUTOMATICALLY
# ============================================================

csv_files = list(PROJECT_FOLDER.glob("*.csv"))

if len(csv_files) == 0:
    print("\nERROR: No CSV file found!")
    print("Please keep your Dataset.csv in the same folder as this Python file.")
    raise SystemExit

# Prefer Dataset.csv if available
dataset_file = None

for file in csv_files:
    if file.name.lower().replace(" ", "") == "dataset.csv":
        dataset_file = file
        break

# If Dataset.csv is not found, use first CSV
if dataset_file is None:
    dataset_file = csv_files[0]

print("\nDataset found:")
print(dataset_file.name)


# ============================================================
# 3. LOAD DATASET
# ============================================================

try:
    df = pd.read_csv(dataset_file)

except Exception as e:
    print("\nERROR while reading dataset:")
    print(e)
    raise SystemExit


print("\nDataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())


# ============================================================
# 4. CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()

print("\nColumns available in dataset:")
print(df.columns.tolist())


# ============================================================
# 5. BASIC DATA INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("BASIC DATA INFORMATION")
print("=" * 70)

print("\nNumber of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# 6. REMOVE DUPLICATES
# ============================================================

duplicate_count = df.duplicated().sum()

print("\nDuplicate Rows:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates()
    print("Duplicates removed.")

print("\nDataset Shape after cleaning:")
print(df.shape)


# ============================================================
# 7. CONVERT IMPORTANT COLUMNS TO NUMERIC
# ============================================================

numeric_columns = [
    "Aggregate rating",
    "Votes",
    "Price range"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")


# ============================================================
# 8. LEVEL 2 - TASK 2
# PRICE RANGE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("LEVEL 2 - TASK 2")
print("PRICE RANGE ANALYSIS")
print("=" * 70)


if "Price range" in df.columns:

    # --------------------------------------------------------
    # Most Common Price Range
    # --------------------------------------------------------

    price_counts = df["Price range"].value_counts().sort_index()

    print("\nNumber of Restaurants by Price Range:")
    print(price_counts)

    most_common_price = price_counts.idxmax()

    print("\nMost Common Price Range:")
    print(most_common_price)

    print("Number of Restaurants:")
    print(price_counts.max())


    # --------------------------------------------------------
    # Average Rating for Each Price Range
    # --------------------------------------------------------

    if "Aggregate rating" in df.columns:

        average_rating_price = (
            df.groupby("Price range")["Aggregate rating"]
            .mean()
            .round(3)
        )

        print("\nAverage Rating for Each Price Range:")
        print(average_rating_price)


        # Highest Average Rating
        highest_rating_price = average_rating_price.idxmax()
        highest_rating = average_rating_price.max()

        print("\nPrice Range with Highest Average Rating:")
        print(highest_rating_price)

        print("Highest Average Rating:")
        print(round(highest_rating, 3))


# ============================================================
# 9. LEVEL 2 - TASK 3
# FEATURE ENGINEERING
# ============================================================

print("\n" + "=" * 70)
print("LEVEL 2 - TASK 3")
print("FEATURE ENGINEERING")
print("=" * 70)


# ------------------------------------------------------------
# Restaurant Name Length
# ------------------------------------------------------------

if "Restaurant Name" in df.columns:

    df["Restaurant Name Length"] = (
        df["Restaurant Name"]
        .fillna("")
        .astype(str)
        .str.len()
    )

    print("\nRestaurant Name Length feature created.")


# ------------------------------------------------------------
# Address Length
# ------------------------------------------------------------

if "Address" in df.columns:

    df["Address Length"] = (
        df["Address"]
        .fillna("")
        .astype(str)
        .str.len()
    )

    print("Address Length feature created.")


# ------------------------------------------------------------
# Table Booking Encoding
# ------------------------------------------------------------

if "Has Table booking" in df.columns:

    df["Table Booking Encoded"] = (
        df["Has Table booking"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "yes": 1,
            "no": 0
        })
    )

    print("Table Booking Encoded feature created.")


# ------------------------------------------------------------
# Online Delivery Encoding
# ------------------------------------------------------------

if "Has Online delivery" in df.columns:

    df["Online Delivery Encoded"] = (
        df["Has Online delivery"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "yes": 1,
            "no": 0
        })
    )

    print("Online Delivery Encoded feature created.")


print("\nNew Features:")
new_features = [
    "Restaurant Name Length",
    "Address Length",
    "Table Booking Encoded",
    "Online Delivery Encoded"
]

for feature in new_features:
    if feature in df.columns:
        print("-", feature)


# ============================================================
# 10. TABLE BOOKING ANALYSIS
# ============================================================

if "Has Table booking" in df.columns:

    print("\n" + "=" * 70)
    print("TABLE BOOKING ANALYSIS")
    print("=" * 70)

    table_booking_count = df["Has Table booking"].value_counts()

    print("\nTable Booking Count:")
    print(table_booking_count)

    table_booking_percentage = (
        df["Has Table booking"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nTable Booking Percentage:")
    print(table_booking_percentage)


# ============================================================
# 11. ONLINE DELIVERY ANALYSIS
# ============================================================

if "Has Online delivery" in df.columns:

    print("\n" + "=" * 70)
    print("ONLINE DELIVERY ANALYSIS")
    print("=" * 70)

    delivery_count = df["Has Online delivery"].value_counts()

    print("\nOnline Delivery Count:")
    print(delivery_count)

    delivery_percentage = (
        df["Has Online delivery"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nOnline Delivery Percentage:")
    print(delivery_percentage)


# ============================================================
# 12. AVERAGE RATING BASED ON TABLE BOOKING
# ============================================================

if (
    "Has Table booking" in df.columns
    and "Aggregate rating" in df.columns
):

    print("\n" + "=" * 70)
    print("AVERAGE RATING BY TABLE BOOKING")
    print("=" * 70)

    average_rating_booking = (
        df.groupby("Has Table booking")["Aggregate rating"]
        .mean()
        .round(3)
    )

    print(average_rating_booking)


# ============================================================
# 13. ONLINE DELIVERY BY PRICE RANGE
# ============================================================

if (
    "Price range" in df.columns
    and "Has Online delivery" in df.columns
):

    print("\n" + "=" * 70)
    print("ONLINE DELIVERY BY PRICE RANGE")
    print("=" * 70)

    delivery_by_price = pd.crosstab(
        df["Price range"],
        df["Has Online delivery"]
    )

    print("\nOnline Delivery Count by Price Range:")
    print(delivery_by_price)


    delivery_percentage = pd.crosstab(
        df["Price range"],
        df["Has Online delivery"],
        normalize="index"
    ).mul(100).round(2)

    print("\nOnline Delivery Percentage by Price Range:")
    print(delivery_percentage)


# ============================================================
# 14. LEVEL 3 - TASK 1
# PREDICTIVE MODELING
# ============================================================

print("\n" + "=" * 70)
print("LEVEL 3 - TASK 1")
print("PREDICTIVE MODELING")
print("=" * 70)


if "Aggregate rating" not in df.columns:

    print("\nAggregate rating column not found.")
    print("Predictive modeling skipped.")

else:

    # --------------------------------------------------------
    # Select useful features
    # --------------------------------------------------------

    possible_features = [
        "Votes",
        "Price range",
        "Restaurant Name Length",
        "Address Length",
        "Table Booking Encoded",
        "Online Delivery Encoded"
    ]

    features = [
        column
        for column in possible_features
        if column in df.columns
    ]

    print("\nFeatures used for prediction:")
    print(features)

    if len(features) >= 2:

        model_data = df[features + ["Aggregate rating"]].copy()

        # Remove rows where target is missing
        model_data = model_data.dropna(
            subset=["Aggregate rating"]
        )

        X = model_data[features]
        y = model_data["Aggregate rating"]


        # ----------------------------------------------------
        # Train Test Split
        # ----------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42
        )

        print("\nTraining Rows:", len(X_train))
        print("Testing Rows:", len(X_test))


        # ----------------------------------------------------
        # Models
        # ----------------------------------------------------

        models = {

            "Linear Regression":
                LinearRegression(),

            "Decision Tree":
                DecisionTreeRegressor(
                    random_state=42,
                    max_depth=8
                ),

            "Random Forest":
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    max_depth=10,
                    n_jobs=-1
                )
        }


        model_results = []


        # ----------------------------------------------------
        # Train and Evaluate Models
        # ----------------------------------------------------

        for model_name, model in models.items():

            pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "model",
                        model
                    )
                ]
            )

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions
                )
            )

            r2 = r2_score(
                y_test,
                predictions
            )

            model_results.append({
                "Model": model_name,
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "R2 Score": round(r2, 4)
            })

        results_df = pd.DataFrame(model_results)

        print("\nModel Performance:")
        print(results_df.to_string(index=False))


        # ----------------------------------------------------
        # Best Model
        # ----------------------------------------------------

        best_model_name = results_df.loc[
            results_df["R2 Score"].idxmax(),
            "Model"
        ]

        print("\nBest Performing Model:")
        print(best_model_name)


        # ----------------------------------------------------
        # Save Model Results
        # ----------------------------------------------------

        results_df.to_csv(
            PROJECT_FOLDER / "model_results.csv",
            index=False
        )

        print("\nModel results saved as model_results.csv")


# ============================================================
# 15. LEVEL 3 - TASK 2
# CUSTOMER PREFERENCE / CUISINE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("LEVEL 3 - TASK 2")
print("CUSTOMER PREFERENCE ANALYSIS")
print("=" * 70)


if "Cuisines" in df.columns:

    cuisine_df = df[
        ["Cuisines", "Aggregate rating", "Votes"]
    ].copy()

    cuisine_df = cuisine_df.dropna(
        subset=["Cuisines"]
    )

    # --------------------------------------------------------
    # Split multiple cuisines
    # --------------------------------------------------------

    cuisine_df["Cuisines"] = (
        cuisine_df["Cuisines"]
        .astype(str)
        .str.split(",")
    )

    cuisine_df = cuisine_df.explode(
        "Cuisines"
    )

    cuisine_df["Cuisines"] = (
        cuisine_df["Cuisines"]
        .str.strip()
    )


    # --------------------------------------------------------
    # Most Popular Cuisines based on Votes
    # --------------------------------------------------------

    cuisine_votes = (
        cuisine_df.groupby("Cuisines")["Votes"]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nTop 10 Most Popular Cuisines:")
    print(cuisine_votes.head(10))


    # --------------------------------------------------------
    # Average Rating by Cuisine
    # --------------------------------------------------------

    cuisine_rating = (
        cuisine_df.groupby("Cuisines")["Aggregate rating"]
        .mean()
        .sort_values(ascending=False)
    )

    print("\nTop 10 Cuisines by Average Rating:")
    print(cuisine_rating.head(10))


    # --------------------------------------------------------
    # Cuisine with Highest Rating
    # --------------------------------------------------------

    if len(cuisine_rating) > 0:

        best_cuisine = cuisine_rating.idxmax()
        best_cuisine_rating = cuisine_rating.max()

        print("\nHighest Rated Cuisine:")
        print(best_cuisine)

        print("Average Rating:")
        print(round(best_cuisine_rating, 3))


# ============================================================
# 16. LEVEL 3 - TASK 3
# DATA VISUALIZATION
# ============================================================

print("\n" + "=" * 70)
print("LEVEL 3 - TASK 3")
print("DATA VISUALIZATION")
print("=" * 70)


sns.set_theme(style="whitegrid")


# ============================================================
# VISUALIZATION 1
# Rating Distribution
# ============================================================

if "Aggregate rating" in df.columns:

    plt.figure(figsize=(10, 6))

    sns.histplot(
        df["Aggregate rating"].dropna(),
        bins=20,
        kde=True
    )

    plt.title(
        "Distribution of Restaurant Ratings"
    )

    plt.xlabel(
        "Aggregate Rating"
    )

    plt.ylabel(
        "Number of Restaurants"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_FOLDER / "rating_distribution.png",
        dpi=300
    )

    plt.show()


# ============================================================
# VISUALIZATION 2
# Restaurants by Price Range
# ============================================================

if "Price range" in df.columns:

    plt.figure(figsize=(8, 6))

    price_counts = (
        df["Price range"]
        .value_counts()
        .sort_index()
    )

    sns.barplot(
        x=price_counts.index.astype(str),
        y=price_counts.values
    )

    plt.title(
        "Number of Restaurants by Price Range"
    )

    plt.xlabel(
        "Price Range"
    )

    plt.ylabel(
        "Number of Restaurants"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_FOLDER / "price_range_distribution.png",
        dpi=300
    )

    plt.show()


# ============================================================
# VISUALIZATION 3
# Average Rating by Price Range
# ============================================================

if (
    "Price range" in df.columns
    and "Aggregate rating" in df.columns
):

    average_rating_price = (
        df.groupby("Price range")["Aggregate rating"]
        .mean()
    )

    plt.figure(figsize=(8, 6))

    sns.barplot(
        x=average_rating_price.index.astype(str),
        y=average_rating_price.values
    )

    plt.title(
        "Average Rating by Price Range"
    )

    plt.xlabel(
        "Price Range"
    )

    plt.ylabel(
        "Average Rating"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_FOLDER / "average_rating_price_range.png",
        dpi=300
    )

    plt.show()


# ============================================================
# VISUALIZATION 4
# Online Delivery by Price Range
# ============================================================

if (
    "Price range" in df.columns
    and "Has Online delivery" in df.columns
):

    delivery_percentage = pd.crosstab(
        df["Price range"],
        df["Has Online delivery"],
        normalize="index"
    ).mul(100)

    delivery_percentage.plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title(
        "Online Delivery Percentage by Price Range"
    )

    plt.xlabel(
        "Price Range"
    )

    plt.ylabel(
        "Percentage"
    )

    plt.xticks(rotation=0)

    plt.legend(
        title="Online Delivery"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_FOLDER / "online_delivery_price_range.png",
        dpi=300
    )

    plt.show()


# ============================================================
# VISUALIZATION 5
# Table Booking vs Rating
# ============================================================

if (
    "Has Table booking" in df.columns
    and "Aggregate rating" in df.columns
):

    booking_rating = (
        df.groupby("Has Table booking")["Aggregate rating"]
        .mean()
    )

    plt.figure(figsize=(8, 6))

    sns.barplot(
        x=booking_rating.index,
        y=booking_rating.values
    )

    plt.title(
        "Average Rating Based on Table Booking"
    )

    plt.xlabel(
        "Has Table Booking"
    )

    plt.ylabel(
        "Average Rating"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_FOLDER / "table_booking_rating.png",
        dpi=300
    )

    plt.show()


# ============================================================
# VISUALIZATION 6
# Votes vs Rating
# ============================================================

if (
    "Votes" in df.columns
    and "Aggregate rating" in df.columns
):

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="Votes",
        y="Aggregate rating",
        alpha=0.5
    )

    plt.title(
        "Relationship Between Votes and Restaurant Rating"
    )

    plt.xlabel(
        "Number of Votes"
    )

    plt.ylabel(
        "Aggregate Rating"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_FOLDER / "votes_vs_rating.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 17. SAVE CLEANED DATASET
# ============================================================

cleaned_file = PROJECT_FOLDER / "cleaned_restaurant_data.csv"

df.to_csv(
    cleaned_file,
    index=False
)

print("\n" + "=" * 70)
print("CLEANED DATASET SAVED")
print("=" * 70)

print(cleaned_file.name)


# ============================================================
# 18. SAVE SUMMARY REPORT
# ============================================================

summary_file = PROJECT_FOLDER / "analysis_summary.txt"

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "RESTAURANT DATA SCIENCE ANALYSIS REPORT\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Number of Restaurants: {len(df)}\n"
    )

    file.write(
        f"Number of Features: {len(df.columns)}\n\n"
    )


    if "Price range" in df.columns:

        file.write(
            f"Most Common Price Range: "
            f"{df['Price range'].mode()[0]}\n"
        )


    if "Aggregate rating" in df.columns:

        file.write(
            f"Overall Average Rating: "
            f"{df['Aggregate rating'].mean():.3f}\n"
        )


    if "Has Online delivery" in df.columns:

        delivery_yes = (
            df["Has Online delivery"]
            .astype(str)
            .str.lower()
            .eq("yes")
            .mean() * 100
        )

        file.write(
            f"Online Delivery Percentage: "
            f"{delivery_yes:.2f}%\n"
        )


    if "Has Table booking" in df.columns:

        booking_yes = (
            df["Has Table booking"]
            .astype(str)
            .str.lower()
            .eq("yes")
            .mean() * 100
        )

        file.write(
            f"Table Booking Percentage: "
            f"{booking_yes:.2f}%\n"
        )


print("\nSummary report saved as:")
print(summary_file.name)


# ============================================================
# PROJECT COMPLETED
# ============================================================

print("\n" + "=" * 70)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nGenerated Files:")

for file in PROJECT_FOLDER.iterdir():

    if file.is_file():

        print("-", file.name)

print("\nThank you!")