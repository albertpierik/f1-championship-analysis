# Imports
import pandas as pd
import fastf1
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

ergast = fastf1.ergast.Ergast() # Use Ergast API to download F1 data

# Build a dataset with one observation per driver per season from 2010-2025
# For each driver we store the result of the first two races and the 
# championship standings of that season.
f1_rows = []

for season in range(2010, 2026):
    
    race_cols = [
        "driverId",
        "driverCode",
        "constructorName",
        "position",
        "grid",
        "points"
    ]
    
    # Build a dataset for results of first race
    race1_results = ergast.get_race_results(season=season, round=1)
    race1_results = race1_results.content[0].copy()
    race1_results = race1_results[race_cols]
    
    race1_results.rename(
        columns={
            "position": "position_race1",
            "grid": "grid_race1",
            "points": "points_race1"
        },
        inplace=True
    )
    
    race1_results["season"] = season
    
    # Build a dataset for results of second race
    race2_results = ergast.get_race_results(season=season, round=2)
    race2_results = race2_results.content[0].copy()
    race2_results = race2_results[race_cols]
    
    race2_results.rename(
        columns={
            "position": "position_race2",
            "grid": "grid_race2",
            "points": "points_race2"
        },
        inplace=True
    )
    
    race2_results["season"] = season
    
    # Build a dataset for championship standings
    standings = ergast.get_driver_standings(season=season)
    standings = standings.content[0].copy()
    
    standings.rename(
        columns={
            "position": "standings_position", 
            "points": "standings_points"
        }, 
        inplace=True
    )
    
    standings_cols = ["driverId", "standings_position", "standings_points"]
    
    standings = standings[standings_cols]
    
    standings["season"] = season
    standings["champion"] = (standings["standings_position"] == 1).astype(int)
    
    # Merge first and second race results
    early_results = pd.merge(
        race1_results,
        race2_results,
        on=["season", "driverId", "driverCode", "constructorName"],
        how="inner",
        validate="one_to_one"
    )
    
    # Merge early race results with championship standings
    merged = pd.merge(
        early_results,
        standings,
        on=["season", "driverId"],
        how="left",
        validate="one_to_one"
    )
    
    f1_rows.append(merged)

f1_data = pd.concat(f1_rows)

f1_data = f1_data.dropna().reset_index(drop=True)

# Create total points after the first two races
f1_data["points_after_2_races"] = (
    f1_data["points_race1"] + f1_data["points_race2"]
)

# Create championship position after two races
f1_data["position_after_2_races"] = (
    f1_data.groupby("season")["points_after_2_races"]
    .rank(ascending=False)
    .astype(int)
)

# Create result catagories for championship position after two races for 
# conditional probabilities
f1_data["position_after_2_category"] = np.where(
    f1_data["position_after_2_races"] == 1, "P1",
    np.where(
        f1_data["position_after_2_races"] == 2, "P2",
        np.where(
            f1_data["position_after_2_races"] == 3, "P3", "Other position"
        )
    )
)

f1_data.to_csv("f1_data.csv")

# Logistic regression: impact of points in first two races on probability of 
# becoming champion
logit_df = f1_data.dropna(
    subset=["champion", "points_after_2_races", "standings_position"]
).copy()

logit_points = smf.logit(
    "champion ~ points_after_2_races",
    data=logit_df
).fit()

print(logit_points.summary())

# Graph 1: prediction of championship probabilities based on points after the
# first two races using the logistic regression
points_values = pd.DataFrame({
    "points_after_2_races": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
})

points_values["predicted_probability"] = logit_points.predict(points_values)

print(points_values)

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(
    points_values["points_after_2_races"],
    points_values["predicted_probability"],
    color="#E10600",
    s=80
)

ax.plot(
    points_values["points_after_2_races"],
    points_values["predicted_probability"],
    color="#E10600",
    alpha=0.8
)

ax.set_xlabel("Points scored after 2 races")
ax.set_ylabel("Predicted probability of becoming champion")
ax.set_title(
    "Predicted championship probability by points",
    color="#E10600",
    fontweight="bold",
    fontsize=16
)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

for x, y in zip(
    points_values["points_after_2_races"], 
    points_values["predicted_probability"]
):
    ax.text(x, y + 0.005, f"{y:.2f}", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig("figure1_points_after_2_races.png", dpi=300)
plt.show()

# Graph 2: probability of becoming champion conditional on championship
# position after the first two races
category_summary = (
    f1_data.groupby("position_after_2_category")["champion"]
    .agg(count="count", championship_probability="mean")
    .reset_index()
)

order = ["P1", "P2", "P3", "Other position"]

category_summary["position_after_2_category"] = pd.Categorical(
    category_summary["position_after_2_category"],
    categories=order,
    ordered=True
)

category_summary = category_summary.sort_values("position_after_2_category")
print(category_summary)

plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(8,5))
ax.bar(
    category_summary["position_after_2_category"],
    category_summary["championship_probability"],
    color="#E10600"
)
ax.set_xlabel("Championship position after 2 races")
ax.set_ylabel("P(champion | position after 2 races)")
plt.title(
    "Championship probabilities by position after 2 races",
    color="#E10600",
    fontweight="bold",
    fontsize=16
)
ax.set_axisbelow(True)
ax.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("figure2_position_after_2_races.png", dpi=300)
plt.show()