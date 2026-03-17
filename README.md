# Formula 1: Is the championship already decided after two races?

This repository contains the Python code used in the article  
"Is the F1 championship already decided after two races?"  
published in *De Econometrist*.

The script constructs a dataset of Formula 1 driver results from **2010–2025**
using the Ergast API via the FastF1 package.

For each **driver–season observation**, the dataset contains:

- finishing position in race 1
- finishing position in race 2
- points scored in race 1
- points scored in race 2
- total points after the first two races
- championship position at the end of the season
- indicator for whether the driver became world champion

The analysis focuses on how early-season performance relates to the probability
of becoming world champion.

## Analysis

The code performs two main analyses:

1. **Logistic regression**

   A logistic regression estimates how the number of points scored in the
   first two races affects the probability of becoming world champion.

2. **Empirical probabilities**

   The script calculates the probability of becoming champion conditional on
   a driver's championship position after the first two races.

## Results

### Predicted championship probability by points after two races

![Figure 1](figure1_points_after_2_races.png)

### Championship probability by position after two races

![Figure 2](figure2_position_after_2_races.png)

## Data source

Race results and championship standings are retrieved from the  
**Ergast API** using the **FastF1** Python package.

## Requirements

The script uses the following Python packages:

- pandas
- numpy
- fastf1
- statsmodels
- matplotlib

These can be installed using pip:

```bash
pip install pandas numpy fastf1 statsmodels matplotlib