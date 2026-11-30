# Data-Science-405-Project

What kinds of volleyball injuries send people to the ER, and who gets them?

For this project I'm using NEISS data from the Consumer Product Safety Commission. NEISS tracks injuries from about 100 hospital ERs around the U.S., and I pulled every volleyball case from 2016 to 2025.

## Questions

1. Are injuries different for males vs females, and for different age groups?
2. Can I predict what part of the body gets hurt (lower body, upper body, or head/face) using age, sex, location, and time of year?

## Data

* Source: [NEISS Injury Data](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data)
* Volleyball cases are the ones with product codes 1266, 3220, 3243, or 3268
* 14,900 cases total, 14,855 after cleaning

The full yearly NEISS files are huge (60 to 85 MB each), so I only saved the volleyball cases here. You can redownload everything with `python src/download_data.py`.

## Files

* `src/download_data.py` downloads the NEISS data and keeps only volleyball cases
* `data/raw/` has the volleyball cases and the NEISS code lookup file
* `data/processed/volleyball_clean.csv` is the cleaned data
* `notebooks/01_data_cleaning.ipynb` is the data cleaning
* `notebooks/02_eda_and_stats.ipynb` has the charts and stats tests
* `notebooks/03_models.ipynb` has the Decision Tree, Logistic Regression, and Random Forest models
* `reports/figures/` has the saved charts (open `interactive_body_parts.html` in a browser for the interactive one)

## Running it

Run the notebooks in order (01, 02, then 03).

```bash
pip install -r requirements.txt
jupyter notebook
```
