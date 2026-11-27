# Downloads the NEISS data for 2016 to 2025 and keeps only the volleyball cases.
# The yearly files are really big (60 to 85 MB each) so they get saved in
# data/yearly_files, which is left out of GitHub. Only the volleyball cases
# get saved to data/raw.
#
# Run from the main project folder:  python src/download_data.py

import os
import urllib.request
import pandas as pd

YEARLY_FOLDER = "data/yearly_files"
RAW_FOLDER = "data/raw"

# NEISS product codes for volleyball
VOLLEYBALL_CODES = [1266, 3220, 3243, 3268]

os.makedirs(YEARLY_FOLDER, exist_ok=True)
os.makedirs(RAW_FOLDER, exist_ok=True)

# code lookup file (tells you what each number code means)
fmt_url = "https://www.cpsc.gov/cgibin/NEISSQuery/Data/Info%20Docs/neiss_fmt.txt"
urllib.request.urlretrieve(fmt_url, RAW_FOLDER + "/neiss_fmt.txt")

all_years = []

for year in range(2016, 2026):
    file_path = YEARLY_FOLDER + "/neiss" + str(year) + ".tsv"

    # only download if we don't already have it
    if not os.path.exists(file_path):
        print("Downloading", year, "...")
        url = "https://www.cpsc.gov/cgibin/NEISSQuery/Data/Archived%20Data/" + str(year) + "/neiss" + str(year) + ".tsv"
        urllib.request.urlretrieve(url, file_path)

    data = pd.read_csv(file_path, sep="\t", dtype=str, encoding="latin-1")

    # a case can list up to 3 products, so check all three columns
    p1 = pd.to_numeric(data["Product_1"]).isin(VOLLEYBALL_CODES)
    p2 = pd.to_numeric(data["Product_2"]).isin(VOLLEYBALL_CODES)
    p3 = pd.to_numeric(data["Product_3"]).isin(VOLLEYBALL_CODES)
    volleyball = data[p1 | p2 | p3].copy()
    volleyball["Source_Year"] = year

    print(year, ":", len(volleyball), "volleyball cases out of", len(data))
    all_years.append(volleyball)

combined = pd.concat(all_years)
combined.to_csv(RAW_FOLDER + "/neiss_volleyball_2016_2025.csv", index=False)
print("Saved", len(combined), "cases")
