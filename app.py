# Streamlit app and final report for the volleyball injury project
# Run it with:  streamlit run app.py
# To make the PDF: check "Show everything on one page" in the sidebar, collapse the sidebar, and print to PDF.

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Volleyball ER Injuries", layout="wide")

GITHUB_URL = "https://github.com/Paolo-Ordinario/405-Project"
AGE_ORDER = ["0 to 12", "13 to 17", "18 to 22", "23 to 34", "35 to 49", "50+"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
REGIONS = ["Lower Body", "Upper Body", "Head/Face"]
ALL_REGIONS = REGIONS + ["Other"]

# keeps charts, images, and tables from getting split across pages when printing to PDF
PRINT_CSS = """
<style>
@media print {
    .stPlotlyChart, [data-testid="stImage"], [data-testid="stDataFrame"],
    [data-testid="stTable"], [data-testid="stMetric"] {
        break-inside: avoid;
    }
    h1, h2, h3 { break-after: avoid; }
    [data-testid="stMainBlockContainer"] { padding-bottom: 0 !important; }
    [data-testid="stBottomBlockContainer"], footer { display: none !important; }
}
</style>
"""


# ================= DATA AND MODELS =================

@st.cache_data
def load_raw():
    return pd.read_csv("data/raw/neiss_volleyball_2016_2025.csv", dtype=str)


@st.cache_data
def load_clean():
    return pd.read_csv("data/processed/volleyball_clean.csv")


def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Fall"


def make_features(data):
    X = data[["age", "month", "sex", "location", "season"]]
    return pd.get_dummies(X, columns=["sex", "location", "season"], dtype=int)


# trains everything from notebook 3 once (same settings, same split)
@st.cache_resource
def run_models(clean):
    data = clean[clean["body_region"] != "Other"]
    X = make_features(data)
    y = data["body_region"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    out = {"columns": X.columns, "n_train": len(X_train), "n_test": len(X_test)}

    # decision tree depth check
    depth_rows = []
    for depth in [2, 3, 5, 8, 12, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
        depth_rows.append({"Max depth": str(depth), "Train accuracy": tree.score(X_train, y_train),
                           "CV accuracy": cross_val_score(tree, X_train, y_train, cv=5).mean()})
    out["depth"] = pd.DataFrame(depth_rows)

    models = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        "Decision Tree (balanced)": DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced"),
        "Logistic Regression (balanced)": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest (balanced)": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42,
                                                           class_weight="balanced"),
    }
    results, reports, matrices = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                        "Macro F1": f1_score(y_test, pred, average="macro")})
        reports[name] = pd.DataFrame(classification_report(y_test, pred, output_dict=True, zero_division=0)).T
        matrices[name] = confusion_matrix(y_test, pred, labels=REGIONS)
    out["results"] = pd.DataFrame(results)
    out["reports"] = reports
    out["matrices"] = matrices
    out["models"] = models

    cv_rows = []
    for name in ["Baseline", "Decision Tree", "Logistic Regression", "Random Forest"]:
        cv = cross_validate(models[name], X_train, y_train, cv=5, scoring=["accuracy", "f1_macro"])
        cv_rows.append({"Model": name, "CV Accuracy": cv["test_accuracy"].mean(),
                        "Accuracy std": cv["test_accuracy"].std(),
                        "CV Macro F1": cv["test_f1_macro"].mean(), "F1 std": cv["test_f1_macro"].std()})
    out["cv"] = pd.DataFrame(cv_rows)

    out["importance"] = pd.Series(models["Random Forest"].feature_importances_, index=X.columns).sort_values()
    return out


def predict(models_out, age, sex, location, month_num):
    # build one row with the same columns the model was trained on
    row = pd.DataFrame([{"age": age, "month": month_num, "sex": sex,
                         "location": location, "season": get_season(month_num)}])
    row = pd.get_dummies(row, columns=["sex", "location", "season"], dtype=int)
    row = row.reindex(columns=models_out["columns"], fill_value=0)
    rf = models_out["models"]["Random Forest"]
    return pd.Series(rf.predict_proba(row)[0], index=rf.classes_).reindex(REGIONS) * 100


def cramers_v(chi2, table):
    return (chi2 / (table.values.sum() * (min(table.shape) - 1))) ** 0.5


# dropdown that shows the AI assistance screenshot for a section (screenshots are in images/ai/)
def ai_help(filename, question):
    with st.expander("AI assistance", expanded=st.session_state.get("open_ai", False)):
        st.caption("Question asked: " + question)
        path = "images/ai/" + filename
        if os.path.exists(path):
            st.image(path)
        else:
            st.info("Screenshot not added yet (" + path + ")")


AI_QUESTIONS = {
    "q1": ("q1_columns.png", "I have NEISS volleyball injury data with 25 columns. Which columns do I need "
                             "to answer my research questions, and which ones can I drop?"),
    "q2": ("q2_unknowns.png", "How should I handle the unknown values in sex, body part and location?"),
    "q3": ("q3_age.png", "NEISS stores ages under 2 as 200 plus months. How should I clean the age column? "
                         "Should it be in years plus months?"),
    "q4": ("q4_outliers.png", "Should I remove the age outliers the IQR rule flags, or keep them?"),
    "q5": ("q5_body_regions.png", "How should I group body parts into body regions for my label?"),
    "q6": ("q6_charts_sex.png", "What are the best charts to compare injury types between males and "
                                "females when there are way more females in the data?"),
    "q7": ("q7_charts_time.png", "What's a good way to show if injuries change by month or season?"),
    "q9": ("q9_effect_size.png", "My chi square test is significant but the effect seems small. "
                                 "How do I tell how strong the relationship is?"),
    "q10": ("q10_uneven_classes.png", "My classes are uneven (46% lower body, 35% upper, 18% head/face). "
                                      "How should I judge my models besides accuracy?"),
    "q11": ("q11_weak_models.png", "My models only do a little better than guessing. "
                                   "How should I explain that in my report?"),
}


def ai(key):
    ai_help(*AI_QUESTIONS[key])


# ================= CHARTS (used in both the EDA page and the report) =================

def fig_top_parts(d, title="Top 10 injured body parts"):
    top = d["body_part"].value_counts().head(10)
    fig = px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "Cases", "y": ""}, title=title)
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def fig_top_diag(d, title="Top 10 diagnoses"):
    top = d["diagnosis"].value_counts().head(10)
    fig = px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "Cases", "y": ""}, title=title)
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def fig_region_sex(d, title="Body region by sex"):
    pct = (d.groupby("sex")["body_region"].value_counts(normalize=True) * 100).reset_index(name="percent")
    return px.bar(pct, x="body_region", y="percent", color="sex", barmode="group",
                  category_orders={"body_region": ALL_REGIONS, "sex": ["Female", "Male"]},
                  labels={"body_region": "", "percent": "Percent of that sex's injuries"}, title=title)


def fig_region_age(d, title="Body region by age group"):
    pct = (d.groupby("age_group")["body_region"].value_counts(normalize=True) * 100).reset_index(name="percent")
    return px.bar(pct, x="age_group", y="percent", color="body_region", barmode="group",
                  category_orders={"age_group": AGE_ORDER, "body_region": ALL_REGIONS},
                  labels={"age_group": "Age group", "percent": "Percent of that age group's injuries",
                          "body_region": "Body region"}, title=title)


def fig_age_hist(d, title="Age of patients by sex (histogram with KDE)"):
    fig = px.histogram(d, x="age", color="sex", histnorm="probability density", barmode="overlay",
                       opacity=0.5, category_orders={"sex": ["Female", "Male"]}, title=title)
    fig.update_traces(xbins={"size": 2})
    # add a KDE curve for each sex
    x = np.linspace(0, 90, 300)
    colors = {"Female": "#1f4e9c", "Male": "#c0392b"}
    for s in ["Female", "Male"]:
        ages = d[d["sex"] == s]["age"]
        if len(ages) > 1 and ages.nunique() > 1:
            fig.add_trace(go.Scatter(x=x, y=stats.gaussian_kde(ages)(x), mode="lines",
                                     name=s + " KDE", line={"color": colors[s], "width": 2}))
    fig.update_layout(xaxis_title="Age (years)", yaxis_title="Density")
    return fig


def fig_per_year(d, title="Volleyball ER cases per year"):
    per_year = d["year"].value_counts().sort_index()
    return px.line(x=per_year.index, y=per_year.values, markers=True,
                   labels={"x": "Year", "y": "Cases"}, title=title)


def fig_month_sex(d, title="Cases by month and sex (all years)"):
    month_sex = d.groupby(["month", "sex"]).size().reset_index(name="cases")
    month_sex["month"] = month_sex["month"].apply(lambda m: MONTHS[m - 1])
    return px.line(month_sex, x="month", y="cases", color="sex", markers=True,
                   category_orders={"month": MONTHS, "sex": ["Female", "Male"]},
                   labels={"month": "Month", "cases": "Cases"}, title=title)


def age_stats_table(d):
    rows = {"All": d["age"]}
    for s in ["Female", "Male"]:
        if (d["sex"] == s).any():
            rows[s] = d[d["sex"] == s]["age"]
    table = pd.DataFrame({name: {"Count": len(a), "Mean": a.mean(), "Median": a.median(), "Std": a.std(),
                                 "Min": a.min(), "Max": a.max()} for name, a in rows.items()}).T.round(2)
    table["Count"] = table["Count"].astype(int)
    return table


def gamma_fit(ages):
    mean, var = ages.mean(), ages.var()
    mom = (mean ** 2 / var, var / mean)
    shape, loc, scale = stats.gamma.fit(ages, floc=0)
    mle = (shape, scale)
    ks_mom = stats.kstest(ages, "gamma", args=(mom[0], 0, mom[1])).statistic
    ks_mle = stats.kstest(ages, "gamma", args=(mle[0], 0, mle[1])).statistic
    return mom, mle, ks_mom, ks_mle


def fig_gamma(ages, mom, mle, title="Age: real data (KDE) vs fitted gamma distributions"):
    x = np.linspace(0.5, 90, 400)
    curves = pd.DataFrame({
        "Age": np.concatenate([x, x, x]),
        "Density": np.concatenate([stats.gaussian_kde(ages)(x),
                                   stats.gamma.pdf(x, mom[0], scale=mom[1]),
                                   stats.gamma.pdf(x, mle[0], scale=mle[1])]),
        "Curve": ["KDE (real data)"] * len(x) + ["Gamma (Method of Moments)"] * len(x) + ["Gamma (MLE)"] * len(x),
    })
    return px.line(curves, x="Age", y="Density", color="Curve", title=title)


def heatmap_data(d):
    return pd.DataFrame({
        "age": d["age"], "year": d["year"], "month": d["month"],
        "female": (d["sex"] == "Female").astype(int),
        "at_school": (d["location"] == "School").astype(int),
        "at_sports_facility": (d["location"] == "Sports Facility").astype(int),
        "lower_body": (d["body_region"] == "Lower Body").astype(int),
        "upper_body": (d["body_region"] == "Upper Body").astype(int),
        "head_face": (d["body_region"] == "Head/Face").astype(int),
        "fracture": (d["diagnosis"] == "Fracture").astype(int),
        "sprain": (d["diagnosis"] == "Strain, Sprain").astype(int),
    }).corr()


def fig_heatmap(d, title="Correlation heatmap"):
    fig = px.imshow(heatmap_data(d).round(2), text_auto=True, color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, title=title)
    fig.update_layout(height=650)
    return fig


def fig_confusion(matrix, title):
    fig = px.imshow(matrix, x=REGIONS, y=REGIONS, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "Actual", "color": "Cases"}, title=title)
    fig.update_layout(coloraxis_showscale=False)
    return fig


def fig_importance(importance, title="Random Forest feature importance"):
    fig = px.bar(x=importance.values, y=importance.index, orientation="h",
                 labels={"x": "Importance", "y": ""}, title=title)
    fig.update_layout(height=550)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch")


raw = load_raw()
clean = load_clean()


# ================= LAYOUT HELPERS =================

def columns(n, printing):
    # side by side in the app, stacked when printing so charts fill the page width
    if printing:
        box = st.container()
        return [box] * n
    return st.columns(n)


EXAMPLES = [(8, "Female", "School", 10), (16, "Female", "Sports Facility", 9),
            (16, "Male", "Sports Facility", 3), (28, "Male", "Public Place", 7)]


def example_predictions(m):
    rows = []
    for age, sex, location, month_num in EXAMPLES:
        probs = predict(m, age, sex, location, month_num)
        rows.append({"Age": age, "Sex": sex, "Location": location, "Month": MONTHS[month_num - 1],
                     "Lower Body %": round(probs["Lower Body"]), "Upper Body %": round(probs["Upper Body"]),
                     "Head/Face %": round(probs["Head/Face"]), "Most likely": probs.idxmax()})
    return pd.DataFrame(rows)


def title_block():
    st.title("What Kinds of Volleyball Injuries Send People to the ER?")
    st.write("**Dylan Paolo Ordinario** · Final Project Report")
    st.write(
        "This project looks at volleyball injuries from the **National Electronic Injury Surveillance System "
        "(NEISS)**, which collects ER visits from a sample of about 100 U.S. hospitals. It uses every volleyball "
        "case from 2016 to 2025 to answer two questions:"
    )
    st.markdown(
        """
1. Do injury types differ between male and female players, and between age groups?
2. Can we predict which part of the body gets injured based on age, sex, where the injury happened, and time of year?

The report has four parts: **(1) Cleaning Data**, **(2) EDA and Stats**, **(3) Machine Models**, and **(4) Final Report**, which explains what everything means and answers the questions.
"""
    )


# ================= PAGE 1: CLEANING DATA =================

def page_cleaning(printing=False):
    st.title("1. Cleaning Data")
    st.write(
        "This section follows notebook 1. It takes the raw volleyball cases from the 10 yearly NEISS files "
        "(2016 to 2025) and cleans them up for the analysis."
    )

    st.header("1.1 Loading and inspecting")
    col1, col2, col3 = st.columns(3)
    col1.metric("Raw cases", f"{len(raw):,}")
    col2.metric("Raw columns", raw.shape[1] - 1)
    col3.metric("Years", "2016 to 2025")
    per_year = raw["Source_Year"].value_counts().sort_index()
    show(px.bar(x=per_year.index, y=per_year.values, labels={"x": "Year", "y": "Cases"},
                title="Raw volleyball cases per year"))
    st.write("2020 has about half the usual cases because a lot of seasons were cancelled for COVID.")
    if not printing:
        with st.expander("See the first rows of the raw data"):
            st.dataframe(raw.head(20))

    st.header("1.2 Picking the columns")
    col1, col2 = st.columns(2)
    col1.markdown(
        """
**Kept**
* Age, sex
* Body part, diagnosis
* Disposition (sent home, admitted, etc.)
* Location
* Treatment date
* Narrative (short description)
* Case number (to check duplicates)
* Weight (for national estimates)
"""
    )
    col2.markdown(
        """
**Dropped**
* Race, other race, Hispanic
* Second body part and diagnosis
* Other diagnosis text
* Alcohol, drug, fire involvement
* Product codes (all volleyball already)
* Stratum and PSU (sampling info)
"""
    )
    ai("q1")

    st.header("1.3 Checking for duplicates")
    st.write(f"Duplicate case numbers: **{raw['CPSC_Case_Number'].duplicated().sum()}**")

    st.header("1.4 Turning the codes into labels")
    st.write(
        "Most columns are number codes (like 37 = Ankle). I used the official NEISS lookup file to turn "
        "sex, body part, diagnosis, disposition, and location into readable labels. Here are a few rows "
        "before and after:"
    )
    sample = raw[["CPSC_Case_Number", "Sex", "Body_Part", "Diagnosis", "Location"]].head(6).copy()
    sample["CPSC_Case_Number"] = sample["CPSC_Case_Number"].astype(int)
    after = clean[["case_id", "sex", "body_part", "diagnosis", "location"]]
    both = sample.merge(after, left_on="CPSC_Case_Number", right_on="case_id").drop(columns="case_id")
    both.columns = ["Case", "Sex code", "Body part code", "Diagnosis code", "Location code",
                    "Sex", "Body part", "Diagnosis", "Location"]
    st.table(both.set_index("Case"))

    st.header("1.5 Fixing age")
    st.write(
        "Ages 2 and up are stored in years, but babies under 2 are stored as 200 plus their age in months "
        "(206 = 6 months old), and 0 means unknown. I changed everything to years."
    )
    ages = pd.to_numeric(raw["Age"])
    col1, col2 = st.columns(2)
    col1.metric("Ages stored in months", int((ages > 200).sum()))
    col2.metric("Unknown ages (0)", int((ages == 0).sum()))
    ai("q3")

    st.header("1.6 Fixing the dates")
    dates = pd.to_datetime(clean["treatment_date"])
    st.write(
        f"I turned the treatment date into a real date and pulled out the year, month, and season. "
        f"The dates go from **{dates.min().date()}** to **{dates.max().date()}**."
    )

    st.header("1.7 Missing and unknown values")
    unknowns = pd.DataFrame({
        "Column": ["Sex", "Body part", "Location", "Age"],
        "Unknown cases": [3, 42, 2955, 0],
        "What I did": ["Dropped", "Dropped", "Kept as its own \"Unknown\" group", "Nothing needed"],
    })
    st.table(unknowns.set_index("Column"))
    st.write(f"Dropping the unknown sex and body part rows took the data from 14,900 to **{len(clean):,}** cases.")
    ai("q2")

    st.header("1.8 Age outliers")
    q1, q3 = clean["age"].quantile(0.25), clean["age"].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(clean["age_outlier_iqr"].sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("Q1 / Q3", f"{q1:.0f} / {q3:.0f}")
    col2.metric("IQR fences", f"{low} to {high}")
    col3.metric("Flagged", f"{n_out:,} ({n_out / len(clean) * 100:.1f}%)")
    show(px.box(clean, x="age", y="sex", color="sex", labels={"age": "Age (years)", "sex": ""},
                category_orders={"sex": ["Female", "Male"]}, title="Patient age by sex"))
    st.write(
        "Half of the patients are 13 to 18, so the fences are really tight and anyone over 25 or under 6 gets "
        "flagged. These are real patients (adult rec players, young kids hit by a ball), so I kept them and "
        "added a column that marks them."
    )
    ai("q4")

    st.header("1.9 New columns")
    st.write("I added **age group**, **season**, and **body region** (the label for the models).")
    regions = pd.DataFrame({
        "Body region": ["Lower Body", "Upper Body", "Head/Face", "Other (not used in the models)"],
        "Body parts": ["Ankle, knee, foot, toe, lower leg, upper leg",
                       "Finger, hand, wrist, lower arm, elbow, upper arm, shoulder",
                       "Head, face, eyeball, mouth, ear",
                       "Trunk, neck, and the rest"],
        "Cases": [(clean["body_region"] == r).sum() for r in ALL_REGIONS],
    })
    st.table(regions.set_index("Body region"))
    ai("q5")

    st.header("1.10 The cleaned data")
    st.write(f"The final cleaned data has **{len(clean):,} rows** and **{clean.shape[1]} columns**:")
    st.write(", ".join(clean.columns))
    if not printing:
        st.dataframe(clean.head(50))
        st.download_button("Download the cleaned data (CSV)", clean.to_csv(index=False), "volleyball_clean.csv")


# ================= PAGE 2: EDA AND STATS =================

def page_eda_stats(printing=False):
    st.title("2. EDA and Stats")
    st.write("This section follows notebook 2. The first part looks at the data with charts, and the second "
             "part runs the stats tests.")

    d = clean
    ages = AGE_ORDER
    if not printing:
        st.write("The filters on the left change the EDA charts. The stats tests always use all the data. The notes "
                 "under each chart describe all the data, so their numbers don't change with the filters.")
        st.sidebar.subheader("EDA filters")
        sexes = st.sidebar.multiselect("Sex", ["Female", "Male"], default=["Female", "Male"])
        ages = st.sidebar.multiselect("Age group", AGE_ORDER, default=AGE_ORDER)
        years = st.sidebar.slider("Years", 2016, 2025, (2016, 2025))
        d = clean[clean["sex"].isin(sexes) & clean["age_group"].isin(ages) & clean["year"].between(*years)]
        st.write(f"**{len(d):,}** cases match the filters.")

    st.header("EDA")
    if len(d) < 2:
        st.warning("Not enough cases match. Try picking more filters.")
    else:
        st.subheader("2.1 Age stats")
        age_table = age_stats_table(d).astype(object)
        for c in ["Mean", "Median", "Std", "Min", "Max"]:
            age_table[c] = age_table[c].map(lambda v: f"{v:.2f}")
        st.table(age_table)

        st.markdown('The mean (18.65) is higher than the median (15), so the ages are skewed right. Most patients are teens but the older players pull the average up. Females are younger on average (17.0 vs 22.5) and males are a lot more spread out (std 13.5 vs 8.9).')
        st.subheader("2.2 Most common body parts and diagnoses")
        col1, col2 = columns(2, printing)
        with col1:
            show(fig_top_parts(d))
        with col2:
            show(fig_top_diag(d))

        st.markdown('* **Ankle** is the most injured body part by a lot (21.4% of all cases). Then finger (13.4%), head (12.2%), and knee (12.0%).\n* **Strains and sprains** are the most common diagnosis (35.8%).\n* "Other" is the second biggest diagnosis (23.7%). NEISS uses that when it doesn\'t fit the other categories (a lot of these are just "pain").\n* Fractures are 12.4%.\n* "Internal Injury" is mostly head injuries, since NEISS codes some head injuries that way.\n\nThis kind of lines up with what I expected: ankles from landing on someone\'s foot at the net, and fingers from blocking or setting.')
        st.subheader("2.3 Body region by sex and by age group")
        st.write("These use percents instead of counts, since there are more than twice as many females.")
        col1, col2 = columns(2, printing)
        with col1:
            show(fig_region_sex(d))
        with col2:
            show(fig_region_age(d))
        st.markdown('**By sex:** the difference is pretty small. Females have a little more head/face injuries (17.7% vs 14.0%), and males have a little more lower body. I\'ll test if this is real with the chi square test.\n\n**By age group:** this one is way more interesting.\n* Kids (0 to 12) mostly hurt their **upper body** (44.7%), probably fingers and wrists from the ball.\n* Lower body injuries go up with age and peak at **23 to 34 (52%)**. Adults jump and land harder, so more ankles and knees.\n* Head/face injuries drop a lot for adults (9.1% and 7.5%).\n* The 50+ group goes back to more upper body and "Other". I\'m guessing more falls at that age.')
        ai("q6")

        st.subheader("2.4 Age distribution by sex")
        show(fig_age_hist(d))
        st.markdown('The female ages have a really tall, narrow peak in the early teens, while the males are more spread out with a longer tail into adulthood. That makes sense since girls volleyball is huge in high school, and more guys seem to keep playing as adults (rec leagues, beach).')

        st.subheader("2.5 Injuries over time")
        col1, col2 = columns(2, printing)
        with col1:
            show(fig_per_year(d))
        with col2:
            show(fig_month_sex(d))
        st.markdown("**Per year:** cases slowly dropped from 2016 to 2019, crashed in 2020 (COVID), and then went up every year after. 2025 has the most of any year (2,003).\n\n**Per month:** there's a big spike from August to October, and **September is the highest month (2,339 cases)**. That's the girls high school season. In September there are 1,920 female cases vs only 419 male. Male cases stay pretty flat all year (about 270 to 455 a month), with their highest month in March. There's also a smaller bump in the spring (March to May) for both sexes, which lines up with club season and the boys high school season.")
        ai("q7")

        st.subheader("2.6 Interactive chart: body parts by sex and age group")
        if printing:
            st.write("This chart has a slider to go through the age groups, so it only works in the app.")
        else:
            st.write("Press play or drag the slider to change the age group. Click Female or Male in the "
                     "legend to hide or show them.")
            plot_data = d[d["body_region"] != "Other"]
            fig = px.histogram(plot_data, x="body_part", color="sex", barmode="group", histnorm="percent",
                               animation_frame="age_group",
                               category_orders={"age_group": [a for a in AGE_ORDER if a in ages],
                                                "sex": ["Female", "Male"]},
                               title="Injured body parts by sex")
            fig.update_layout(xaxis_title="Body part", yaxis_title="Percent of that sex's injuries",
                              yaxis_range=[0, 35])
            show(fig)

    st.header("Stats Tests")
    st.write("All tests use a 0.05 cutoff.")

    st.subheader("2.7 Fitting a gamma distribution to age")
    mom, mle, ks_mom, ks_mle = gamma_fit(clean["age"])
    fit = pd.DataFrame({"Shape": [mom[0], mle[0]], "Scale": [mom[1], mle[1]], "KS statistic": [ks_mom, ks_mle]},
                       index=["Method of Moments", "MLE"]).round(3)
    st.table(fit.astype(str))
    show(fig_gamma(clean["age"], mom, mle))
    st.markdown("Neither fit is very good. The real data has a really tall, skinny peak around 13 to 17 plus a long tail of adults, and a gamma can't do both at once.\n\n* MoM gets pulled by the long tail (the big variance), so its peak ends up too wide and too low.\n* MLE gets closer at the peak but is still way too flat.\n* The KS statistics are similar (0.224 for MoM vs 0.255 for MLE). MoM is actually slightly better by this number even though MLE looks closer at the peak.\n\nSo the takeaway is that age isn't really one simple distribution. It's more like a big high school group plus a smaller group of adults mixed together.")

    model_data = clean[clean["body_region"] != "Other"]
    for number, label, col in [("2.8", "sex", "sex"), ("2.9", "age group", "age_group")]:
        st.subheader(f"{number} Chi square: body region vs {label}")
        st.write(f"**H0:** body region doesn't depend on {label}. **H1:** it does.")
        table = pd.crosstab(model_data[col], model_data["body_region"])
        chi2, p, dof, expected = stats.chi2_contingency(table)
        col1, col2 = st.columns(2)
        col1.write("**Observed**")
        col1.table(table)
        col2.write("**Expected if H0 was true**")
        col2.table(pd.DataFrame(expected, index=table.index, columns=table.columns).round(0).astype(int))
        st.write(f"Chi square = {chi2:.2f}, df = {dof}, p = {p:.2g}, Cramér's V = {cramers_v(chi2, table):.3f}")
        if col == "sex":
            st.markdown('With almost 13,000 cases, even a tiny difference can come out "significant". So I also calculated Cramér\'s V, which says how *strong* the relationship is (0 = none, 1 = perfect). Roughly, under 0.1 is weak, around 0.3 is medium, and 0.5+ is strong.')
            st.markdown("The p value is way below 0.05, so I **reject H0**. Males and females do have a different mix of injuries. Comparing to the expected counts, females have more head/face injuries than expected (1,850 vs 1,738) and fewer lower body.\n\n**But** Cramér's V is only 0.048, which is really weak. So the difference is real, but it's small. It's mostly showing up as significant because the sample is so big.")
            ai("q9")
        else:
            st.markdown("Again the p value is basically 0, so I **reject H0**. Cramér's V is 0.13, which is still on the weak side, but it's almost 3 times stronger than sex. So **age matters more than sex** for what body part gets hurt, which matches the bar charts.")

    st.subheader("2.10 T test: female vs male age")
    st.write("**H0:** females and males have the same mean age. **H1:** they don't.")
    female, male = clean[clean["sex"] == "Female"]["age"], clean[clean["sex"] == "Male"]["age"]
    t, p = stats.ttest_ind(female, male, equal_var=False)
    st.write(f"Female mean = {female.mean():.2f}, male mean = {male.mean():.2f}. "
             f"Welch's t test (the groups have different spreads): t = {t:.2f}, p = {p:.2g}")
    st.markdown('The p value is basically 0, so I **reject H0**. Females who go to the ER for volleyball are about 5.5 years younger on average than males.')

    st.subheader("2.11 Correlation")
    per_year = clean["year"].value_counts().sort_index()
    r, p = stats.pearsonr(per_year.index, per_year.values)
    no_2020 = per_year.drop(2020)
    r2, p2 = stats.pearsonr(no_2020.index, no_2020.values)
    st.write(f"Year vs cases: r = {r:.3f} (p = {p:.3f}). Without 2020: r = {r2:.3f} (p = {p2:.3f}).")
    st.markdown("There's a positive correlation (r = 0.33, or 0.47 without 2020), but the p values are both above 0.05, so it's **not significant**. With only 10 years (9 without 2020) it's hard to get a significant result, and the trend isn't really a straight line anyway since it goes down and then back up. So I can't say there's a real trend over time.")
    st.write("For the heatmap, the category columns were turned into 0/1 columns (like 1 if female).")
    show(fig_heatmap(clean))
    st.markdown("Most of the correlations are pretty weak. The ones that stand out:\n* **lower_body and sprain (0.37):** lots of ankle sprains\n* **upper_body and fracture (0.23):** finger and wrist fractures\n* **head_face and sprain (-0.33):** head injuries are almost never sprains\n* **age and female (-0.23):** females are younger\n* **age and at_school (-0.21):** the school injuries are the younger players\n\nThe body region columns are negative with each other just because a case can only be one of them, so that part doesn't mean much.\n\nThe important thing for Part 3 is that age, sex, and month barely correlate with body region at all (all under 0.06). So the models will probably have a hard time predicting body region, which is what I guessed in my proposal.")


# ================= PAGE 3: MACHINE MODELS =================

def page_models(printing=False):
    st.title("3. Machine Models")
    st.write("This section follows notebook 3. The models try to predict body region (Lower Body, Upper Body, "
             "Head/Face) from age, sex, location, month, and season.")
    with st.spinner("Training the models (only takes a while the first time)..."):
        m = run_models(clean)

    st.header("3.1 Features and split")
    model_data = clean[clean["body_region"] != "Other"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Cases used", f"{len(model_data):,}")
    col2.metric("Train / test", f"{m['n_train']:,} / {m['n_test']:,}")
    col3.metric("Features", len(m["columns"]))
    st.write("Age and month stay as numbers. Sex, location, and season become 0/1 columns. The 80/20 split is "
             "stratified so both halves have the same mix of body regions:")
    mix = (model_data["body_region"].value_counts(normalize=True) * 100).round(1)
    st.table(pd.DataFrame({"Body region": mix.index, "Percent": mix.astype(str).values}).set_index("Body region"))
    st.markdown('Lower Body is about 46% of the cases, Upper Body 35%, and Head/Face only 18%. So the classes are uneven, which matters for how I judge the models.')

    st.header("3.2 Picking a depth for the Decision Tree")
    st.table(m["depth"].set_index("Max depth").round(3).astype(str))
    show(px.line(m["depth"], x="Max depth", y=["Train accuracy", "CV accuracy"], markers=True,
                 labels={"value": "Accuracy", "variable": ""}, title="Training vs cross validation accuracy"))
    st.markdown("Training accuracy keeps going up as the tree gets deeper, but the CV accuracy goes **down** after depth 3 to 5. That's overfitting: the deep trees memorize the training data but do worse on new data. Depths 2, 3, and 5 are basically tied (about 0.49), so I went with **max_depth = 5** to give the tree a bit more room to find patterns. For the Random Forest I used max_depth = 10, since averaging a lot of trees together already helps with overfitting.")

    st.header("3.3 Results on the test set")
    st.write("The baseline always guesses the most common class (Lower Body).")
    st.table(m["results"].set_index("Model").round(3).astype(str))
    st.markdown("* The baseline gets **46.3%** accuracy just by always guessing Lower Body.\n* **Decision Tree** is the best on accuracy (49.6%), but that's only about 3 points better than the baseline.\n* **Random Forest** has the best macro F1 (0.361), so it does the best job across all 3 classes.\n* **Logistic Regression** is basically the same as the baseline (46.2%). It almost always guesses Lower Body and never guesses Head/Face.\n\nNone of the models are good at Head/Face. The Decision Tree only found 2% of them and Logistic Regression found 0%.")
    st.write("**Balanced class weights:** the last three rows use class_weight=\"balanced\", which makes the "
             "models care more about mistakes on the smaller classes.")
    st.markdown('This is the trade off I expected:\n* **Accuracy went down** for all three (Random Forest dropped from 48.8% to 40.7%) and is now below the baseline.\n* **Macro F1 went up** for all three. Balanced Random Forest has the best macro F1 of everything I tried (0.394).\n* **Head/Face recall jumped from 6% to 45%** for the Random Forest. So it actually finds almost half the head/face injuries now, but it also guesses Head/Face a lot when it\'s wrong (precision is only 0.25).\n\nWhich version is "better" depends on what you care about. If the goal is to catch the less common injuries, the balanced model is better, even though the accuracy number looks worse.')
    ai("q10")
    st.markdown("Quick guide to the numbers:\n* **Precision:** when the model guesses a class, how often it's right\n* **Recall:** out of all the real cases of a class, how many the model found\n* **F1:** a mix of precision and recall\n* **Macro avg:** the average across the 3 classes, where each class counts the same. This is a better number than accuracy here since the classes are uneven.")
    if printing:
        for name in ["Decision Tree", "Logistic Regression", "Random Forest"]:
            st.write(f"**Classification report: {name}**")
            st.table(m["reports"][name].round(2).astype(str))
    else:
        pick = st.selectbox("Classification report for:", list(m["reports"].keys()), index=3)
        st.table(m["reports"][pick].round(2).astype(str))

    st.header("3.4 Confusion matrices")
    cols = columns(3, printing)
    for col, name in zip(cols, ["Decision Tree", "Logistic Regression", "Random Forest"]):
        with col:
            show(fig_confusion(m["matrices"][name], name))

    st.markdown("The confusion matrices show the problem really clearly. Most of the predictions are in the **Lower Body column**, so the models are mostly just guessing Lower Body for everything. The Random Forest spreads its guesses out the most and gets the most Upper Body (285) and Head/Face (29) cases right.\n\nLogistic Regression probably does the worst because it can only fit straight line relationships. From Part 2, the age pattern isn't a straight line: kids are mostly upper body, young adults are mostly lower body, and then 50+ goes back to upper body. Tree models can handle that kind of pattern, but Logistic Regression can't.")
    st.header("3.5 Cross validation (5 fold)")
    st.table(m["cv"].set_index("Model").round(3).astype(str))
    st.markdown('Cross validation gives about the same story as the single test split, and the std values are small, so the results are stable:\n* Decision Tree: best CV accuracy (0.491)\n* Random Forest: best CV macro F1 (0.347), just ahead of the Decision Tree (0.342)\n* Logistic Regression: barely beats the baseline')

    st.header("3.6 Feature importance (Random Forest)")
    show(fig_importance(m["importance"]))
    st.markdown('**Age is by far the most important feature** (0.645), then month (0.151). Location, sex, and season barely matter.\n\nThis matches Part 2, where age group had a stronger relationship with body region than sex did. One thing to keep in mind is that Random Forest importance tends to favor number columns like age and month, since they have a lot more possible split points than the 0/1 columns. So the numbers for the 0/1 columns might be a little underrated, but age is still clearly the most useful.')
    ai("q11")

    st.header("3.7 Predicting body region")
    if printing:
        st.write("In the app, you can pick any patient and the Random Forest shows the chance of each body region. "
                 "Here are a few example patients:")
        st.table(example_predictions(m).set_index("Age"))
        st.write("The teens and the adult all come out Lower Body, which matches the age pattern. The 8 year old comes "
                 "out Head/Face first and Upper Body second, even though upper body is the most common region for "
                 "kids. So the model picks up that young kids rarely hurt their lower body, but it still mixes up the "
                 "other two regions.")
    else:
        st.write("Pick a patient and the Random Forest guesses which body region is most likely to be hurt.")
        locations = sorted(clean["location"].unique())
        col1, col2 = st.columns(2)
        age = col1.slider("Age", 1, 90, 16)
        sex = col1.radio("Sex", ["Female", "Male"], horizontal=True)
        location = col2.selectbox("Location", locations, index=locations.index("Sports Facility"))
        month = col2.selectbox("Month", MONTHS, index=8)
        probs = predict(m, age, sex, location, MONTHS.index(month) + 1)
        st.subheader(f"Most likely: {probs.idxmax()}")
        show(px.bar(x=probs.index, y=probs.values, labels={"x": "", "y": "Chance (%)"},
                    title="Predicted chance of each body region", range_y=[0, 100]))


# ================= PAGE 4: FINAL REPORT =================

def page_report(printing=False):
    m = run_models(clean)
    res = m["results"].set_index("Model")

    st.title("4. Final Report")

    st.header("What I found")
    st.write(
        "After cleaning, I had 14,855 volleyball ER visits from 2016 to 2025. Most of the patients were teen "
        "girls. About 70% were female and the median age was 15. Female patients were also younger than male "
        "patients on average (17 vs 22.5), which makes sense since girls volleyball is huge in high school while "
        "more guys keep playing as adults."
    )
    st.write(
        "Ankles were the most injured body part by far (21% of cases), then fingers, the head, and knees, and "
        "sprains were the most common diagnosis. That lines up with how volleyball is played: landing on "
        "someone's foot at the net, jamming fingers when blocking or setting, and getting hit by the ball."
    )
    st.write(
        "Injuries spiked in the fall, especially September, and most of those were female. That's right when "
        "the girls high school season starts. Cases also dropped a lot in 2020 because of COVID and have gone up "
        "every year since, but the trend over the years wasn't statistically significant."
    )

    st.header("Answering my questions")
    st.write(
        "**1. Do injury types differ between males and females, and between age groups?** Yes, but age matters "
        "a lot more than sex. The chi square tests were significant for both, but Cramér's V showed the sex "
        "difference was really weak (0.048). Males and females mostly get hurt in the same places, with females "
        "having a few more head/face injuries. Age had a stronger effect (0.13). Kids 12 and under mostly hurt "
        "their upper body, while teens and young adults mostly hurt their lower body."
    )
    st.write(
        f"**2. Can we predict which part of the body gets hurt?** Only a little. Just guessing Lower Body every "
        f"time gets {res.loc['Baseline', 'Accuracy']:.0%} accuracy, and my best model (Decision Tree) only got "
        f"{res.loc['Decision Tree', 'Accuracy']:.0%}. The Random Forest did the best job across all three body "
        f"regions, and age was by far its most useful feature. Logistic Regression was no better than guessing. "
        f"The models almost never predicted head/face injuries, and using balanced class weights helped with that "
        f"but lowered the overall accuracy. Basically, knowing someone's age, sex, location, and the month just "
        f"doesn't tell you much about what they'll hurt. How the injury actually happened probably matters more, "
        f"and NEISS doesn't record that."
    )

    st.header("What this means")
    st.markdown(
        """
* Ankle bracing and landing practice would help players at every level, since ankles are the top injury for almost everyone.
* Younger players could use more finger and hand protection and practice on setting and blocking technique.
* Prevention should be in place before the fall high school season, since that's when injuries pile up.
"""
    )

    st.header("Limitations")
    st.markdown(
        """
* NEISS only has injuries bad enough for an ER visit, so minor and overuse injuries are mostly missing.
* About 20% of cases didn't have a location.
* There's no info on player position, skill level, or what the player was doing when they got hurt.
* I used the raw counts and didn't apply the NEISS weights for national estimates.
"""
    )

    st.header("Conclusion")
    st.write(
        "Volleyball ER injuries are mostly ankle and finger injuries in teenage girls during the fall season. "
        "Age changes what gets hurt more than sex does, but neither one is enough to really predict the injury. "
        "A good next step would be using the narrative descriptions to figure out how each injury happened, or "
        "finding data that includes player positions."
    )

    st.header("Code Repository")
    st.markdown(f"All code, data, and notebooks are on GitHub: **[{GITHUB_URL}]({GITHUB_URL})**")


# ================= NAVIGATION =================

st.sidebar.title("Volleyball ER Injuries")
page = st.sidebar.radio("Go to", ["1. Cleaning Data", "2. EDA and Stats", "3. Machine Models", "4. Final Report"])
print_all = st.sidebar.checkbox("Show everything on one page (for the PDF)", value=False)

if print_all:
    # every section on one page, with all AI dropdowns open, so the whole app can be printed to one PDF
    st.session_state["open_ai"] = True
    st.markdown(PRINT_CSS, unsafe_allow_html=True)
    title_block()
    page_cleaning(printing=True)
    page_eda_stats(printing=True)
    page_models(printing=True)
    page_report(printing=True)
else:
    st.session_state["open_ai"] = st.sidebar.checkbox("Open all AI dropdowns", value=False)
    if page == "1. Cleaning Data":
        page_cleaning()
    elif page == "2. EDA and Stats":
        page_eda_stats()
    elif page == "3. Machine Models":
        page_models()
    else:
        page_report()
