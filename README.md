# 🎬 Task 01 — Python Programming, Data Analysis & Visualization
**Devixo Solutions — AI/ML Internship Program**

**Project:** Movie Industry Analysis — Budgets, Box-Office Revenue and Ratings (1911–2010)
**Author:** Ayma

---

## 📌 Project Objective
To perform a complete data-analysis workflow on a real-world dataset: loading and understanding the data, cleaning and preprocessing it, exploratory data analysis (EDA), statistical analysis, visualization, insight generation and documentation — and to find out what drives financial success and quality in the film industry.

## 📂 Dataset Description
| Item | Details |
|---|---|
| Name | Movies dataset |
| Source | Vega Datasets collection (`movies.json`), a public dataset combining IMDB, Rotten Tomatoes and box-office data — also available on Kaggle as "Movies Dataset" |
| Size | 3,201 rows × 16 columns (3,126 rows × 22 columns after cleaning and feature creation) |
| Period | Movies released 1911–2010 |
| Key columns | Title, US/Worldwide Gross, Production Budget, Release Date, MPAA Rating, Major Genre, Source, Director, Rotten Tomatoes Rating, IMDB Rating, IMDB Votes |

Files: `dataset/movies.csv` (raw) and `dataset/movies_cleaned.csv` (output of the notebook).

## 🛠 Technologies & Libraries Used
Python 3.x · Jupyter Notebook / Google Colab · **Pandas** · **NumPy** · **Matplotlib** · **Seaborn** · **Streamlit** (bonus dashboard)

## 🔄 Project Workflow
`Dataset Selection → Data Loading → Data Understanding → Data Cleaning → EDA → Statistical Analysis → Visualization → Insights → Conclusion → Documentation → GitHub`

1. **Loading & understanding** – shape, types, head/tail/sample, column classification
2. **Cleaning** – missing values (drop / median / "Unknown"), duplicates, data types, column renaming, invalid values (22 impossible future dates fixed, zero revenue removed, invalid category fixed)
3. **EDA & statistics** – mean, median, mode, std, variance, skewness, outliers (IQR), correlation, group analysis
4. **Visualization** – 14 charts (histogram, bar, pie, scatter, line, box, heatmap, count plot, pair plot, violin plot and more)
5. **Insights & conclusion** – 14 data-based insights

## 🔎 Major Findings
- Mean worldwide gross ≈ **$87M** vs median ≈ **$33M** — revenue is dominated by a few blockbusters; the top 10 % of films earn ~50 % of all revenue.
- About **33 %** of movies earned less than their production budget.
- Budget ↔ revenue correlation is **0.67**, but budget ↔ IMDB rating is only **0.01**.
- Rotten Tomatoes and IMDB ratings correlate at **0.73**.
- **Adventure** has the highest average gross ($244M); **Horror / Documentary / Musical** have the best return on investment.
- G/PG/PG-13 films out-earn R-rated and unrated films per film.
- Average budgets rose from ~$11M (before 1990) to ~$37M (after 2000).

## ▶️ How to Run the Project
```bash
# 1. clone the repository
git clone <your-repository-link>
cd Task_01_AI_ML

# 2. install the libraries
pip install -r requirements.txt

# 3. run the notebook
jupyter notebook notebook/Task_01_Data_Analysis.ipynb

# 4. (bonus) run the Streamlit dashboard
streamlit run app/app.py
```
*Google Colab:* upload `movies.csv` (and the notebook) to Colab and run all cells.

## 🗂 Project Structure
```
Task_01_AI_ML/
├── dataset/
│   ├── movies.csv
│   └── movies_cleaned.csv
├── notebook/
│   └── Task_01_Data_Analysis.ipynb
├── images/
│   ├── visualization_01.png ... visualization_14.png
│   ├── missing_values_before_cleaning.png
│   └── screenshots (code / output screenshots)
├── report/
│   └── Task_01_Report.pdf
├── app/
│   └── app.py
├── requirements.txt
└── README.md
```

## 📸 Screenshots
*(Add your screenshots here, e.g. `![Dashboard](images/dashboard.png)`)*

## 👤 Author
**Ayma** — AI/ML Intern, Devixo Solutions
