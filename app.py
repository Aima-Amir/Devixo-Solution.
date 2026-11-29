"""
Task 01 - Bonus: Streamlit Dashboard
Movie Industry Analysis (Devixo Solutions AI/ML Internship)
Run with:  streamlit run app/app.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Movie Industry Dashboard", page_icon="🎬", layout="wide")
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------ data
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "..", "dataset", "movies_cleaned.csv")


@st.cache_data
def load_data():
    return pd.read_csv(DATA, parse_dates=["Release_Date"])


df = load_data()

# ------------------------------------------------------------------ header
st.title("🎬 Movie Industry Analysis Dashboard")
st.caption("Devixo Solutions AI/ML Internship - Task 01 | Dataset: 3,100+ movies (1911-2010) | Author: Ayma")

# ------------------------------------------------------------------ sidebar filters
st.sidebar.header("Filters")
year_min, year_max = int(df["Release_Year"].min()), int(df["Release_Year"].max())
years = st.sidebar.slider("Release year", year_min, year_max, (1980, year_max))

genres = sorted(g for g in df["Major_Genre"].unique() if g != "Unknown")
sel_genres = st.sidebar.multiselect("Genre", genres, default=genres)

ratings = sorted(df["MPAA_Rating"].unique())
sel_ratings = st.sidebar.multiselect("MPAA rating", ratings, default=ratings)

budget_range = st.sidebar.slider("Production budget (Million $)", 0.0, float(df["Budget_M"].max()),
                                 (0.0, float(df["Budget_M"].max())))

f = df[
    df["Release_Year"].between(*years)
    & df["Major_Genre"].isin(sel_genres)
    & df["MPAA_Rating"].isin(sel_ratings)
    & df["Budget_M"].between(*budget_range)
]

if f.empty:
    st.warning("No movies match the selected filters. Please widen the filters.")
    st.stop()

# ------------------------------------------------------------------ overview + KPIs
st.subheader("Dataset overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total records (filtered)", f"{len(f):,}", f"of {len(df):,}")
c2.metric("Total columns", df.shape[1])
c3.metric("Avg budget", f"${f['Budget_M'].mean():.1f}M")
c4.metric("Avg worldwide gross", f"${f['WW_Gross_M'].mean():.1f}M")
c5.metric("Avg IMDB rating", f"{f['IMDB_Rating'].mean():.2f}")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Median worldwide gross", f"${f['WW_Gross_M'].median():.1f}M")
k2.metric("Movies that lost money", f"{(f['Profit'] < 0).mean() * 100:.1f}%")
top = f.loc[f["WW_Gross_M"].idxmax()]
k3.metric("Highest-grossing movie", top["Title"], f"${top['WW_Gross_M']:,.0f}M")
k4.metric("Most common genre", f["Major_Genre"].replace("Unknown", np.nan).mode().iloc[0])

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Charts", "🔗 Correlation", "📋 Summary statistics", "💡 Key insights", "🗂 Data"])

# ------------------------------------------------------------------ charts
with tab1:
    a, b = st.columns(2)
    with a:
        st.markdown("**Average worldwide gross by genre**")
        g = f[f["Major_Genre"] != "Unknown"].groupby("Major_Genre")["WW_Gross_M"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        g.plot(kind="barh", ax=ax, color=sns.color_palette("viridis", len(g)))
        ax.set_xlabel("Average Worldwide Gross (Million $)")
        ax.set_ylabel("Genre")
        st.pyplot(fig)
    with b:
        st.markdown("**Distribution of IMDB ratings**")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.histplot(f["IMDB_Rating"], bins=25, kde=True, ax=ax, color="#4c72b0")
        ax.set_xlabel("IMDB Rating")
        ax.set_ylabel("Number of Movies")
        st.pyplot(fig)

    a, b = st.columns(2)
    with a:
        st.markdown("**Budget vs worldwide gross**")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.scatterplot(data=f, x="Budget_M", y="WW_Gross_M", hue="MPAA_Rating", alpha=0.6, ax=ax)
        ax.set_xlabel("Production Budget (Million $)")
        ax.set_ylabel("Worldwide Gross (Million $)")
        st.pyplot(fig)
    with b:
        st.markdown("**Average budget and gross per year**")
        y = f.groupby("Release_Year").agg(Budget=("Budget_M", "mean"), Gross=("WW_Gross_M", "mean"))
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(y.index, y["Gross"], marker="o", label="Avg worldwide gross")
        ax.plot(y.index, y["Budget"], marker="s", label="Avg budget")
        ax.set_xlabel("Release Year")
        ax.set_ylabel("Million $")
        ax.legend()
        st.pyplot(fig)

    a, b = st.columns(2)
    with a:
        st.markdown("**Share of movies by MPAA rating**")
        r = f["MPAA_Rating"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.pie(r, labels=r.index, autopct="%1.1f%%", startangle=90, colors=sns.color_palette("Set2", len(r)))
        st.pyplot(fig)
    with b:
        st.markdown("**Top 10 most profitable movies**")
        t = f.nlargest(10, "Profit_M").sort_values("Profit_M")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(t["Title"], t["Profit_M"], color=sns.color_palette("rocket", len(t)))
        ax.set_xlabel("Profit (Million $)")
        st.pyplot(fig)

# ------------------------------------------------------------------ correlation
with tab2:
    st.markdown("**Correlation heatmap of numerical variables (filtered data)**")
    cols = ["Budget_M", "US_Gross_M", "WW_Gross_M", "Profit_M", "Rotten_Tomatoes_Rating",
            "IMDB_Rating", "IMDB_Votes", "Release_Year"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(f[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
    st.info("Values close to +1 mean a strong positive relationship, 0 means no linear relationship, "
            "-1 means a strong negative relationship.")

# ------------------------------------------------------------------ summary statistics
with tab3:
    st.markdown("**Descriptive statistics of numerical columns**")
    stat_cols = ["Budget_M", "US_Gross_M", "WW_Gross_M", "Profit_M", "IMDB_Rating", "IMDB_Votes", "Rotten_Tomatoes_Rating"]
    s = f[stat_cols].describe().T
    s["median"] = f[stat_cols].median()
    s["variance"] = f[stat_cols].var()
    st.dataframe(s.round(2))
    st.markdown("**Genre summary**")
    gs = f[f["Major_Genre"] != "Unknown"].groupby("Major_Genre").agg(
        Movies=("Title", "count"), Avg_Budget_M=("Budget_M", "mean"), Avg_WW_Gross_M=("WW_Gross_M", "mean"),
        Median_ROI_Percent=("ROI_Percent", "median"), Avg_IMDB=("IMDB_Rating", "mean")
    ).sort_values("Avg_WW_Gross_M", ascending=False)
    st.dataframe(gs.round(2))

# ------------------------------------------------------------------ insights
with tab4:
    st.markdown("""
### Key insights from the full analysis
1. **Revenue is very unequal:** mean worldwide gross is about $87M but the median is only $33M; the top 10 % of films earn about half of all revenue.
2. **One in three movies lost money** (worldwide gross below production budget).
3. **Budget vs revenue:** correlation 0.67 - bigger budgets help, but are no guarantee.
4. **Budget vs quality:** correlation with IMDB rating is only 0.01 - money cannot buy quality.
5. **Critics and audiences agree:** Rotten Tomatoes and IMDB ratings correlate at 0.73.
6. **Adventure** is the highest-earning genre (about $244M average); **Documentary** the lowest (about $17M).
7. **Horror, Documentary and Musical** give the best return on investment; Drama and Western the lowest.
8. **G, PG and PG-13** films earn far more per film than R-rated or unrated films.
9. **Films based on real events or books** get the highest IMDB ratings; game-based films the lowest.
10. **Budgets have tripled:** from about $11M before 1990 to about $37M after 2000.
""")

# ------------------------------------------------------------------ data
with tab5:
    st.markdown(f"**Filtered dataset ({len(f):,} rows)**")
    st.dataframe(f.drop(columns=["US_Gross_M", "Budget_M", "WW_Gross_M", "Profit_M"]))
    st.download_button("Download filtered data as CSV", f.to_csv(index=False).encode("utf-8"),
                       "filtered_movies.csv", "text/csv")
