import pandas as pd

df = pd.read_csv("data/raw/job_postings.csv")
print(df.shape)
print(df.dtypes)
print(df.isna().mean().sort_values(ascending=False).head(15))
print(df["description"].str.len().describe())
print(df.sample(2, random_state=0).T)

skills = pd.read_csv("data/raw/job_skills.csv")
print(skills.head(10))
print(skills.iloc[:, 1].value_counts().head(10))