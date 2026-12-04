import pandas as pd

RAW = "data/raw/indian_tech_jobs_2026.csv"
KEEP_ROLES = ["Data Analyst", "Data Scientist", "Business Analyst",
              "Machine Learning Engineer", "Data Engineer"]
SYNONYMS = {"ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
            "powerbi": "Power BI", "power bi": "Power BI", "ms sql": "SQL",
            "mysql": "SQL", "sql server": "SQL", "data analysis": "Data Analysis",
            "data analytics": "Data Analysis", "ml": "Machine Learning",
            "machine learning": "Machine Learning", "python": "Python", "tableau": "Tableau"}
PLACEHOLDERS = ["Not Available", "Not Disclosed", "Undisclosed", "NaN", "nan", ""]

df = pd.read_csv(RAW)
df = df.replace(PLACEHOLDERS, pd.NA)
df = df.drop_duplicates(subset=["job_title", "company_name", "location", "skills_required"])
df = df[df["role_category"].isin(KEEP_ROLES)].copy()

def split_skills(text):
    if pd.isna(text):
        return []
    out = []
    for s in str(text).split(","):
        s = s.strip()
        if s:
            out.append(SYNONYMS.get(s.lower(), s.title() if s.islower() else s))
    return list(dict.fromkeys(out))

df["skill_list"] = df["skills_required"].apply(split_skills)
from collections import Counter
NOT_SKILLS = {"business analyst", "data analyst", "data scientist",
              "data engineer", "machine learning engineer", "python developer"}

# one spelling per skill (most common wins)
canon = {}
for s, _ in Counter(s for L in df["skill_list"] for s in L).most_common():
    canon.setdefault(s.lower(), s)
df["skill_list"] = df["skill_list"].apply(
    lambda L: list(dict.fromkeys(canon[s.lower()] for s in L)))

# drop job-title tags and rare skills (under 30 jobs)
counts = Counter(s for L in df["skill_list"] for s in L)
keep_skills = {s for s, c in counts.items() if c >= 30 and s.lower() not in NOT_SKILLS}
df["skill_list"] = df["skill_list"].apply(lambda L: [s for s in L if s in keep_skills])


jobs = df[["job_id", "job_title", "role_category", "company_name", "scraped_city",
           "salary_min_lpa", "salary_max_lpa", "experience_min_yrs", "work_mode",
           "scraped_at"]].rename(columns={"job_title": "title", "role_category": "role",
                                          "company_name": "company", "scraped_city": "city",
                                          "scraped_at": "posted_date"})
jobs["description"] = df["job_description"]
jobs.to_csv("data/processed/jobs_clean.csv", index=False)

js = df[["job_id", "skill_list"]].explode("skill_list").dropna()
js = js.rename(columns={"skill_list": "skill"}).drop_duplicates()
js.to_csv("data/processed/job_skills.csv", index=False)

n_jobs = jobs.groupby("role").size().rename("n_jobs")
demand = js.merge(jobs[["job_id", "role"]], on="job_id").groupby(["role", "skill"]).size() \
           .rename("job_count").reset_index().merge(n_jobs, on="role")
demand["pct_of_jobs"] = (100 * demand["job_count"] / demand["n_jobs"]).round(1)
demand.drop(columns="n_jobs").sort_values(["role", "job_count"], ascending=[True, False]) \
      .to_csv("data/processed/skill_demand.csv", index=False)

jobs.sample(min(200, len(jobs)), random_state=1).to_csv("data/sample/jobs_clean.csv", index=False)
keep = js[js.job_id.isin(pd.read_csv("data/sample/jobs_clean.csv").job_id)]
keep.to_csv("data/sample/job_skills.csv", index=False)
demand.drop(columns="n_jobs").to_csv("data/sample/skill_demand.csv", index=False)

print("jobs:", len(jobs), "| job-skill rows:", len(js), "| skills:", js.skill.nunique())
print(demand.sort_values("pct_of_jobs", ascending=False).head(10).to_string(index=False))
