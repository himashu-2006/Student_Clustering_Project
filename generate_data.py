#!/usr/bin/env python3
"""Generate synthetic student performance dataset and save as CSV."""
import numpy as np
import pandas as pd
import argparse

def create_student_data(n=500, random_state=42):
    rng = np.random.RandomState(random_state)
    # demographics / engagement
    study_hours = rng.normal(loc=5, scale=2, size=n).clip(0, 15)
    attendance = rng.normal(loc=85, scale=10, size=n).clip(40,100)
    assignments_submitted = rng.binomial(10, p=0.8, size=n)
    quiz_avg = (rng.normal(loc=70, scale=12, size=n)).clip(0,100)
    midterm = (rng.normal(loc=65, scale=15, size=n)).clip(0,100)
    final = (0.4*study_hours*10 + 0.3*quiz_avg + 0.3*midterm) + rng.normal(0,7,size=n)
    final = np.clip(final, 0, 100)

    # behavioral features
    forum_posts = rng.poisson(lam=2, size=n)
    video_watch_pct = rng.normal(loc=60, scale=25, size=n).clip(0,100)
    late_submissions = rng.poisson(lam=1, size=n)
    projects_score = (rng.normal(loc=70, scale=15, size=n)).clip(0,100)
    group_study_hours = rng.normal(loc=3, scale=1.5, size=n).clip(0,10)
    plagiarism_incidents = rng.poisson(lam=0.2, size=n)
    resource_downloads = rng.poisson(lam=5, size=n)

    # combine
    df = pd.DataFrame({
        "study_hours": study_hours,
        "attendance_pct": attendance,
        "assignments_submitted": assignments_submitted,
        "quiz_avg": quiz_avg,
        "midterm_score": midterm,
        "final_score": final,
        "forum_posts": forum_posts,
        "video_watch_pct": video_watch_pct,
        "late_submissions": late_submissions,
        "projects_score": projects_score,
        "group_study_hours": group_study_hours,
        "plagiarism_incidents": plagiarism_incidents,
        "resource_downloads": resource_downloads
    })

    # synthetic categorical label (not used for clustering)
    df["label"] = pd.cut(df["final_score"], bins=[-1,50,70,85,100], 
                         labels=["low","average","good","excellent"])
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/student_performance.csv")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = create_student_data(n=args.n, random_state=args.seed)
    df.to_csv(args.out, index=False)
    print(f"✅ Wrote {len(df)} rows to {args.out}")


