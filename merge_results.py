# merge_results.py
import pandas as pd
import glob

files = sorted(glob.glob("chunks/result_*.csv"))
dfs = [pd.read_csv(f) for f in files]
merged_df = pd.concat(dfs).sort_values("ID")
merged_df.to_csv("result.csv", index=False)
print("✅ result.csv 통합 완료")
