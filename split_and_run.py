# split_and_run.py
import pandas as pd
import os
import subprocess

df = pd.read_csv("test.csv")
os.makedirs("chunks", exist_ok=True)

# 4개로 분할 (ID 기준이 아닌 라인 수 기준)
chunks = [df.iloc[i::4] for i in range(4)]

for i, chunk in enumerate(chunks):
    chunk_path = f"chunks/chunk_{i}.csv"
    result_path = f"chunks/result_{i}.csv"
    chunk.to_csv(chunk_path, index=False)

    # GPU i에 할당하여 worker 실행
    subprocess.Popen(["python", "worker.py", str(i), chunk_path, result_path])
