# -----------------------------
# main.py
# -----------------------------
import pandas as pd
from corrector import LLMCorrector
from classifier import RobertaClassifier
from bart_score import BARTScorer

# 모델 정의
correctors = [
    LLMCorrector("nlpai-lab/kullm-polyglot-5.8b-v2"),
]

#classifier = RobertaClassifier("monologg/koelectra-base-v3-discriminator")
classifier = RobertaClassifier("./finetuned-koelectra")
bart_scorer = BARTScorer(device="cuda", checkpoint='facebook/bart-large-cnn')

# CSV 로드
df = pd.read_csv("test.csv")
results = []

for _, row in df.iterrows():
    id_ = row["ID"]
    text = row["paragraph_text"]

    corrected_list = [(c.correct(text), c.model_name) for c in correctors]
    similarity_list = [(c_text, bart_scorer.score([text], [c_text])[0]) for c_text, _ in corrected_list]
    top_k = sorted(similarity_list, key=lambda x: x[1], reverse=True)[:2]

    concat_text = text + " " + " ".join([t[0] for t in top_k])
    ai_prob = classifier.predict(concat_text)

    results.append({"ID": id_, "generated": round(ai_prob, 4)})

    #print(f"\n✅ ID: {id_}")
    #print(f"원문: {text}")
    #for i, (t, s) in enumerate(top_k):
        #print(f"교정{i+1}: {t} (유사도: {round(s, 4)})")
    #print(concat_text)
    print(f"AI 확률: {ai_prob}")
# 저장
result_df = pd.DataFrame(results)
result_df.to_csv("result.csv", index=False)
print("✅ result.csv 파일이 성공적으로 저장되었습니다.")
