# worker.py
import sys
import torch
import pandas as pd
from corrector import LLMCorrector
from classifier import RobertaClassifier
from bart_score import BARTScorer

def run_worker(gpu_id, csv_path, output_path):
    device = f"cuda:{gpu_id}"

    corrector = LLMCorrector("nlpai-lab/kullm-polyglot-5.8b-v2", device=device)
    classifier = RobertaClassifier("./finetuned-koelectra", device=device)
    bart_scorer = BARTScorer(device=device, checkpoint='facebook/bart-large-cnn')

    df = pd.read_csv(csv_path)
    results = []

    for _, row in df.iterrows():
        id_ = row["ID"]
        text = row["paragraph_text"]

        corrected_text = corrector.correct(text)
        similarity_score = bart_scorer.score([text], [corrected_text])[0]
        concat_text = text + " " + corrected_text
        ai_prob = classifier.predict(concat_text)

        results.append({"ID": id_, "generated": round(ai_prob, 4)})

    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"✅ GPU {gpu_id} 완료 → 저장: {output_path}")

if __name__ == "__main__":
    gpu_id = int(sys.argv[1])
    csv_path = sys.argv[2]
    output_path = sys.argv[3]
    run_worker(gpu_id, csv_path, output_path)
