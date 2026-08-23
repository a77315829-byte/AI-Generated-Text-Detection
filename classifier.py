# classifier.py (멀티 GPU 병렬용 수정 버전)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class RobertaClassifier:
    def __init__(self, model_path, device="cuda"):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.model.eval()

    def predict(self, text):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            return probs[0][1].item()  # AI일 확률
