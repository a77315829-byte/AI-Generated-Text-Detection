import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from datasets import Dataset

# 1. 데이터 로드 + ✅ oversample 적용
df = pd.read_csv("train.csv")

# 다수/소수 클래스 분리
df_majority = df[df["generated"] == 0]
df_minority = df[df["generated"] == 1]

# 소수 클래스 복제
df_minority_upsampled = resample(
    df_minority,
    replace=True,
    n_samples=len(df_majority),
    random_state=42
)

# 결합 + 셔플
df = pd.concat([df_majority, df_minority_upsampled])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 텍스트 생성
df["text"] = df["title"] + " " + df["full_text"]

# 2. 학습/검증 분리
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"].tolist(), df["generated"].tolist(), test_size=0.2, random_state=42
)

train_labels = [int(x) for x in train_labels]
val_labels = [int(x) for x in val_labels]

# 3. tokenizer
model_name = "monologg/koelectra-base-v3-discriminator"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)

# 4. Dataset 구성
train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
val_dataset = Dataset.from_dict({"text": val_texts, "label": val_labels})
train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)

# 5. 모델 로드
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 6. 평가 지표
def compute_metrics(p):
    preds = p.predictions.argmax(-1)
    labels = p.label_ids
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds)
    }

# 7. 학습 파라미터
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=20,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    num_train_epochs=20,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    save_total_limit=2,
    fp16=True
)

# 8. Trainer 정의 + 얼리스탑
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
)

# 9. 학습 시작
trainer.train()

# 10. 모델 저장
trainer.save_model("./finetuned-koelectra")
tokenizer.save_pretrained("./finetuned-koelectra")

# 11. 학습 로그 시각화
log_history = trainer.state.log_history
train_loss, eval_loss, eval_f1, steps = [], [], [], []

for entry in log_history:
    if "loss" in entry and "epoch" in entry:
        train_loss.append(entry["loss"])
    if "eval_loss" in entry:
        eval_loss.append(entry["eval_loss"])
        eval_f1.append(entry.get("eval_f1", 0))
        steps.append(entry["step"])

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(len(train_loss)), train_loss, label="Train Loss")
plt.plot(steps, eval_loss, label="Validation Loss")
plt.xlabel("Step"); plt.ylabel("Loss"); plt.title("Train vs Validation Loss")
plt.legend(); plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(steps, eval_f1, label="Validation F1", color="green")
plt.xlabel("Step"); plt.ylabel("F1 Score"); plt.title("Validation F1 Score over Steps")
plt.legend(); plt.grid(True)

plt.tight_layout()
plt.savefig("training_results.png", dpi=300)
plt.show()
