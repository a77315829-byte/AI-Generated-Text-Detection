# AI-Generated-Text-Detection

> **SimLLM 기반 AI 생성 텍스트 판별 시스템**

2025 SW중심대학 디지털 경진대회 AI부문  
**「생성형 AI(LLM)와 인간: 텍스트 판별 챌린지」** 참가 프로젝트입니다.

사람이 작성한 텍스트와 AI가 생성한 텍스트를 구분하기 위해  
**LLM 교정 → 원문·교정문 비교 → 분류기 판별** 구조의 SimLLM 방법론을 기반으로
AI 생성 텍스트 판별 파이프라인을 구현했습니다.

---

## Project Overview

AI가 생성한 문장과 사람이 작성한 문장은 LLM을 이용해 문장을 다시 교정했을 때
나타나는 변화에 차이가 있을 수 있다는 아이디어를 활용했습니다.

DetectGPT, RADAR, SimLLM 방법론을 비교한 뒤,
구현 가능성과 확장성을 고려하여 **SimLLM 기반 접근법**을 적용했습니다.

전체적인 처리 과정은 다음과 같습니다.

```text
Input Text
    │
    ▼
┌──────────────────────┐
│        KULLM         │
│   Text Correction    │
└──────────┬───────────┘
           │
           ▼
     Corrected Text
           │
           ▼
┌──────────────────────┐
│      BARTScore       │
│ Original ↔ Corrected │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│      KoELECTRA       │
│  Binary Classifier   │
└──────────┬───────────┘
           │
           ▼
   AI Generated Score
```

---

## Main Components

### 1. LLM Corrector

입력된 문장을 LLM을 이용하여 자연스럽고 명확한 문장으로 교정합니다.

사용 모델:

```text
nlpai-lab/kullm-polyglot-5.8b-v2
```

문장의 의미는 유지하면서 표현을 교정하도록 Prompt를 구성했습니다.

```text
Original Text
      ↓
    KULLM
      ↓
Corrected Text
```

---

### 2. BARTScore

원문과 LLM이 교정한 문장 사이의 관계를 분석하기 위해
BARTScore를 적용했습니다.

사용 모델:

```text
facebook/bart-large-cnn
```

SimLLM의 아이디어에 따라 원문과 교정문 사이에서 나타나는 차이를
AI 생성 텍스트 판별 과정에 활용했습니다.

---

### 3. KoELECTRA Classifier

최종 AI 생성 여부를 판별하기 위해
KoELECTRA 기반 Binary Classification 모델을 Fine-tuning했습니다.

사용 모델:

```text
monologg/koelectra-base-v3-discriminator
```

최종 분류기는 텍스트를 입력받아 다음과 같은 값을 출력합니다.

```text
0 → Human-written
1 → AI-generated
```

Inference 단계에서는 AI 생성 텍스트일 확률을 출력하도록 구현했습니다.

---

## Model Training

### Data Preprocessing

학습 데이터의 클래스 불균형을 완화하기 위해
소수 클래스에 **Random Oversampling**을 적용했습니다.

```text
Original Dataset
      ↓
Class Separation
      ↓
Minority Class Oversampling
      ↓
Balanced Dataset
      ↓
Train / Validation Split
```

---

### Training Configuration

KoELECTRA Fine-tuning 과정에서 다음 설정을 적용했습니다.

| Configuration | Value |
|---|---|
| Base Model | KoELECTRA Base v3 |
| Task | Binary Classification |
| Max Length | 512 |
| Epochs | 20 |
| Train Batch Size | 32 |
| Eval Batch Size | 32 |
| Weight Decay | 0.01 |
| Precision | FP16 |
| Best Model Metric | F1 Score |
| Early Stopping | Patience 5 |

모델 평가는 다음 지표를 사용했습니다.

- Accuracy
- F1 Score
- Precision
- Recall

Validation F1을 기준으로 가장 좋은 모델을 저장하도록 구성했습니다.

---

## Multi-GPU Inference

LLM 교정과 BARTScore 계산으로 인해 전체 데이터 추론 시간이 길어지는 문제를 줄이기 위해
**Multi-GPU 병렬 추론 구조**를 구현했습니다.

전체 `test.csv`를 4개의 Chunk로 분할하고 각각 다른 GPU에서 처리합니다.

```text
                    test.csv
                       │
             ┌─────────┴─────────┐
             │     Split Data    │
             └─────────┬─────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
    chunk_0        chunk_1        chunk_2        chunk_3
        │              │              │              │
        ▼              ▼              ▼              ▼
      GPU 0          GPU 1          GPU 2          GPU 3
        │              │              │              │
        ▼              ▼              ▼              ▼
   result_0       result_1       result_2       result_3
        │              │              │              │
        └──────────────┴──────┬───────┴──────────────┘
                              ▼
                       Merge Results
                              │
                              ▼
                         result.csv
```

각 GPU Worker는 독립적으로 다음 과정을 수행합니다.

```text
Text
 ↓
KULLM Correction
 ↓
BARTScore
 ↓
KoELECTRA
 ↓
AI Probability
```

---

## Project Structure

```text
AI-Generated-Text-Detection/
│
├── corrector.py
│   └── KULLM 기반 문장 교정
│
├── bart_score.py
│   └── 원문 / 교정문 BARTScore 계산
│
├── classifier.py
│   └── Fine-tuned KoELECTRA 추론
│
├── train_classifier.py
│   └── KoELECTRA Fine-tuning
│
├── main.py
│   └── 전체 Detection Pipeline 실행
│
├── worker.py
│   └── GPU별 병렬 추론 Worker
│
├── split_and_run.py
│   └── Test Dataset 분할 및 GPU 할당
│
├── merge_results.py
│   └── GPU별 추론 결과 통합
│
└── README.md
```

> Repository의 실제 파일명 및 구조에 따라 일부 항목은 다를 수 있습니다.

---

## Tech Stack

### Language

- Python

### AI / NLP

- PyTorch
- Hugging Face Transformers
- KULLM
- KoELECTRA
- BARTScore

### Data / ML

- Pandas
- NumPy
- Scikit-learn
- Hugging Face Datasets

### GPU

- CUDA
- FP16
- Multi-GPU Inference

---

## Result

**2025 SW중심대학 디지털 경진대회 AI부문**

| 항목 | 결과 |
|---|---:|
| Task | AI Generated Text Detection |
| Method | SimLLM-based Detection |
| Public / Private Score | **0.78098** |

---

## Limitations & Future Work

프로젝트에서는 제한된 개발 기간과 연산 자원으로 인해
SimLLM의 모든 구조를 구현하지는 못했습니다.

향후 다음과 같은 개선이 가능합니다.

- Epoch 및 Early Stopping 설정 추가 최적화
- 다양한 학습 Hyperparameter 비교
- 여러 LLM을 활용한 Multi-LLM Corrector 구성
- 교정 모델 다양화를 통한 일반화 성능 개선
- 추론 속도 및 GPU 메모리 사용량 최적화

특히 현재는 하나의 Corrector를 사용하고 있지만,
여러 LLM에서 생성된 교정문을 함께 활용하는 방식으로
SimLLM 구조를 확장할 수 있습니다.

---

## Competition

**2025 SW중심대학 디지털 경진대회 AI부문**

- 주제: 생성형 AI(LLM)와 인간: 텍스트 판별 챌린지
- 팀명: EduMoleculAR
- 수행기간: 2025.06 ~ 2025.08
- Task: AI Generated Text Detection
- Final Score: **0.78098**

---

## Team

**EduMoleculAR**

4인 팀 프로젝트로 진행했습니다.
