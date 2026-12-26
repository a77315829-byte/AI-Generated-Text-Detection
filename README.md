# AI-Generated Text Detection

**4인 팀에서 원문과 교정문을 짝짓는 작업에 참여하고, GPU 4개에 추론 작업을 나눠 결과를 문단 ID순으로 합쳤습니다.**

각 GPU가 맡은 문단을 교정하고 분류합니다. 데이터 증강 후 분할로 중복 가능성이 있어 내부 검증 점수는 성과에서 제외했습니다.

[사례 해설](https://project-lab.wjddn5829.chatgpt.site/#text) · [핵심 코드](split_and_run.py) · [전체 포트폴리오](https://github.com/a77315829-byte/ai-engineer-portfolio)

> 예문과 GPU 분할 과정으로 원리를 설명합니다. 강조한 표현은 두 문장의 차이이며 실시간 판정 근거로 볼 수 없습니다.

2025.06 - 2025.08 | 4인 팀 프로젝트 | 문장 쌍 구성과 GPU 추론 분할  
`Python · PyTorch · Transformers · KULLM · BARTScore · KoELECTRA · Multi-GPU`

![코드를 기준으로 정리한 처리 흐름](docs/portfolio/architecture.png)

[구성도 SVG 원본](docs/portfolio/architecture.svg)

![기존 학습 로그 시각화 - 대회 성능 검증과 구분](docs/portfolio/screen.png)

_기존 학습 로그 시각화 - 대회 성능 검증과 구분_

## 본인 기여

4인 팀에서 LLM 교정·원문 비교·분류를 연결하는 파이프라인 구현에 참여하고 GPU별 추론 분할을 다뤘습니다. 아래 기술 구성과 대회 결과는 팀 프로젝트의 구현 범위입니다.

## 기술 구조

| 구성 | 구현 내용 |
|---|---|
| 교정 기반 접근 | SimLLM 방법론을 참고해 KULLM으로 문장의 의미를 유지하며 표현을 교정하고, 원문과 교정문을 분류 입력으로 구성했습니다. |
| 분류 모델 | Transformers로 KoELECTRA 이진 분류기를 학습·추론합니다. 원문과 교정문을 최대 512 토큰으로 처리하고 softmax의 클래스 값을 출력합니다. |
| GPU별 추론 분할 | worker.py는 지정된 GPU에서 교정기·분류기를 로드하고 데이터 일부를 처리합니다. split_and_run.py와 merge_results.py가 분할 실행과 결과 병합을 담당합니다. |
| 코드와 결과의 범위 | main.py는 BARTScore로 후보를 정렬합니다. 단일 교정기 worker 경로는 점수를 계산하지만 분류기의 수치 특징으로 넣지 않으므로 BARTScore 특징 융합으로 과장하지 않습니다. |

## 구현 결과와 확인 범위

대회 기록 점수 0.78098, 상위 50%입니다. 이 경험을 바탕으로 라오스 SW·AI 교육에서 AI 생성 텍스트 판별 프로젝트 멘토링도 진행했습니다.

기존 학습 코드는 오버샘플링 뒤 행 단위 분할을 사용하므로 중복 샘플 노출 가능성이 있습니다. 로컬 학습 곡선은 참고 자료이고 대회 점수와 별도로 해석합니다.

## 코드와 실행

[추론 흐름](main.py) · [분류기](classifier.py) · [모델 학습](train_classifier.py) · [GPU worker](worker.py) · [분할 실행](split_and_run.py)

대회 데이터와 finetuned-koelectra 체크포인트를 별도 준비해야 합니다. 원래 실행 구조와 환경 설명은 [기술 문서](README_DETAILS.md)를 참고합니다.
