# Feature Engineering Pipeline

## 프로젝트 개요

빅데이터분석 과제 3 - 특성 공학(Feature Engineering) 파이프라인 구현 및 성능 비교 실험

Titanic 데이터셋을 활용하여 다양한 전처리 전략과 변수 선택 방법에 따른 머신러닝 모델의 성능 차이를 분석한다.

## 데이터셋

- Titanic - Machine Learning from Disaster
- 샘플 수: 891개
- 컬럼 수: 12개
- 예측 목표: 승객 생존 여부
- 출처: https://www.kaggle.com/competitions/titanic/data

## 주요 구현 내용

- 탐색적 데이터 분석(EDA)
- 결측치 처리: Mean, Median, Most Frequent
- 인코딩: One-Hot, Ordinal
- 스케일링: Standard, MinMax, Robust
- 파생 변수: FamilySize, FarePerPerson, IsAlone
- 변수 선택: SelectKBest
- 모델 학습: Logistic Regression, Random Forest
- 5-Fold Cross Validation
- GridSearchCV
- Feature Importance 및 SHAP
- FLAML AutoML

## 개발 환경

- Google Colab
- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- SHAP, FLAML

## 실행 방법

1. Feature_Engineering.ipynb 파일을 연다.
2. Open in Colab 버튼을 클릭한다.
3. 런타임 메뉴에서 모두 실행을 선택한다.
4. 데이터셋은 로컬 파일이 없는 경우 공개 CSV 주소를 통해 자동으로 불러온다.

## 최종 성능 비교

| Model | Test Accuracy |
|---|---:|
| Logistic Regression (GridSearchCV) | 82.12% |
| Random Forest (GridSearchCV) | 79.89% |
| AutoML (LightGBM) | 77.65% |

최종 최적화 모델 3종의 평가 데이터 성능을 비교한 결과이다.
