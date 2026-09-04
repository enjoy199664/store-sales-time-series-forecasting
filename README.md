# Store Sales — Time Series Forecasting

매장별 물건 카테고리의 시계열 매출 예측을 위한 global 모델 개발 + 시계열 분석/자기상관 구조 결과를 통해 만든 파생변수가 있는 모델과 없는 모델간 RMSLE 평가지표를 비교

> 세부 EDA 과정, 결측치/이상치 처리 로직, 시계열 자기상관 구조 분석 등 상세 내용은 [docs/DETAILED_ANALYSIS.md](docs/DETAILED_ANALYSIS.md) 참고

---

## 핵심 결과

| 모델 | 평균 RMSLE (표준편차) | Relative Error (평균/중앙값) |
|---|---|---|
| 파생변수 포함 | **0.0971** (0.0085) | 22.12% / 15.76% |
| 파생변수 미포함 | 0.2611 (0.0492) | 59.47% / 42.38% |

- **시계열 분석·자기상관 구조 기반 파생변수(lag/rolling/Fourier 등)를 추가한 모델이 그렇지 않은 모델보다 RMSLE 기준 약 2.7배 우수**
- SHAP과 permutation_importance 두 지표 모두 `rolling_7`을 압도적 1위로 선정, 상위 8개 변수 구성도 거의 일치 → 서로 다른 원리로 계산되는 두 지표가 같은 결론에 도달했다는 것은 강한 신호
- `dcoilwtico`(유가지수)와 매출의 관계는 SHAP 상위권에는 있었지만 permutation_importance에서는 낮게 나타나, **시간 추세와 얽힌 허위상관 가능성**을 재확인
- 재난·기념일 관련 변수는 전체 평균으로 보면 효과크기가 작지만(0.05~0.17), 관련 카테고리로 좁히면 최대 0.85까지 상승 → **family 단위 세분화 분석의 중요성**을 확인

## 데이터

**Kaggle Store Sales - Time Series Forecasting** — [Kaggle 링크](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

에콰도르 그로서리 체인(Corporación Favorita)의 2013-01-01 ~ 2017-08-15 매출 데이터. 총 6개 원본 파일을 `store_nbr`(매장)과 `date`(날짜) 기준으로 조인하여 모델링용 마트를 구성.

- **train.csv**: 타깃 변수(sales) 포함 기본 테이블. store_nbr × family × date 조합 단위로 약 300만 행
- **stores.csv**: 매장 54개 메타 정보 (city, state, type, cluster)
- **oil.csv**: 날짜별 WTI 유가지수 (dcoilwtico)
- **holidays_events.csv**: 에콰도르 공휴일/이벤트 캘린더
- **transactions.csv**: 매장 × 날짜 단위 총 거래 건수

### 주요 변수

| 변수명 | 출처 | 설명 |
|---|---|---|
| store_nbr | train | 매장 번호 (1~54) |
| family | train | 물건 카테고리 (33종) |
| sales | train | **타깃 변수** |
| onpromotion | train | 프로모션 중인 품목 수 |
| city, state, type, cluster | stores | 매장 위치·등급·유사도 그룹 |
| dcoilwtico | oil | WTI 유가지수 (에콰도르 경제의 거시경제 프록시) |
| type, locale, description | holidays_events | 공휴일/이벤트 정보 |
| transactions | transactions | 매장 × 날짜 총 거래 건수 |

## 테이블 구조 문제 해결

`holidays_events`가 date 단위로 유니크하지 않아(같은 날짜에 National/Regional/Local 이벤트 중복 기록), train과 LEFT JOIN 시 원본 3,000,888행이 3,054,348행으로 뻥튀기되는 문제 발생. holiday 관련 컬럼은 이진 플래그로 변환 후 `groupby('id').max()`로 압축하고, train 고유 컬럼은 `drop_duplicates`로 원본 grain을 복원한 뒤 id 기준 merge하여 원본과 동일한 행 수를 유지하면서 holiday 정보를 손실 없이 반영.

## 시계열 분석 설계

- 33종의 물건 카테고리(family)를 8개 department(Food, Beverages, Care & Household 등)로 묶어 분석
- 수도 Quito 소속 11개 매장의 department별 매출 집계로 시계열 분석 진행 (ADFuller/KPSS로 정상성 확인, ACF/PACF·MSTL로 추세·계절성 확인)
- 두 번째로 매장 수가 많은 Guayaquil로 교차검증 → 동일한 자기상관 구조 확인

## 분석 흐름

1. **테이블 적재 및 조인**: PostgreSQL에 5개 원본 테이블 적재 후 SQL로 LEFT JOIN, 조인 시 발생한 행 뻥튀기 문제 해결
2. **결측치 처리**: transactions(이동평균/Prophet 예측/매장 제외), dcoilwtico(전 영업일 값 대체) 순으로 처리
3. **이상치 확인**: sales, transactions의 이상치 규모·발생 시점 확인, 로그 변환으로 완화
4. **EDA**: family/store/city/state/type/cluster별 매출 패턴, onpromotion과 매출의 관계, dcoilwtico와 매출의 관계(허위상관 이슈 포함), is_event 세부 카테고리별 효과크기 검정
5. **시계열 분석**: department 단위로 정상성 검정, ACF/PACF, MSTL을 통한 추세/계절성/자기상관 구조 확인
6. **파생변수 생성**: 날짜 분해 및 Fourier 변수, 고매출 매장/카테고리 라벨링, lag/rolling/diff 변수 생성
7. **변수 중요도 검증**: SHAP과 permutation_importance로 파생변수 포함 전체 변수의 중요도를 교차 확인
8. **모델링 및 비교**: TimeSeriesSplit + Optuna로 XGBoost 파라미터 튜닝, 파생변수 유무에 따른 RMSLE 비교

## 방법론 노트

- **permutation_importance**: 변수 값을 무작위로 섞은 뒤 성능 하락폭으로 중요도를 측정. SHAP(모델 내부 구조 기반)과 달리 실제 검증 성능에 기반해 더 엄밀한 검증 수단으로 활용, 대신 계산 비용이 더 큼
- **TimeSeriesSplit**: 인덱스 기준으로 과거→미래 순서를 지켜 train/val 분리. `store_nbr × date × family` 구조에서 날짜가 연속 중복되는 문제로 별도 코드 수정 필요
- **모델링**: XGBoost, TimeSeriesSplit(n_splits=5) + Optuna 튜닝, early_stopping=30 적용

## 프로젝트 구조

```
store-sales-time-series-forecasting/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── DETAILED_ANALYSIS.md      # 상세 EDA, 결측치/이상치 처리, 시계열 자기상관 구조
├── sql/
├── notebooks/
```
