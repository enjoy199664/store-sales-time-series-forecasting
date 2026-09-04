# Detailed Analysis

> [README.md](../README.md)의 상세 버전. EDA 세부 결과, 결측치/이상치 처리 로직, 시계열 자기상관 구조 분석, 변수 중요도 비교 결과를 담고 있음.
>
> (📌는 주제의 시작, ⭐는 중요할 수 있는 문단을 의미)

---

# permutation_importance (변수 중요도 확인 알고리즘)의 원리

* 특정 변수의 값을 행끼리 무작위로 섞은(permute) 뒤, 모델 성능이 얼마나 나빠지는지를 측정해서 그 변수의 중요도를 매기는 방식이다. 섞은 뒤 성능 하락 폭이 클수록 그 변수가 예측에 중요했다는 의미이다.
* SHAP은 모델 내부(트리 분기 구조)를 그대로 신뢰하고 각 예측에 대한 변수의 기여도를 계산하는 반면, permutation_importance는 모델을 블랙박스로 두고 실제 검증 데이터에서의 성능 변화를 직접 측정한다는 점에서 차이가 있다. 따라서 모델이 특정 변수에 과적합되어 있어도 SHAP은 이를 그대로 "중요하다"고 보여줄 수 있지만, permutation_importance는 실제 예측 능력에 기반하므로 상대적으로 더 엄밀한 검증 수단으로 여겨진다.
* 다만 변수 개수 × 반복 횟수만큼 검증 데이터에 대한 재예측을 반복해야 하므로 SHAP(트리 구조를 한 번 순회하는 방식)보다 계산 비용이 크다.

# TimeSeriesSplit의 원리

* K-Fold처럼 랜덤하게 섞지 않고, 항상 "과거로 학습, 그 다음 시점으로 검증"하는 구조이다. 폴드 내에서 '인덱스'를 기준으로 train 데이터와 val 데이터를 나누며, data leakage 방지를 위해 train 데이터는 특정 인덱스까지만 포함하고 그 이후 인덱스는 val로 검증한다. 특히 기본(default) TimeSeriesSplit은 폴드가 진행될 때마다 첫 번째 인덱스부터 데이터를 순차적으로 누적해서 추가한다. 예를 들어 fold1이 1~100까지의 인덱스를 포함한다면, fold2는 1~150까지, fold3는 1~200까지로 점점 늘어나는 방식이다.
* 문제는 인덱스를 기준으로 train/val을 나누기 때문에, 이번 데이터처럼 store_nbr × date × family 단위 행 구조(=store_nbr × date별로 family만 달라지는 구조, 즉 date가 연속으로 중복되는 구조)일 경우 별도의 코드 수정이 필요하다.

# 세부 흐름

📌 결측치 확인 ~ 처리과정

**transaction**

* transaction 결측치는 당일 날짜에 매장 휴일 등의 사유로 거래가 없어서 생긴 결측치와, 단순 과실적 오류로 발생한 결측치로 분류된다.
* 고의적 오류: transactions 결측 245,784개 중 매장 휴일이 아니었는데 발생한 결측이 205,656개
* 과실적 오류: transactions 결측 245,784개 중 매장 휴일이었을 때 발생한 결측이 40,128개
* **첫번째 문제점과 처리 방안**: transactions 결측을 가지는 행을 제거할 경우 일부 시계열 데이터가 삭제되어 시계열 분석 결과에 왜곡이 발생할 수 있다. 확인해본 결과 모든 매장에 transactions 과실적 결측이 있었으므로, 과실적 결측이 있는 매장을 지우기보다는 **이동평균으로 결측값을 대체**하는 방안으로 진행한다. (**매장 휴일로 인한 transactions 결측은 단순히 0으로 대체한다**)
* **두번째 문제점과 처리 방안**: 20, 21, 22, 29, 42, 52, 53번 매장처럼 이동평균으로 대체가 안 될 정도로 **transactions 결측 비중이 상대적으로 큰 매장들(전체의 약 20%)은 모델링에서 제외**하였다. 이 판단은 transactions(매장별 당일 총 거래 수)가 타깃 변수(sales) 예측에 큰 비중을 차지할 것이라는 가설에 근거한다.
* **남은 결측치 transactions 18,181개는 holiday(파친차 전투 기념일, 크리스마스)를 반영한 Prophet 모델로 예측하여 처리**한다. Prophet 모델에 반영한 holiday 기준을 파친차 전투 기념일(5월 24일)과 크리스마스(12월 24일)로 잡은 이유는, 해당 날짜에 transactions이 급증하는 시각화 패턴이 발견되었기 때문이다.

**dcoilwtico**

* dcoilwtico(유가지수) 결측치의 패턴은, 유가가 공시되는 날(평일, 거래일)만 데이터가 존재하고 공시되지 않는 주말/공휴일에는 아예 행이 없거나 값이 NULL이라는 것이다. 다행히 결측값을 0으로 처리한 경우는 없었다.
* dcoilwtico 결측값 928,422개를 확인한 결과, 뉴욕상업거래소(NYMEX) 휴일(토, 일)로 인해 발생한 결측값 486개와 미국 공휴일로 인해 발생한 결측값 43개가 테이블 조인 과정에서 부풀려진 것이었다. 즉 이 모든 결측치는 고의적으로 발생한 것(거래소 휴일로 인한 실제 누락값)이므로, **결측치 처리 시 바로 직전 값(전 영업일 값)으로 채운다. 유가는 주변 날짜와 거의 비슷한 수준을 유지하는 편이므로**, 이런 처리가 가능하다고 판단하였다.

📌 이상치 확인 ~ 처리과정

* sales는 이상치가 굉장히 많은 편에 속하는 변수이다. 극단치를 40,000달러 이상으로 잡을 때(총 8개), 특정 기념일(아래 후술)에 몰려있다. 또한 IQR 기준 upper_bound를 넘는 이상치 개수는 총 382,076개(14.63%)이며, 그중 z_score 기준으로 유난히 이상치 개수가 많은 매장은 44, 45, 47, 46, 3, 48, 49, 50, 8, 7, 11, 9, 6, 24, 2, 39, 34, 37, 38번이다.
* 이상치 확인에 쓰인 타깃(sales) 변수와 transaction 변수는, 극단치를 제외한 나머지 이상치를 개별 확인하는 것이 시간 비용 측면에서 어렵고 시계열 데이터 특성상 제거도 고려하기 힘들다고 판단하여, **단순 로그변환으로 모델링에서의 영향을 완화시키기로 한다**.
* 이상치 개수 평균 기준으로도 이상치가 유난히 많은 매장은 44, 45, 47, 46, 3, 48, 49, 50, 8, 7, 11, 9, 6, 24, 2, 39, 34, 37, 38번으로 동일하다. 다만 매장별 이상치 보유 개수의 편차(표준편차 약 3,517개)가 커서, 매장에 따라 이상치 비중 차이가 상당하다.
* (참고용) 매출 극단치(40,000달러 이상) 발생일에 해당되는 기념일은 다음과 같다:
1. 2016년 마나비 지진 발생 후 10일째를 표시하는 기념/추모 이벤트
2. 같은 지진의 16일째 표시
3. 로하(Loja) 시의 창립기념일 (지역 공휴일)
4. 케베도(Quevedo)가 군(canton)으로 승격된 걸 기념하는 지역 기념일
5. 암바토(Ambato) 시의 독립 기념일
6. 마나비 지진 이후 2일째
7. 리오밤바(Riobamba) 시 승격 기념일 + 마나비 지진 5일째가 같은 날짜에 발생

📌 EDA

* sales=0 비율이 family별로 얼마나 다른가?
  매출 0 비중이 많은 물건 카테고리, 즉 상대적으로 수요가 적은 카테고리(z_score 기준. 다만 분포의 정규성을 별도로 확인하지는 않았으나, 표본 크기가 크므로 CLT를 만족한다고 가정)는 다음과 같았다: 'BOOKS', 'BABY CARE', 'SCHOOL AND OFFICE SUPPLIES', 'HOME APPLIANCES', 'LADIESWEAR', 'MAGAZINES', 'PET SUPPLIES', 'HARDWARE', 'LAWN AND GARDEN', 'PLAYERS AND ELECTRONICS', 'CELEBRATION', 'HOME CARE', 'HOME AND KITCHEN II', 'HOME AND KITCHEN I'
* family별로 onpromotion(프로모션 진행 횟수)이 다른가?
  z_score > 0 기준으로 평균적인 프로모션 진행 수가 많은 카테고리는 다음과 같았다: 'GROCERY I', 'PRODUCE', 'BEVERAGES', 'DAIRY', 'CLEANING', 'DELI', 'BREAD/BAKERY', 'MEATS', 'PERSONAL CARE'
* sales 분포가 가장 높은 물건 카테고리(family)는?
  z_score > 0 기준: 'GROCERY I', 'BEVERAGES', 'PRODUCE', 'CLEANING', 'DAIRY', 'BREAD/BAKERY'. **즉 프로모션 진행 수가 많던 카테고리 중 'MEATS', 'PERSONAL CARE', 'DELI'를 제외한 나머지와 일치한다.**
* onpromotion과 sales의 선형성(onpromotion은 sales 예측 중요도가 높은가?)
  명확한 추세선이 확인되어, **프로모션 빈도가 높을수록 매출 관여가 높은 카테고리라고 해석할 수 있다**.
* z_score 0 이상을 기준으로(정규분포 미확인) 평균 매출이 높은 매장을 분류하면?
  **3, 6, 7, 8, 9, 11, 24, 44, 45, 46, 47, 48, 49, 50, 51번 매장**
* store type별로 dcoilwtico(유가지수)와 sales의 선형성을 확인 (dcoilwtico와 sales의 선형성이 짙다면 dcoilwtico는 예측 중요도가 높을 수 있음)
1. 가설: 유가가 높을 때(dcoilwtico 값이 클 때) → 에콰도르의 석유 수출 수입 증가 → 정부 재정 여유 → 공공지출/보조금 확대 가능성 → 국가 전체 경기가 좋아짐 → 국민 소비 여력 증가 → 매출 증가 가설
2. 시각화 결과: 오히려 유가가 낮을 때 매출이 올라가는 특이한 모습을 보인다. 그러나 유가지수 추세 그래프를 같이 보면 유가지수는 기간 내내 하락하는 모습을 보인다. 즉 기간이 지날수록 다른 외부 요인으로 매출이 오른 것을, 같은 시기에 유가지수가 떨어진 것과 맞물려 착각할 수 있으므로 이 부분은 별도 검증이 필요하다.
* 각 주/도시에 위치한 매장 번호를 탐색
  3, 6, 7, 8, 9, 11, 24, 44, 45, 46, 47, 48, 49, 50, 51번처럼 **평균 매출이 상대적으로 높은 매장들은 주로 Quito(수도) 또는 Guayaquil에 다수 분포한다**.
* 각 주(state)별로 매장들의 매출 평균이 다른가?
  시각적으로는 state별 sales 평균에 차이가 있음을 확인할 수 있으나, 통계적 검증을 하지 않았으므로 확정할 사항은 아니다. 일부 state는 매장을 단 하나만 가지고 있어 표본 크기 문제도 유의해야 한다.
* 매장 타입(type)별 sales 평균을 확인하면
  중간값과 평균 모두 A > D > B > E > C 순으로 차이가 나는 편이다.
* cluster별 sales 분포
  중간값이 높은 순으로, 5번 > 11번 > 8번 > 14번 > 17번 > 13번 > 2번 > 4번 > 1번 > 9번 > 6번 > 12번 > 16번 > 10번 > 15번 > 7번 > 3번 (왼쪽에 위치할수록 매출 중간값이 높은 클러스터)
* transactions(당일 거래량)과 sales(당일 해당 카테고리(family) 매출)의 선형관계
  평균 매출이 상대적으로 높은 매장들 기준으로 매우 일관된 선형 패턴을 보인다. 따라서 **거래가 많을수록 매출이 증가하는 직관적인 패턴을 관찰할 수 있다**. 별도로 매장별 두 변수의 상관관계를 확인한 결과, **매장 평균 상관계수는 예상대로 0.60으로 높은 편이다**.
* is_event(기념일이 존재하는 날짜)에 해당하는 날짜 × 매출 데이터로부터, 전체 데이터에 기록된 기념일의 종류를 확인하였다
1. 종교/전통 기념일: Dia de la Madre(어머니의 날), Dia de la Madre-1(어머니의 날 하루 전), Dia del Trabajo(노동절)
2. 쇼핑/상업 이벤트: Black Friday, Cyber Monday
3. 2014 브라질 월드컵 관련(에콰도르 국가대표 경기 + 대회 일정): Inauguracion Mundial de futbol Brasil(월드컵 개막), Mundial de futbol Brasil 등
4. 도시/지역 창립·승격 기념일(Cantonizacion=군 승격, Fundacion=창립, Provincializacion=주 승격): Cantonizacion del Puyo, Cantonizacion de Latacunga, Cantonizacion de Riobamba, Fundacion de Machala, Provincializacion de Imbabura
5. 2016 마나비 지진 관련(지진 발생일 기준 +N일 연속 기록): Terremoto Manabi(지진 당일), Terremoto Manabi+1 ~ Terremoto Manabi+30(지진 이후 1일째부터 30일째까지, 총 31개 항목)
* is_event=1과 is_event=0 간 평균 매출 차이, 즉 기념일과 기념일이 아닌 날 사이의 평균 매출 차이는?
  모수 t검정 결과 평균 차이는 유의하지만, 효과크기 절댓값이 0.05로 크기 차이는 미약하다. 즉 전반적으로 차이가 크지는 않지만, 특정 기념일에 해당하는 날짜에 매출이 더 크다. 다만 이 결과가 특정 물건 카테고리(family)별로도 다른지는 별도 검증이 필요하다.
* 2016년 마나비 지진 관련 날짜와 기념일이 없는 날짜 사이에 매출 차이가 있을까?
  헤지스 g 효과크기 검정 결과, 기념일이 없는 일반 날짜의 평균 매출과 마나비 지진 당일 또는 이후 30일 동안의 평균 매출 사이에 차이가 있으나, **전반적으로는 수치가 약 0.17로 그리 크지 않다. 그러나 식품/음료 등 재난 관련 물건 카테고리(GROCERY I, GROCERY II, BEVERAGES, CLEANING, PERSONAL CARE, HOME CARE, DAIRY, BREAD/BAKERY, FROZEN FOODS, PREPARED FOODS, EGGS, HARDWARE)로 한정하면 평균 매출 차이 크기가 0.85까지 뛰어, 일부 카테고리에서 매출이 폭증하였다.**
* 종교/전통 기념일(Dia de la Madre, Dia de la Madre-1, Dia del Trabajo)
  모든 물건 카테고리를 고려했을 때, 종교 기념일에 해당하는 날짜의 전반적인 매출이 아주 미세하게 더 높다.
* 쇼핑/상업 이벤트(Black Friday, Cyber Monday)
  모든 물건 카테고리를 고려했을 때, 블랙 프라이데이 같은 쇼핑/상업 이벤트 날짜의 평균 매출이 더 높지만, 기념일이 아닌 날과의 차이는 수치상 0.11에 불과하다. 다만 마나비 지진 때와 마찬가지로, **HOME APPLIANCES, PLAYERS AND ELECTRONICS, HOME AND KITCHEN I, HOME AND KITCHEN II, HARDWARE, CELEBRATION 등 특정 물품의 매출이 급상승한다(효과크기 0.38).**
* 2014 브라질 월드컵 관련(에콰도르 국가대표 경기 + 대회 일정)
  기념일 여부에 따른 평균 차이는 크지 않다. 다만 특정 물품의 매출 증가량을 확인하면 차이가 클 수 있다.
* 도시/지역 창립·승격 기념일(Cantonizacion del Puyo, Cantonizacion de Latacunga, Cantonizacion de Riobamba, Fundacion de Machala, Provincializacion de Imbabura)
  기념일 여부에 따른 평균 차이는 크지 않다. 다만 특정 물품의 매출 증가량을 확인하면 차이가 클 수 있다.
* **결론적으로 대다수 변수가 예측 변수로 고려될 만하다. 특히 기념일과 평일 간 특정 물품(family)의 매출(sales) 차이가 눈에 띄므로, is_event × family 조합이나 transactions, dcoilwtico 같은 개별 변수들이 sales 예측에 기여할 것으로 기대된다.**

📌 시계열 분석 / 자기상관 구조 확인 결과

* department 파생변수는 원래 데이터에 없는 변수이나, 시간 절약을 위해 비슷한 family(물건 카테고리)를 묶어 시계열 분석용으로 별도 형성한 변수이다.
* **모든 department의 공통점은 당일 매출이 7일 전/365일 전 값과 연관성이 있다는 것이다(lag_7, lag_365).** 반면 fashion & beauty department처럼 매출의 자기상관이 5일/8일 주기로 발생하는 경우도 있었다.
* **모든 department의 또 다른 공통점은 타깃(sales)의 추세가 모두 우상향한다는 것이다.** 이는 2014~2015년 사이 유가지수가 폭락하는 시각화 결과와 연결지어, 유가 폭락으로 떨어졌던 Quito 소속 매장들의 매출이 점차 경제 회복에 따라 상승하는 패턴으로 판단하였다.
* 앞서 확인한 시계열 패턴 및 자기상관 구조가 다른 city의 매장들에서도 동일하게 나타나는지 확인하기 위해, 두 번째로 매장 수가 많은 city = Guayaquil(24, 26, 28, 30, 32, 34, 51번)로 교차검증을 진행하였다. department = food(식료품)로 한정했을 때 시계열과 자기상관 구조에 차이가 없었으므로, 다른 department도 비슷할 것이라 가정하였다.
* 타깃인 sales를 제외하고 dcoilwtico(유가지수)의 자기상관 구조도 확인하였으나, 별다른 패턴을 발견하지 못하였다.

📌 파생변수 생성

* 이상치 확인 과정에서 transactions(당일 매장 총 거래 수)가 매년 5월 첫째~둘째 주와 크리스마스에 근접한 주(12월 21일~)에 값이 급증하는 패턴을 포착하여 → `transaction_upsurge_week` 생성
```python
df_feature['transaction_upsurge_week'] = (((df_feature['month'] == 5) & (df_feature['day'] <= 14)) | ((df_feature['month'] == 12) & (df_feature['day'] >= 20))).astype(int)
```
* 모델에 date를 그대로 넣을 수 없어 분해한다 → 날짜 관련 변수 'day', 'month', 'week', 'year'
* 모델은 분해된 날짜의 순환성을 스스로 학습하지 못하므로 별도의 Fourier 변수를 만든다 → 'sin_dow', 'cos_dow' 등
```python
df_feature['sin_dow'] = np.sin(2 * np.pi * df_feature['dow'] / 7)
df_feature['cos_dow'] = np.cos(2 * np.pi * df_feature['dow'] / 7)
df_feature['sin_day'] = np.sin(2 * np.pi * df_feature['dayofyear'] / 365.25)
df_feature['cos_day'] = np.cos(2 * np.pi * df_feature['dayofyear'] / 365.25)
```
* z_score 기준으로 평균 매출이 높았던 매장들을 별도로 라벨링한다(다만 이미 city라는 매장 묶음 분류 변수가 있으므로 영향력은 낮을 것이라 가정) → `high_sales_store_nbr`
```python
df_feature['high_sales_store_nbr'] = df_feature['store_nbr'].isin([3, 6, 7, 8, 9, 11, 24, 44, 45, 46, 47, 48, 49, 50, 51]).astype(int)
```
* z_score 기준으로 인기가 많은 물건 카테고리를 별도로 라벨링한다 → `high_sales_family`
```python
target_families = ['GROCERY I', 'BEVERAGES', 'PRODUCE', 'CLEANING', 'DAIRY', 'BREAD/BAKERY']
df_feature['high_sales_family'] = df_feature['family'].isin(target_families).astype(int)
```
* 자기상관 구조 분석 결과, 수도 Quito 소속 매장들에서 팔리는 물건들의 매출은 모두 7일/365일 자기상관 구조를 가지고 있었다. 다만 특정 카테고리에서는 5일/8일 주기 자기상관 구조도 존재했다 → lag 변수
```python
df_feature['lag_5']   = df_feature.groupby(['store_nbr', 'family'])['sales'].shift(5)
df_feature['lag_6']   = df_feature.groupby(['store_nbr', 'family'])['sales'].shift(6)
df_feature['lag_7']   = df_feature.groupby(['store_nbr', 'family'])['sales'].shift(7)
df_feature['lag_365'] = df_feature.groupby(['store_nbr', 'family'])['sales'].shift(365)
```
* 수도 Quito 소속 매장들에서 팔리는 물건들의 매출은 모두 우상향 추세를 가지고 있다 → rolling 변수
```python
df_feature['rolling_7']   = df_feature.groupby(['store_nbr','family'])['sales'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
df_feature['rolling_365'] = df_feature.groupby(['store_nbr','family'])['sales'].transform(lambda x: x.shift(1).rolling(365, min_periods=1).mean())
```
* 그 외 → 매출 차분 값(sales_diff), 유가지수 추세 반영(dcoilwtico_rolling_7)
```python
df_feature['sales_diff'] = df_feature.groupby(['store_nbr','family'])['sales'].transform(lambda x: x.shift(1).diff())
oil_unique['dcoilwtico_rolling_7'] = oil_unique['dcoilwtico'].rolling(7, min_periods=1).mean()
```

📌 XGBoost(타깃: sales) 변수 중요도(SHAP)와 permutation_importance 결과 비교

* SHAP 중요도 기준 상위 20개 변수:
1. rolling_7 (shap 값이 압도적으로 높음)
2. onpromotion
3. lag_7
4. rolling_365
5. lag_6
6. lag_5
7. sales_diff
8. transactions
9. sin_dow
10. cluster
11. city
12. dcoilwtico
13. high_sales_family
14. cos_day
15. dcoilwtico_rolling_7
16. lag_365
17. year
18. is_dow_end
19. sin_day
20. high_sales_store_nbr

* permutation_importance:
1. rolling_7 (importance 평균이 압도적으로 높음)
2. lag_7
3. lag_6
4. lag_5
5. onpromotion
6. rolling_365
7. sales_diff
8. transactions
9. cluster
10. city
11. sin_dow
12. lag_365
13. high_sales_family
14. type
15. high_sales_store_nbr
16. cos_day
17. sin_day
18. cos_dow
19. sin_week
20. is_dow_end

* 결과 비교:
1. **rolling_7은 두 방법 모두에서 압도적 1위이다. 서로 다른 원리로 계산되는 두 지표가 일치한다는 것은, 이 피처가 진짜 핵심 피처라는 강한 신호이다.**
2. **상위 8개(rolling_7, onpromotion, lag_7, rolling_365, lag_6, lag_5, sales_diff, transactions)는 순서만 약간 다를 뿐 구성이 거의 동일하다.**
3. dcoilwtico, dcoilwtico_rolling_7, year는 SHAP 상위 20위에는 있지만 permutation_importance 상위 20위에는 없다. 반대로 type, high_sales_store_nbr은 permutation_importance에서는 상위권인데 SHAP 목록에서는 순위가 다르게 나타난다. 이는 해당 변수들이 다중공선성을 가질 가능성이 높다는 것을 시사한다. 다만 본 프로젝트는 파생변수 생성 전/후 모델의 RMSLE 비교가 목적이므로, 이번 검증에서는 모든 변수를 그대로 사용하는 것으로 정리하였다.

📌 파생변수 생성 완료 모델 튜닝 및 파생변수가 없는 XGB 모델과의 성능 비교

* 모델은 XGBoost를 사용하였다.
* 모델 튜닝에는 TimeSeriesSplit(n_splits=5)과 Optuna를 활용하였다.
* 과적합 방지를 위해 early_stopping=30을 적용하였다. (즉 폴드 내에서 XGB 트리가 다음 트리로 넘어갈 때마다 val 기준 RMSLE를 계산했을 때, 30회 이상 val RMSLE가 개선되지 않으면 해당 폴드를 조기 종료한다.)
* 파라미터 튜닝 trial 횟수는 시간 절약을 위해 30회로 설정하였다(5개 폴드 × 30회, 총 150폴드).
* 다만 **파생변수가 없는 모델은 파라미터를 공유하지않고 별도로 튜닝하였다. 대신 단순 비교용이므로 시간 절약을 위해 trial 횟수는 10회, 폴드는 4개로 지정하였다.**
* 최적화 파라미터 대상: n_estimators, max_depth, learning_rate, subsample, colsample_bytree, colsample_bylevel, reg_alpha, reg_lambda, min_child_weight, gamma

* 최종 튜닝 파라미터 (파생변수 포함 모델):
```
n_estimators: 1100
max_depth: 7
learning_rate: 0.02257264111146722
subsample: 0.6143310004094844
colsample_bytree: 0.9900823708140161
colsample_bylevel: 0.8691409807903002
reg_alpha: 0.0012011350983471012
reg_lambda: 1.5123160294074603e-08
min_child_weight: 9
gamma: 0.8369510238608195
```

* 최종 튜닝 파라미터 (파생변수 없는 모델):
```
n_estimators: 1300
max_depth: 5
learning_rate: 0.10033937350669286
subsample: 0.9458474974259368
colsample_bytree: 0.8456750543818731
colsample_bylevel: 0.9627594293898379
reg_alpha: 0.22059428603429015
reg_lambda: 0.12062608703258904
min_child_weight: 5
gamma: 0.05305265166243467
```

* (파생변수로 학습한 모델) 교차검증 결과: **평균 RMSLE 0.0971 (표준편차 0.0085) (평균적으로 예측이 실젯값 대비 약 9.7% 벗어남)**
* relative error(상대 오차): **sales 평균 기준 22.12%, 중앙값 기준 15.76%**
* (파생변수 없는 모델) 교차검증 결과: **평균 RMSLE 0.2611 (표준편차 0.0492) (평균적으로 예측이 실젯값 대비 약 26.1% 벗어남)**
* relative error: **sales 평균 기준 59.47%, 중앙값 기준 42.38%**

---

# 결과

* **파생변수(시계열 분석 및 자기상관 구조 기반 lag/rolling/Fourier 변수 등)를 추가한 모델이 그렇지 않은 모델보다 확연히 우수한 성능을 보였다.** 평균 RMSLE 기준 0.0971 vs 0.2611로, 파생변수가 없는 모델은 파생변수가 있는 모델 대비 오차가 약 2.7배 컸다. relative error로 보면 sales 평균 기준 22.12% vs 59.47%로, 시계열 분석을 통해 확인한 자기상관 구조(lag_5/6/7/365)와 추세(rolling_7/365)를 변수로 반영하는 것이 예측 정확도에 결정적인 영향을 미쳤다.
* SHAP과 permutation_importance 두 지표 모두에서 rolling_7이 압도적 1위, 그리고 상위 8개 변수(rolling_7, onpromotion, lag_7, rolling_365, lag_6, lag_5, sales_diff, transactions)의 구성이 거의 일치했다. 서로 다른 원리로 계산되는 두 지표가 같은 결론에 도달했다는 것은, 시계열 분석 단계에서 확인한 자기상관 구조(7일/365일 주기)가 실제로 모델이 학습한 핵심 신호였다는 것을 뒷받침한다.
* EDA 단계에서 발견한 dcoilwtico(유가지수)와 sales의 관계는 실제로는 허위 상관에 가까웠다는 점도 변수 중요도 결과로 재확인되었다. dcoilwtico, dcoilwtico_rolling_7, year는 SHAP 상위권에는 있었지만 permutation_importance 상위권에는 없었는데, 이는 유가지수가 시간 추세와 강하게 얽혀 있어(2014~2015년 유가 폭락과 매출 우상향 추세가 같은 시기에 겹침) 모델이 이 변수에 어느 정도 의존은 하되, 실제로 셔플했을 때는 다른 시간 관련 변수(연도, lag 등)가 그 정보를 상당 부분 대체할 수 있었기 때문으로 해석된다.
* is_event(기념일)는 전체 데이터를 뭉쳐서 보면 평균 매출 차이의 효과크기가 크지 않았지만(헤지스 g 0.05~0.17 수준), 재난·비상 상황과 관련된 물건 카테고리(GROCERY I, BEVERAGES, CLEANING 등)로 한정하면 효과크기가 0.85까지 뛰었다. 이는 전체 평균으로 뭉뚱그려 변수 중요도나 효과크기를 판단하면 특정 카테고리에 집중된 신호가 희석되어 과소평가될 수 있다는 것을 보여주며, family 단위의 세분화된 분석이 이 데이터셋에서 특히 중요하다는 것을 시사한다.
* 종합하면, 이 프로젝트는 (1) 원본 테이블 간 구조 불일치로 인한 조인 문제를 식별하고 그것을 해결하는 데이터 엔지니어링 과정, (2) 결측치의 발생 원인을 성격별로 구분하여 차등 처리하는 판단, (3) 시계열 분석으로 확인한 자기상관/추세 구조를 실제 파생변수로 전환하고 그 효과를 정량적으로 검증하는 전체 파이프라인을 통해, 단순히 모델을 학습시키는 것을 넘어 "왜 이 변수가 예측에 기여하는가"를 각 단계에서 근거 있게 설명할 수 있는 결과를 얻었다는 데 의의가 있다.
