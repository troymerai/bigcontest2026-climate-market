# 기후위기 취약 상권 영향 분석 — 제14회 2026 빅콘테스트 AI데이터 분석 분야

2025년 7\~12월 서울 강남구와 강원 춘천시의 카드 매출이 폭염, 비 같은 이상기상 날에 어떻게 달라지는 지 보고, 날씨에 약한 업종, 연령대, 상권을 찾는 프로젝트입니다.
경기 8개 시의 4년(2022\~2025년 7\~12월) 카드소비는 팀 모형을 함께 학습하고 다음 해 예측으로 점검하는 데, 그리고 행정동·상권 배분 규칙을 배우는 데 씁니다.

> 웹페이지: https://climatecommercialresearchinstitute.vercel.app/

- 분석은 **EDA → 모형** 두 단계입니다. EDA(노트북 01\~03)에서 어떤 기상현상이 업종별로 매출을 몇 % 바꾸는지 보고, 모형(04\~06)에서 달력 주기를 걷어 낸 뒤 기온·강수가 업종·지역별로 매출을 얼마나 움직이는지 잽니다(팀 모형: 업종별 HGAM). 07\~09는 그 효과를 상권·행정동과 웹페이지로 옮깁니다. 노트북 10은 그 결과로 **우선 지원할 지역 × 업종과 상권을 고르고, 단기(소비쿠폰)·장기 대응을 붙이며**, 11은 **지역 예산을 행정동과 상권으로 나눕니다**.

## 폴더

```
├── README.md
├── run_all.py                 원자료 확인 → 전처리 → 팀 공유 표 → 행정동·상권 배분 규칙 → 노트북 01~11 (한 번에 실행)
├── environment.yml            분석 환경 (conda, 버전 고정)
├── settings.md                모든 정의값 (메인 설정 1개 + 민감도 목록 1개)
├── response_cards.csv         업종 묶음별 대응 카드 문구 (10 노트북의 초안을 검토해 옮김. 10 노트북이 초안의 틀로 읽음)
├── code/
│   ├── common.py              설정 읽기와 검사, 파일 읽기·저장
│   ├── preprocess.py          전처리 전부 (단계 1~10)
│   ├── analysis.py            분석 함수
│   ├── modeling.py            팀 모델링 함수 (노트북 04·05·06. 팀 모형 업종별 HGAM과 비교 모델. 팀의 R 코드를 옮긴 것)
│   ├── support.py             지원 대상 선정과 대응 함수 (노트북 10: 순피해, 장기 기후 기대피해, 선정 알고리즘, 소비쿠폰 상쇄율, 경기 백테스트. 노트북 11: 예산 배분)
│   ├── team_tables/           팀 공유 표 "지역 × 공통 업종 × 날"을 만드는 스크립트와 공통 업종 정의 표 3개
│   └── allocation/            시·구 매출을 행정동·상권으로 나누는 규칙: 경기 검증 자료와 학습 재료 만들기, 업종마다 배우고 시험 (배분 계산은 팀원이 만든 allocation_core.py를 그대로 씀)
├── notebooks/01~11            분석 노트북 (10: 지원 대상과 대응, 11: 예산 배분)
├── tools/strip_outputs.py     노트북 출력 지우기 필터 (.gitattributes. 노트북을 출력과 함께 내므로 꺼 둠)
├── dataset/
│   ├── raw/                   원자료 01~16 (올리지 않음) + README_dataset.txt, MANIFEST.csv, 출처표.csv
│   ├── processed/             전처리 결과 (올리지 않음)
│   └── results/               노트북 결과 (올리지 않음. 05_예측_성능의 겹 표 fold_table.csv만 올림)
├── web/                       웹페이지 "날짜로 보기" (index.html, app.js, style.css, vendor/, data/data.js). data.js는 노트북 09가 만들고, 심사용 배포를 위해 함께 올림
└── docs/
    ├── A3_부가_데이터_항목.md
    ├── team_modeling/         노트북이 대조에 읽는 팀원 R 결과
    │   ├── 업종별_모델/        팀원이 R로 쓴 업종별 HGAM 코드와 결과표 (팀 모형의 기준 결과. 04·05 노트북이 읽음)
    │   └── 경기_떼어두기_대조/  경기 2025년 떼어 두기의 팀원 R 값 (06 노트북이 읽음)
    └── support/               지역 × 업종 상황별 정책표(지역_업종별_상황별_정책표.md, 노트북 10이 만듦)
```

## 시작하기

### 1. 환경

```
conda env create -f environment.yml
conda activate 26bigcontest
```

- 결과를 만든 환경과 같은 버전입니다(Anaconda defaults 채널). 팀 모델링의 트리 모델(xgboost, lightgbm)도 들어 있습니다. 다른 채널(conda-forge)로 설치하면 GEOS 같은 라이브러리 버전이 달라 상권 경계가 미세하게 달라지고 노트북 재현 점검에서 멈출 수 있습니다.

### 2. 원자료

- 원자료 01\~16을 `dataset/raw/`에 그대로 넣습니다(압축을 풀지 않음). 원자료는 저장소에 올리지 않습니다. 파일 이름과 내용은 `dataset/raw/README_dataset.txt`, 출처와 수집 방법은 `dataset/raw/출처표.csv`에 있습니다.
- 넣은 파일이 결과를 만든 파일과 같은지는 `run_all.py`가 `dataset/raw/MANIFEST.csv`의 sha256으로 확인합니다.
- 노트북은 출력(표와 그림)이 든 채로 들어 있어, 돌리지 않고도 결과를 볼 수 있습니다.

### 3. 실행

```
python run_all.py                  # 전부: 원자료 확인 → 전처리 → 팀 공유 표 → 행정동·상권 배분 규칙 → 노트북 01~11
python run_all.py --from 05        # 05 노트북부터
python run_all.py --only 07 08 09  # 이 노트북들만
python run_all.py --only 10        # 지원 대상과 대응만 (08 결과가 있어야 함)
python run_all.py --only 11        # 예산 배분만 (10 결과가 있어야 함)
```

- 셀 하나라도 오류가 나면 멈춥니다. 노트북 끝의 "재현 점검" 셀은 이 자료로 나와야 하는 값을 확인하므로, 여기서 멈추면 원자료나 환경이 다르다는 뜻입니다.
- 걸린 시간은 `dataset/results/run_log.csv`에 남습니다.
- 팀 공유 표("지역 × 공통 업종 × 날", `code/team_tables/make_team_tables.py`)는 04·05·06 노트북과, 팀 모형의 효과를 읽는 08~11 노트북이 읽습니다. 전체 실행에서는 전처리 뒤에 다시 만들고, 일부만 돌릴 때는 표가 없을 때만 만듭니다.
- 행정동·상권 배분 규칙(`code/allocation/`)은 08·09·11 노트북이 읽고, 10·11은 경기 검증용 표(`dataset/results/allocation/경기_검증용_표/`)와 배분 시험의 오차를 경기 백테스트와 구간에 읽습니다.
  경기 유동인구와 경기 행정동 카드를 원자료에서 다시 읽는 앞 단계(약 8분)와 학습 재료(`build_inputs.py`)는 결과 파일이 있으면 건너뛰고, 업종마다 배우고 시험하는 단계(`learn_weights.py`, 약 20초)는 08~11을 돌릴 때마다 다시 합니다.
  원자료나 `settings.md`의 `allocation` 절을 바꿨으면 `dataset/results/allocation/` 폴더를 지우고 돌립니다.
- 08~11은 04 노트북이 저장한 팀 모형(`dataset/results/04_효과_모형/hgam_models.pkl`)을 읽으므로 04 뒤에 돌립니다. 10은 08의 결과(`term_effects.csv`, `region_bundles.csv`, `main/composition.csv`)를 읽으므로 08 뒤에,
  11은 10의 결과(`cells.csv`, `rate_draws.csv`, `market_cards.csv`)를 읽으므로 10 뒤에 돌립니다. 효과의 부트스트랩은 04 노트북이 `modeling.hgam.bootstrap`(200번, 씨앗 2026)으로 하고, 10·11의 추출 씨앗은 `support.priority.seed`(20261015)와 `support.budget.seed`(20261016)입니다.
- 웹페이지: 노트북 09가 `web/data/data.js`를 만든 뒤 `web/index.html`을 브라우저로 엽니다.
- 시드: 팀 모델링의 겹은 `modeling.cv.seed`(2026)로 정하고, R 코드와 같은 겹이 나옵니다. 부트스트랩과 추출의 씨앗은 위와 같아 다시 돌려도 같게 나옵니다.
