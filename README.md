# 기후위기 취약 상권 영향 분석 — 제14회 2026 빅콘테스트 AI데이터 분석 분야

2025년 7\~12월 서울 강남구와 강원 춘천시의 카드 매출이 폭염, 비 같은 이상기상 날에 어떻게 달라지는 지 보고, 날씨에 취약한 상권을 찾는 프로젝트입니다.


> 웹페이지: https://climatecommercialresearchinstitute.vercel.app <br>
> 데이터셋: https://drive.google.com/file/d/1N_LXSvcclgdKPVI84178Q011p4Kloaty/view?usp=drive_link

- 분석은 **EDA → 모형 → 활용** 세 단계입니다. EDA(노트북 01\~03)에서는 어떤 기상현상이 업종별로 매출을 몇 %바꾸는지 봅니다.
- 모형(04\~06)에서는 달력 주기를 걷어 낸 뒤 기온·강수가 업종·지역별로 매출을 얼마나 움직이는지 잽니다(팀 모형: 업종별 HGAM, 공통 업종 17개).
- 07\~09는 그 효과를 상권·행정동과 웹페이지로 옮깁니다(하루 매출이 크게 흔들리는 4개를 뺀 다운스케일링 업종 13개).
- 노트북 10은 그 결과로 **지역 × 업종의 예상 피해 규모**(하루 피해액, 순피해, 하반기 기대피해)를 내고, **우선 지원 대상**을 1차 지역 × 업종(기대피해) → 2차 상권(월 임대료 부담률 상승분, 임대료가 연결되지 않은 상권은 매출 변화율) → 3차 상권 안 업종 순서로 고릅니다.

## 폴더

```
├── README.md
├── run_clear.ps1 / run_clear.sh  처음부터 끝까지 한 줄로 (Windows / 맥). 분석 환경을 이 폴더 안에 만든 뒤 run_clear.py를 돌림
├── run_clear.py               한글 파일 이름 맞추기 → 이전 결과 지우기 → run_all.py 전체 실행
├── make_bundle.py             원자료를 넣은 이 폴더를 배포용 zip 하나로 (한글 이름이 Windows·맥에서 안 깨지게)
├── run_all.py                 원자료 확인 → 전처리 → 팀 공유 표 → 행정동·상권 배분 규칙 → 노트북 01~10 (한 번에 실행)
├── environment.yml            분석 환경 (conda, 버전 고정)
├── environment_lock/          분석 환경 잠금 파일 (win-64.txt: 결과를 만든 Windows 환경 그대로, osx-arm64.txt: Apple Silicon 맥)
├── settings.md                모든 정의값 (메인 설정 1개 + 민감도 목록 1개)
├── code/
│   ├── common.py              설정 읽기와 검사, 파일 읽기·저장
│   ├── preprocess.py          전처리 전부 (단계 1~10)
│   ├── analysis.py            분석 함수
│   ├── modeling.py            팀 모델링 함수 
│   ├── support.py             피해 규모와 지원 대상 선정 함수 
│   ├── team_tables/           팀 공유 표 "지역 × 공통 업종 × 날"을 만드는 스크립트와 공통 업종 정의 표 3개
│   └── allocation/            시·구 매출을 행정동·상권으로 나누는 규칙
├── notebooks/01~10            분석 노트북
├── tools/strip_outputs.py     노트북 출력 지우기 필터 (.gitattributes. 노트북을 출력과 함께 내므로 꺼 둠)
├── dataset/
│   ├── raw/                   원자료 01~17 + README_dataset.txt, MANIFEST.csv, 출처표.csv
│   ├── processed/             전처리 결과 (올리지 않음)
│   └── results/               노트북 결과 (올리지 않음. 05_예측_성능의 fold표 fold_table.csv만 올림)
├── web/                       웹페이지, 탭 두 개 "날짜로 보기"·"월 임대료 부담률" (index.html, app.js, style.css, vendor/, data/data.js). data.js는 노트북 09가 만들고, 심사용 배포를 위해 함께 올림
└── docs/
    ├── A3_부가_데이터_항목.md
    └── team_modeling/         노트북이 대조에 읽는 팀원 R 결과
        ├── 업종별_모델/        팀원이 R로 쓴 업종별 HGAM 코드와 결과표 (팀 모형의 기준 결과)
        └── 경기_떼어두기_대조/  경기 2025년 떼어 두기의 팀원 R 값
```

## 시작하기

### 한 줄로 처음부터 끝까지 (Anaconda 설치 없이)

원자료가 `dataset/raw/`에 든 이 폴더에서 아래 한 줄을 실행합니다.

```
Windows (PowerShell):        powershell -ExecutionPolicy Bypass -File .\run_clear.ps1
맥 (터미널, Apple Silicon):  bash run_clear.sh
```

- 처음 한 번 micromamba(설치 없이 쓰는 파일 하나짜리 conda)를 받아, `environment_lock/`의 잠금 파일대로 분석 환경을 이 폴더 안 `runtime_env/`에 만듭니다. 관리자 권한이 필요 없고 이 폴더 밖에는 아무것도 깔지 않습니다. 다음부터는 만든 환경을 그대로 씁니다.
- 그다음 `run_clear.py`가 한글 파일 이름을 맞추고, 이전 결과(`dataset/processed`, `dataset/results`)를 지운 뒤 `run_all.py`로 원자료 확인 → 전처리 → 팀 공유 표 → 행정동·상권 배분 규칙 → 노트북 01\~10을 돌립니다. 노트북에서 오류가 나도 끝까지 돌고, 마지막에 오류가 난 노트북을 모아 보여 줍니다.
- 필요한 것: 처음 실행 때 인터넷(micromamba와 Anaconda 공식 저장소의 패키지를 받음), 디스크 약 25GB 여유. Windows 10·11 64비트, macOS 12.1 이상 Apple Silicon 맥(인텔 맥은 이 버전의 패키지가 없어 안 됩니다).
- `-ExecutionPolicy Bypass`: Windows는 내려받은 스크립트를 기본으로 막아, 이 한 번만 허용합니다.
- 원자료를 넣은 폴더를 다시 압축해 옮길 때는 운영체제의 압축 대신 `python make_bundle.py <만들 zip 경로>`를 씁니다. 운영체제 압축은 한글 파일 이름이 다른 운영체제에서 깨질 수 있습니다.
- 패키지는 Anaconda 공식 저장소(defaults)에서 받습니다. 결과를 만든 환경과 같은 빌드라야 상권 경계(GEOS) 같은 계산이 같게 나옵니다. 맥은 GEOS(3.9.1)와 계산 라이브러리가 Windows와 달라, 노트북 끝의 재현 점검에서 숫자가 아주 조금 달라 걸릴 수 있습니다.

### 1. 환경 (conda를 쓸 때)

```
conda env create -f environment.yml
conda activate 26bigcontest
```

### 2. 원자료

- 원자료 01\~17을 `dataset/raw/`에 그대로 넣습니다(압축 풀기). 원자료는 저장소에 올리지 않습니다. 파일 이름과 내용은 `dataset/raw/README_dataset.txt`, 출처와 수집 방법은 `dataset/raw/출처표.csv`에 있습니다.
- 넣은 파일이 결과를 만든 파일과 같은지는 `run_all.py`가 `dataset/raw/MANIFEST.csv`의 sha256으로 확인합니다.
- 노트북은 출력(표와 그림)이 든 채로 들어 있어, 돌리지 않고도 결과를 볼 수 있습니다.

### 3. 실행 (분석 환경 안에서)

```
python run_all.py                  # 전부: 원자료 확인 → 전처리 → 팀 공유 표 → 행정동·상권 배분 규칙 → 노트북 01~10
python run_all.py --from 05        # 05 노트북부터
python run_all.py --only 07 08 09  # 이 노트북들만
python run_all.py --only 10        # 예상 피해 규모와 우선 지원 대상만 (08·09 결과가 있어야 함)
python run_all.py --keep-going     # 노트북에서 오류가 나도 다음 노트북으로 계속
python run_clear.py                # 이전 결과를 지우고 전부 (run_clear.ps1·run_clear.sh가 부르는 것)
```

- 셀 하나라도 오류가 나면 멈춥니다(`--keep-going`이면 계속). 노트북 끝의 "재현 점검" 셀은 이 자료로 나와야 하는 값을 확인하므로, 여기서 멈추면 원자료나 환경이 다르다는 뜻입니다.
- 걸린 시간은 `dataset/results/run_log.csv`에 남습니다.
- 팀 공유 표("지역 × 공통 업종 × 날", `code/team_tables/make_team_tables.py`)는 04·05·06 노트북과, 팀 모형의 효과를 읽는 08~10 노트북이 읽습니다. 전체 실행에서는 전처리 뒤에 다시 만들고, 일부만 돌릴 때는 표가 없을 때만 만듭니다.
- 행정동·상권 배분 규칙(`code/allocation/`)은 08·09 노트북이 읽습니다.
  경기 유동인구와 경기 행정동 카드를 원자료에서 다시 읽는 앞 단계(약 8분)와 학습 재료(`build_inputs.py`)는 결과 파일이 있으면 건너뛰고, 업종마다 배우고 시험하는 단계(`learn_weights.py`, 약 20초)는 08·09를 돌릴 때마다 다시 합니다.
  원자료나 `settings.md`의 `allocation` 절을 바꿨으면 `dataset/results/allocation/` 폴더를 지우고 돌립니다.
- 08~10은 04 노트북이 저장한 팀 모형(`dataset/results/04_효과_모형/hgam_models.pkl`)을 읽으므로 04 뒤에 돌립니다. 10은 08의 결과(`term_effects.csv`)를 읽으므로 08 뒤에 돌립니다.
  효과의 부트스트랩은 04 노트북이 `modeling.hgam.bootstrap`(200번, 씨앗 2026)으로 합니다.
- 웹페이지: 노트북 09가 `web/data/data.js`를 만든 뒤 `web/index.html`을 브라우저로 엽니다. 탭은 "날짜로 보기"(그날 매출과 날씨를 바꾼 매출)와 "월 임대료 부담률"(이상기상으로 바뀐 점포의 임대료 부담, 가정 시나리오) 두 개입니다.
- 시드: 팀 모델링의 겹은 `modeling.cv.seed`(2026)로 정하고, R 코드와 같은 겹이 나옵니다. 부트스트랩과 추출의 씨앗은 위와 같아 다시 돌려도 같게 나옵니다.
