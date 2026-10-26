"""전체 실행: 원자료 확인 → 전처리(code/preprocess.py) → 팀 공유 표 → 행정동 배분 규칙 → 노트북 01~10을 번호 순서대로 실행하고 출력을 노트북에 저장한다.

    처음부터 끝까지 한 번에: Windows는 run_clear.ps1, 맥은 run_clear.sh (README "실행 방법"). 아래는 분석 환경 안에서 직접 돌릴 때
    python run_all.py                    # 전부 (경기 카드 전처리 포함. 걸리는 시간은 README "걸리는 시간과 PC")
    python run_all.py --from 05          # 05 노트북부터 (전처리와 원자료 확인은 건너뜀)
    python run_all.py --only 08 09 10    # 이 노트북들만 (전처리와 원자료 확인은 건너뜀)
    python run_all.py --no-check         # 원자료 sha256 확인을 건너뜀 (6GB를 읽는 데 1~2분)
    python run_all.py --keep-going       # 노트북에서 오류가 나도 다음 노트북으로 계속하고, 끝에 오류 난 노트북을 모아 보여 줌

- 원자료(dataset/raw의 01~16과 부가 데이터셋 17)가 MANIFEST.csv의 sha256과 다르면 멈춘다. 받은 원자료가 같은지 보는 것이다.
- 팀 공유 표("지역 × 공통 업종 × 날", code/team_tables/make_team_tables.py)는 노트북 04·05·06·08·09·10이 읽는다.
  전체 실행에서는 전처리 뒤에 항상 다시 만들고, 일부만 돌릴 때는 그 노트북이 들어 있는데 표가 없을 때만 만든다.
- 행정동 배분 규칙(code/allocation/의 스크립트 5개: 경기 유동인구, 경기 행정동 카드, 검증용 표, 학습 재료, 업종마다 배우기)은 노트북 08·09·10이 읽는다.
  경기 유동인구·경기 행정동 카드 요약(각 약 3분), 검증용 표(약 1분 30초), 학습 재료(약 20초)는 결과 파일이 있으면 건너뛰고,
  업종마다 배우기(약 20초)는 08~10을 돌릴 때마다 다시 한다. 원자료나 settings.md의 allocation 절을 바꿨으면 dataset/results/allocation/ 폴더를 지우고 돌린다.
- 08·09·10 노트북은 04 노트북이 저장한 업종별 HGAM(dataset/results/04_효과_모형/hgam_models.pkl)을 읽는다. 04를 먼저 돌린다.
- 셀 하나라도 오류가 나면 거기서 멈추고, 오류가 난 상태의 노트북을 저장한 뒤 종료 코드 1을 낸다 (--keep-going이면 다음 노트북으로 계속).
  노트북 끝의 "재현 점검" 셀은 이 자료로 나와야 하는 값을 확인한다. 여기서 멈추면 원자료·환경이 다르다는 뜻이다.
  결과 저장은 재현 점검 셀보다 앞이라, 재현 점검에서만 걸린 노트북 뒤의 노트북은 정상으로 돈다.
- 걸린 시간은 dataset/results/run_log.csv에 덧붙인다 (올리지 않는 폴더).
- 경로는 모두 이 파일이 있는 폴더 기준이다. 정의값은 settings.md에서만 읽는다.
"""
import argparse
import csv
import hashlib
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
RAW = ROOT / "dataset" / "raw"
LOG = ROOT / "dataset" / "results" / "run_log.csv"
TEAM_TABLE_SCRIPT = ROOT / "code" / "team_tables" / "make_team_tables.py"
TEAM_TABLE_NOTEBOOKS = {"04", "05", "06", "08", "09", "10"}  # 팀 공유 표를 읽는 노트북
ALLOCATION_DIR = ROOT / "code" / "allocation"
ALLOCATION_NOTEBOOKS = {"08", "09"}                          # 행정동 배분 규칙 또는 그 경기 검증용 표를 읽는 노트북
# 행정동 배분 규칙을 구하는 단계: (스크립트, 결과 폴더 기준으로 이 파일이 있으면 건너뜀. None이면 늘 돌림)
ALLOCATION_STEPS = [
    ("flow16.py", "경기_행정동_요약/flow16_main_long.parquet"),          # 경기 유동인구 (공식 데이터셋 16)
    ("card_dong.py", "경기_행정동_요약/card_dong_ind_day.parquet"),       # 경기 행정동 × 업종 카드 매출 (공식 데이터셋 12)
    ("stage2_build.py", "경기_검증용_표/alloc_sales.parquet"),            # 검증용 표
    ("build_inputs.py", "경기_학습_입력/flow_weekday.parquet"),           # 학습 재료: 2025년 매출, 세세분류 점포, 유동인구, 면적
    ("learn_weights.py", None),                                          # 업종마다 세세분류 무게와 변환 → 무게_세세분류.csv, 고른_변환.csv
]


def log_row(step: str, sec: float, result: str):
    """
    실행 단계 하나의 걸린 시간을 실행 기록 csv에 덧붙임
    입력: step 단계 이름(글자) / sec 걸린 시간(초) / result 결과 글자("ok" 또는 오류 문구)
    출력: 없음 (dataset/results/run_log.csv에 한 행 덧붙임)
    알고리즘
    1. 폴더를 만들고, 파일이 새로 생기면 열 이름 행(실행 시각, 단계, 걸린 시간(초), 결과)을 먼저 씀
    2. 지금 시각(초까지), 단계, 걸린 시간(소수 첫째 자리까지), 결과를 한 행으로 씀
    """
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["실행 시각", "단계", "걸린 시간(초)", "결과"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), step, round(sec, 1), result])


def check_raw() -> bool:
    """
    원자료 파일이 MANIFEST.csv의 sha256과 같은지 확인함 (받은 원자료가 같은지)
    입력: 없음 (dataset/raw/MANIFEST.csv와 원자료 파일을 읽음)
    출력: 참/거짓 (bool, 모두 같으면 참). 문제 파일은 화면에 출력
    알고리즘
    1. MANIFEST.csv의 행마다 파일을 봄 (README_dataset.txt는 건너뜀)
    2. 파일이 없으면 문제로 적음
    3. 4MB씩 읽어 sha256을 구하고 MANIFEST 값과 다르면 문제로 적음
    4. 문제를 모두 출력하고, 문제가 없으면 참
    """
    rows = list(csv.DictReader(open(RAW / "MANIFEST.csv", encoding="utf-8-sig")))
    bad = []
    for r in rows:
        p = RAW / r["파일"]
        if r["파일"] == "README_dataset.txt":
            continue
        if not p.exists():
            bad.append(f"{r['파일']} (없음)")
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        if h.hexdigest() != r["sha256"]:
            bad.append(f"{r['파일']} (sha256 다름)")
    for b in bad:
        print("  원자료 문제:", b)
    return not bad


def team_table_path() -> Path:
    """
    팀 공유 표(지역 × 공통 업종 × 날) 파일의 위치를 냄
    입력: 없음 (settings.md를 읽음)
    출력: 경로 Path (결과 폴더 아래 settings.md modeling.table 값)
    알고리즘
    1. code 폴더를 import 경로에 넣고 common을 불러옴
    2. 결과 폴더 뒤에 메인 설정의 modeling.table을 붙임
    """
    sys.path.insert(0, str(ROOT / "code"))
    import common
    return common.paths()["results_dir"] / common.get(common.load(), "modeling.table")


def make_team_table() -> bool:
    """
    팀 공유 표(지역 × 공통 업종 × 날)를 만드는 스크립트를 돌림 (전처리 결과만 읽음, 약 12초)
    입력: 없음
    출력: 참/거짓 (bool, 성공하면 참). 표는 스크립트가 파일로 저장
    알고리즘
    1. code/team_tables/make_team_tables.py를 저장소 폴더에서 같은 파이썬으로 돌림
    2. 걸린 시간과 결과를 log_row로 적음
    3. 종료 코드가 0이면 참
    """
    t = time.time()
    print("팀 공유 표 (code/team_tables/make_team_tables.py)", flush=True)
    r = subprocess.run([sys.executable, str(TEAM_TABLE_SCRIPT)], cwd=ROOT)
    log_row("팀 공유 표", time.time() - t, "ok" if r.returncode == 0 else f"error (종료 코드 {r.returncode})")
    return r.returncode == 0


def make_allocation_rules() -> bool:
    """
    행정동 배분 규칙을 구하는 code/allocation/ 스크립트를 순서대로 돌림
    입력: 없음 (ALLOCATION_STEPS: 스크립트 이름, 건너뛸 기준 결과 파일)
    출력: 참/거짓 (bool, 모두 성공하면 참). 결과는 스크립트가 dataset/results/allocation/ 아래에 저장
    알고리즘
    1. 단계마다 기준 결과 파일이 있으면 건너뜀 (오래 걸리는 앞 단계. 기준 파일이 None인 업종마다 배우기는 늘 돌림)
    2. 스크립트를 저장소 폴더에서 화면 출력 없이 돌리고 걸린 시간과 결과를 log_row로 적음
    3. 하나라도 실패하면 바로 거짓
    """
    sys.path.insert(0, str(ROOT / "code"))
    import common
    result_dir = common.paths()["results_dir"] / "allocation"
    for script, done_file in ALLOCATION_STEPS:
        if done_file is not None and (result_dir / done_file).exists():
            print(f"행정동 배분 규칙: {script} 건너뜀 (결과 있음)", flush=True)
            continue
        t = time.time()
        print(f"행정동 배분 규칙: code/allocation/{script}", flush=True)
        r = subprocess.run([sys.executable, str(ALLOCATION_DIR / script)], cwd=ROOT, stdout=subprocess.DEVNULL)
        log_row(f"행정동 배분 규칙 {script}", time.time() - t, "ok" if r.returncode == 0 else f"error (종료 코드 {r.returncode})")
        if r.returncode != 0:
            return False
    return True


def run_notebook(path: Path) -> str:
    """
    노트북 하나를 실행하고 출력을 그 노트북 파일에 저장함
    입력: path 노트북 파일 경로 Path
    출력: 결과 글자 ("ok" 또는 "error: " + 오류 마지막 줄 300자까지). 노트북 파일은 덮어씀
    알고리즘
    1. 노트북을 읽고 python3 커널로 notebooks 폴더에서 실행함 (셀 하나 시간 제한 5400초)
    2. 셀 오류가 나면 거기서 멈추고 오류 마지막 줄을 결과로 둠
    3. 성공이든 오류든 실행한 상태의 노트북을 저장함
    """
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, kernel_name="python3", timeout=5400, resources={"metadata": {"path": str(NB_DIR)}})
    try:
        client.execute()
        result = "ok"
    except CellExecutionError as e:
        result = "error: " + str(e).strip().splitlines()[-1][:300]
    nbformat.write(nb, path)
    return result


def main():
    """
    전체 실행: 원자료 확인 → 전처리 → 팀 공유 표 → 행정동 배분 규칙 → 노트북을 번호 순서대로 실행
    입력: 없음 (명령줄 인자 --from 시작 번호 / --only 번호 여러 개 / --no-check 원자료 확인 건너뜀 / --keep-going 노트북 오류에도 계속)
    출력: 없음 (노트북에 출력 저장, 실행 기록 csv에 덧붙임. 멈추거나 오류 난 노트북이 있으면 종료 코드 1)
    알고리즘
    1. 인자를 읽고 notebooks의 "두 자리 번호_*.ipynb"를 이름 순으로 모음. --only면 그 번호만, --from이면 그 번호부터
    2. 전체 실행이면 원자료 sha256 확인(--no-check면 건너뜀) 뒤 code/preprocess.py를 돌림. 실패하면 멈춤
    3. 팀 공유 표를 읽는 노트북이 있으면 표를 만듦 (전체 실행이면 늘, 일부 실행이면 표 파일이 없을 때만)
    4. 행정동 배분 규칙을 읽는 노트북(08~10)이 있으면 배분 규칙을 구함
    5. 노트북을 차례로 실행하고 걸린 시간을 적음. 하나라도 오류면 멈춤 (--keep-going이면 적어 두고 계속)
    6. 전체 걸린 시간(분)과 오류 난 노트북을 출력
    """
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="전처리와 노트북 01~10을 순서대로 실행")
    ap.add_argument("--from", dest="start", help="이 번호의 노트북부터 (예: 05)")
    ap.add_argument("--only", nargs="+", help="이 번호의 노트북만 (예: 07 08 09)")
    ap.add_argument("--no-check", action="store_true", help="원자료 sha256 확인을 건너뜀")
    ap.add_argument("--keep-going", action="store_true", help="노트북에서 오류가 나도 다음 노트북으로 계속하고 끝에 모아 보여 줌")
    a = ap.parse_args()
    notebooks = sorted(NB_DIR.glob("[0-9][0-9]_*.ipynb"))
    partial = bool(a.start or a.only)
    if a.only:
        notebooks = [p for p in notebooks if p.name[:2] in a.only]
    elif a.start:
        notebooks = [p for p in notebooks if p.name[:2] >= a.start]
    t_all = time.time()
    if not partial:
        if not a.no_check:
            t = time.time()
            print("원자료 확인 (MANIFEST.csv sha256)", flush=True)
            ok = check_raw()
            log_row("원자료 확인", time.time() - t, "ok" if ok else "error")
            if not ok:
                sys.exit("원자료가 MANIFEST.csv와 다릅니다. dataset/raw/README_dataset.txt를 보고 파일을 다시 넣으세요.")
        t = time.time()
        print("전처리 (code/preprocess.py)", flush=True)
        r = subprocess.run([sys.executable, "preprocess.py"], cwd=ROOT / "code")
        log_row("전처리", time.time() - t, "ok" if r.returncode == 0 else f"error (종료 코드 {r.returncode})")
        if r.returncode != 0:
            sys.exit("전처리에서 멈췄습니다.")
    needs_team_table = any(p.name[:2] in TEAM_TABLE_NOTEBOOKS for p in notebooks)
    if needs_team_table and (not partial or not team_table_path().exists()):
        if not make_team_table():
            sys.exit("팀 공유 표를 만들다가 멈췄습니다.")
    if any(p.name[:2] in ALLOCATION_NOTEBOOKS for p in notebooks):
        if not make_allocation_rules():
            sys.exit("행정동 배분 규칙을 구하다가 멈췄습니다. code/allocation/의 스크립트를 직접 돌려 오류를 보세요.")
    failed = []
    for p in notebooks:
        t = time.time()
        print(f"{p.name} 실행 중", flush=True)
        result = run_notebook(p)
        sec = time.time() - t
        log_row(p.name, sec, result)
        print(f"  {result} ({sec:.0f}초)", flush=True)
        if result != "ok":
            if not a.keep_going:
                sys.exit(f"{p.name}에서 멈췄습니다. 노트북을 열어 오류가 난 셀을 보세요.")
            failed.append((p.name, result))
    print(f"끝: {(time.time() - t_all) / 60:.0f}분", flush=True)
    if failed:
        print("오류가 난 노트북 (노트북을 열어 오류가 난 셀을 보세요. 마지막 '재현 점검' 셀이면 숫자가 조금 다른 것):", flush=True)
        for name, result in failed:
            print(f"  {name}: {result}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
