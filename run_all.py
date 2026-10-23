"""전체 실행: 원자료 확인 → 전처리(code/preprocess.py) → 팀 공유 표 → 행정동 배분 규칙 → 노트북 01~15를 번호 순서대로 실행하고 출력을 노트북에 저장한다.

    conda activate 26bigcontest
    python run_all.py                    # 전부 (경기 카드 전처리 포함. 걸리는 시간은 README "걸리는 시간과 PC")
    python run_all.py --from 09          # 09 노트북부터 (전처리와 원자료 확인은 건너뜀)
    python run_all.py --only 12 13 14    # 이 노트북들만 (전처리와 원자료 확인은 건너뜀)
    python run_all.py --no-check         # 원자료 sha256 확인을 건너뜀 (6GB를 읽는 데 1~2분)

- 원자료(dataset/raw의 01~15)가 MANIFEST.csv의 sha256과 다르면 멈춘다. 팀 드라이브에서 받은 파일이 같은지 보는 것이다.
- 팀 공유 표("지역 × 공통 업종 × 날", code/team_tables/make_team_tables.py)는 노트북 08·09·10·12·13·14·15가 읽는다.
  전체 실행에서는 전처리 뒤에 항상 다시 만들고, 일부만 돌릴 때는 그 노트북이 들어 있는데 표가 없을 때만 만든다.
- 행정동 배분 규칙(code/allocation/의 스크립트 5개: 경기 유동인구, 경기 행정동 카드, 검증용 표, 학습 재료, 업종마다 배우기)은 노트북 12·13·14·15가 읽는다.
  경기 유동인구·경기 행정동 카드 요약(각 약 3분), 검증용 표(약 1분 30초), 학습 재료(약 20초)는 결과 파일이 있으면 건너뛰고,
  업종마다 배우기(약 20초)는 12~15를 돌릴 때마다 다시 한다. 원자료나 settings.md의 allocation 절을 바꿨으면 dataset/results/allocation/ 폴더를 지우고 돌린다.
- 12·13·14·15 노트북은 08 노트북이 저장한 업종별 HGAM(dataset/results/08_효과_모형/hgam_models.pkl)을 읽는다. 08을 먼저 돌린다.
- 셀 하나라도 오류가 나면 거기서 멈추고, 오류가 난 상태의 노트북을 저장한 뒤 종료 코드 1을 낸다.
  노트북 끝의 "재현 점검" 셀은 이 자료로 나와야 하는 값을 확인한다. 여기서 멈추면 원자료·환경이 다르다는 뜻이다.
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
TEAM_TABLE_NOTEBOOKS = {"08", "09", "10", "12", "13", "14", "15"}  # 팀 공유 표를 읽는 노트북
ALLOCATION_DIR = ROOT / "code" / "allocation"
ALLOCATION_NOTEBOOKS = {"12", "13", "14", "15"}              # 행정동 배분 규칙 또는 그 경기 검증용 표를 읽는 노트북
# 행정동 배분 규칙을 구하는 단계: (스크립트, 결과 폴더 기준으로 이 파일이 있으면 건너뜀. None이면 늘 돌림)
ALLOCATION_STEPS = [
    ("flow16.py", "경기_행정동_요약/flow16_main_long.parquet"),          # 경기 유동인구 (공식 데이터셋 16)
    ("card_dong.py", "경기_행정동_요약/card_dong_ind_day.parquet"),       # 경기 행정동 × 업종 카드 매출 (공식 데이터셋 12)
    ("stage2_build.py", "경기_검증용_표/alloc_sales.parquet"),            # 검증용 표 (14·15 노트북의 경기 백테스트도 읽음)
    ("build_inputs.py", "경기_학습_입력/flow_weekday.parquet"),           # 학습 재료: 2025년 매출, 세세분류 점포, 유동인구, 면적
    ("learn_weights.py", None),                                          # 업종마다 세세분류 무게와 변환 → 무게_세세분류.csv, 고른_변환.csv
]


def log_row(step: str, sec: float, result: str):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["실행 시각", "단계", "걸린 시간(초)", "결과"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), step, round(sec, 1), result])


def check_raw() -> bool:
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
    """팀 공유 표의 위치 (settings.md의 modeling.table, 결과 폴더 기준)."""
    sys.path.insert(0, str(ROOT / "code"))
    import common
    return common.paths()["results_dir"] / common.get(common.load(), "modeling.table")


def make_team_table() -> bool:
    """팀 공유 표를 만든다 (전처리 결과만 읽는다. 약 12초). 성공하면 True."""
    t = time.time()
    print("팀 공유 표 (code/team_tables/make_team_tables.py)", flush=True)
    r = subprocess.run([sys.executable, str(TEAM_TABLE_SCRIPT)], cwd=ROOT)
    log_row("팀 공유 표", time.time() - t, "ok" if r.returncode == 0 else f"error (종료 코드 {r.returncode})")
    return r.returncode == 0


def make_allocation_rules() -> bool:
    """행정동 배분 규칙을 구한다 (code/allocation/의 스크립트를 순서대로). 오래 걸리는 앞 단계는 결과가 있으면 건너뛴다. 성공하면 True."""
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
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="전처리와 노트북 01~15를 순서대로 실행")
    ap.add_argument("--from", dest="start", help="이 번호의 노트북부터 (예: 09)")
    ap.add_argument("--only", nargs="+", help="이 번호의 노트북만 (예: 11 12 13)")
    ap.add_argument("--no-check", action="store_true", help="원자료 sha256 확인을 건너뜀")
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
    for p in notebooks:
        t = time.time()
        print(f"{p.name} 실행 중", flush=True)
        result = run_notebook(p)
        sec = time.time() - t
        log_row(p.name, sec, result)
        print(f"  {result} ({sec:.0f}초)", flush=True)
        if result != "ok":
            sys.exit(f"{p.name}에서 멈췄습니다. 노트북을 열어 오류가 난 셀을 보세요.")
    print(f"끝: {(time.time() - t_all) / 60:.0f}분", flush=True)


if __name__ == "__main__":
    main()
