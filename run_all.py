"""전체 실행: 원자료 확인 → 전처리(code/preprocess.py) → 노트북 01~14를 번호 순서대로 실행하고 출력을 노트북에 저장한다.

    conda activate 26bigcontest
    python run_all.py                    # 전부 (이 저장소 README의 PC에서 약 1시간 15분, 경기 카드 전처리 포함)
    python run_all.py --from 09          # 09 노트북부터 (전처리와 원자료 확인은 건너뜀)
    python run_all.py --only 12 13 14    # 이 노트북들만 (전처리와 원자료 확인은 건너뜀)
    python run_all.py --no-check         # 원자료 sha256 확인을 건너뜀 (6GB를 읽는 데 1~2분)

- 원자료(dataset/raw의 01~15)가 MANIFEST.csv의 sha256과 다르면 멈춘다. 팀 드라이브에서 받은 파일이 같은지 보는 것이다.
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
    ap = argparse.ArgumentParser(description="전처리와 노트북 01~14를 순서대로 실행")
    ap.add_argument("--from", dest="start", help="이 번호의 노트북부터 (예: 09)")
    ap.add_argument("--only", nargs="+", help="이 번호의 노트북만 (예: 12 13 14)")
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
