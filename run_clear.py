"""처음부터 끝까지 다시 돌린다: 한글 파일 이름 맞추기 → 만든 결과 지우기 → run_all.py 전체 실행 (노트북 오류가 나도 끝까지 돌고 마지막에 모아 보여 줌).

    Windows (PowerShell):        powershell -ExecutionPolicy Bypass -File .\\run_clear.ps1
    맥 (터미널, Apple Silicon):  bash run_clear.sh
    분석 환경 안에서 바로:       python run_clear.py

- run_clear.ps1·run_clear.sh가 micromamba로 environment_lock/의 잠금 파일대로 분석 환경을 이 폴더 안(runtime_env/)에 만든 뒤 이 파일을 부른다.
- 지우는 것: dataset/processed/와 dataset/results/ (전처리 결과와 분석 결과. 저장소에 올린 fold_table.csv는 남김). 원자료(dataset/raw/)와 코드는 지우지 않는다.
  web/data/data.js는 09 노트북이 다시 쓴다.
- 한글 파일 이름: 맥에서 압축·복사하면 이름이 자모를 풀어 쓴 꼴(NFD)이 될 수 있다. 그러면 Windows에서 파일을 못 찾으므로 모든 파일·폴더 이름을 NFC로 맞춘다.
- 이 파일 뒤의 인자는 run_all.py에 그대로 넘긴다 (예: --no-check).
"""
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".git", "runtime_env", "mamba_root", "micromamba", "__pycache__"}   # 이름을 맞추지 않는 폴더 (분석 환경, 도구, git)
KEEP_RESULTS = {ROOT / "dataset" / "results" / "05_예측_성능" / "fold_table.csv"}   # 저장소에 올린 결과 파일


def normalize_names(root: Path) -> int:
    """
    폴더 안 모든 파일·폴더 이름을 NFC로 바꿈
    입력: root 시작 폴더
    출력: 바꾼 이름 수
    알고리즘
    1. 아래 폴더부터 위로 올라가며(이름을 바꿔도 남은 경로가 안 깨지도록) 파일과 폴더 이름을 봄. SKIP_DIRS 폴더는 들어가지 않음
    2. NFC 이름이 지금 이름과 다르면 이름을 바꿈
    """
    renamed = 0
    for folder, dirs, files in os.walk(root, topdown=False):
        if any(part in SKIP_DIRS for part in Path(folder).relative_to(root).parts):
            continue
        for name in files + [d for d in dirs if d not in SKIP_DIRS]:
            fixed = unicodedata.normalize("NFC", name)
            if fixed != name:
                os.rename(os.path.join(folder, name), os.path.join(folder, fixed))
                renamed += 1
    return renamed


def clear_outputs() -> None:
    """
    전처리 결과와 분석 결과를 지움 (저장소에 올린 결과 파일은 남김)
    입력: 없음
    출력: 없음 (dataset/processed/ 폴더와 dataset/results/ 안을 지움)
    알고리즘
    1. dataset/processed/를 통째로 지움
    2. dataset/results/ 안의 파일 가운데 KEEP_RESULTS가 아닌 것을 지우고, 빈 폴더를 지움
    """
    shutil.rmtree(ROOT / "dataset" / "processed", ignore_errors=True)
    results = ROOT / "dataset" / "results"
    if not results.exists():
        return
    for folder, dirs, files in os.walk(results, topdown=False):
        for name in files:
            path = Path(folder) / name
            if path not in KEEP_RESULTS:
                path.unlink()
        if Path(folder) != results and not any(Path(folder).iterdir()):
            Path(folder).rmdir()


def main():
    """
    이름 맞추기 → 결과 지우기 → run_all.py --keep-going 실행
    입력: 없음 (명령줄 인자는 run_all.py에 넘김)
    출력: 없음 (run_all.py의 종료 코드로 끝냄)
    알고리즘
    1. 한글 파일 이름을 NFC로 맞춤
    2. 전처리 결과와 분석 결과를 지움
    3. 같은 파이썬으로 run_all.py --keep-going을 돌림 (원자료 확인 → 전처리 → 팀 공유 표 → 행정동 배분 규칙 → 노트북 01~10)
    """
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"파이썬: {sys.executable} ({sys.version.split()[0]})", flush=True)
    print(f"한글 파일 이름 맞춤: {normalize_names(ROOT)}개", flush=True)
    clear_outputs()
    print("이전 결과를 지웠습니다 (dataset/processed, dataset/results)", flush=True)
    result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "run_all.py"), "--keep-going", *sys.argv[1:]], cwd=ROOT)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
