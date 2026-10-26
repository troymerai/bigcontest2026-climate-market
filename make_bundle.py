"""배포용 압축 파일을 만든다: 원자료를 넣은 이 폴더를 zip 하나로 묶는다 (한글 이름이 Windows·맥 모두에서 안 깨지게).

    python make_bundle.py <만들 zip 경로>          (파이썬 3.9 이상, 표준 라이브러리만 씀)

- Windows 기본 압축은 한글 이름을 맥에서 깨지는 방식으로 넣을 수 있고, 맥 압축은 자모를 풀어 쓴 이름(NFD)과 __MACOSX 폴더를 넣는다.
  그래서 이름을 NFC로 맞추고 UTF-8 표시를 붙여 넣는다 (파이썬 zipfile이 한글 이름에 UTF-8 표시를 붙인다).
- 빼는 것: .git, 분석 환경(runtime_env, tools/micromamba, tools/mamba_root), 전처리·분석 결과(dataset/processed, dataset/results. 저장소에 올린 fold_table.csv는 넣음),
  __pycache__, .ipynb_checkpoints, .DS_Store, __MACOSX
- 이미 압축된 파일(원자료 zip, parquet, png)은 다시 압축하지 않고 그대로 담는다. 압축 안 맨 위 폴더 이름은 이 폴더 이름이다.
"""
import os
import sys
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".git", "runtime_env", "__pycache__", ".ipynb_checkpoints", "__MACOSX"}
SKIP_PATHS = {Path("tools") / "micromamba", Path("tools") / "mamba_root", Path("dataset") / "processed"}
KEEP_RESULTS = {Path("dataset") / "results" / "05_예측_성능" / "fold_table.csv"}
STORED_SUFFIXES = {".zip", ".parquet", ".png", ".jpg", ".woff2", ".pkl"}


def bundle_files(out_path: Path) -> list[Path]:
    """
    압축에 넣을 파일을 모음
    입력: out_path 만들 zip 경로 (이 폴더 안이면 넣지 않음)
    출력: 이 폴더 기준 상대 경로 목록
    알고리즘
    1. 폴더를 돌며 SKIP_DIRS·SKIP_PATHS 폴더와 dataset/results(KEEP_RESULTS만 넣음)를 뺌
    2. .DS_Store와 만들 zip 자신을 뺌
    """
    files = []
    for folder, dirs, names in os.walk(ROOT):
        relative_folder = Path(folder).relative_to(ROOT)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and relative_folder / d not in SKIP_PATHS]
        for name in names:
            relative = relative_folder / name
            if name == ".DS_Store" or (ROOT / relative).resolve() == out_path.resolve():
                continue
            if relative.parts[:2] == ("dataset", "results") and relative not in KEEP_RESULTS:
                continue
            files.append(relative)
    return sorted(files)


def main():
    """
    압축 파일을 만듦
    입력: 없음 (명령줄 인자: 만들 zip 경로)
    출력: 없음 (zip 파일을 쓰고 파일 수·크기를 출력)
    알고리즘
    1. 넣을 파일을 모으고, 압축 안 이름 = 이 폴더 이름/상대 경로를 NFC로 맞춤
    2. 이미 압축된 파일은 그대로(STORED), 나머지는 압축(DEFLATED)해 ZIP64로 씀
    """
    if len(sys.argv) != 2:
        sys.exit("쓰는 법: python make_bundle.py <만들 zip 경로>")
    out_path = Path(sys.argv[1]).resolve()
    top = unicodedata.normalize("NFC", ROOT.name)
    files = bundle_files(out_path)
    with zipfile.ZipFile(out_path, "w", allowZip64=True) as archive:
        for index, relative in enumerate(files, start=1):
            name = unicodedata.normalize("NFC", f"{top}/{relative.as_posix()}")
            compress = zipfile.ZIP_STORED if relative.suffix.lower() in STORED_SUFFIXES else zipfile.ZIP_DEFLATED
            archive.write(ROOT / relative, name, compress_type=compress)
            if index % 200 == 0:
                print(f"  {index}/{len(files)}", flush=True)
    print(f"만듦: {out_path} (파일 {len(files)}개, {out_path.stat().st_size / 1e9:.2f}GB)")


if __name__ == "__main__":
    main()
