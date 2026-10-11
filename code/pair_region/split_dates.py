"""강남·춘천 날짜 나누기: 시험 날짜를 먼저 떼고, 나머지를 검증 겹으로 나눈다.

    conda activate 26bigcontest
    python code/pair_region/split_dates.py

- 규칙은 settings.md pair_region.split: 월마다 날짜의 test_share를 시험용으로 떼고, 나머지를 월 층화 n_folds겹으로 나눈다.
- 같은 날짜의 모든 지역·업종은 같은 쪽에 들어간다. 강남과 춘천은 같은 날짜 표를 쓴다.
- 시험 날짜는 짝 지역을 고르거나 튜닝하는 데 쓰지 않고, 마지막에 한 번만 예측한다 (final_report.py).
- 결과: dataset/results/pair_region/날짜_분할.csv (date, month, role, fold). 날짜와 번호뿐이라 카드 값은 없다.
  같은 표를 docs/pair_region/날짜_분할.csv에도 둔다 (HGAM을 R로 돌릴 때 같은 날짜를 쓰도록).
"""
import numpy as np
import pandas as pd

import pair_common
from pair_common import common


def split_dates(dates: pd.DataFrame, test_share: float, n_folds: int, seed: int) -> pd.DataFrame:
    """dates(date, month)에 role과 fold를 붙인다.

    월마다 날짜를 무작위로 섞어 앞의 test_share만큼을 시험으로 뗀다. 남은 날짜는 월을 이어 가며 1, 2, …, n_folds를
    차례로 붙여, 겹마다 각 달의 날짜 수가 거의 같게 한다. 시험 날짜의 fold는 0이다.
    """
    random = np.random.default_rng(seed)
    parts = []
    for _, month_dates in dates.sort_values("date").groupby("month", sort=True):
        shuffled = month_dates.iloc[random.permutation(len(month_dates))].reset_index(drop=True)
        n_test = int(round(len(shuffled) * test_share))
        shuffled["role"] = [pair_common.ROLE_TEST] * n_test + [pair_common.ROLE_VALIDATION] * (len(shuffled) - n_test)
        parts.append(shuffled)
    split = pd.concat(parts, ignore_index=True)
    is_validation = split["role"].eq(pair_common.ROLE_VALIDATION)
    split["fold"] = 0
    split.loc[is_validation, "fold"] = np.arange(int(is_validation.sum())) % n_folds + 1
    return split.sort_values("date").reset_index(drop=True)


def main():
    cfg = common.load()
    split_rules = pair_common.rules(cfg)["split"]
    assert split_rules["strata"] == ["month"]
    targets = pair_common.load_target_rows(cfg)
    dates = targets[["date", "month"]].drop_duplicates()
    split = split_dates(dates, split_rules["test_share"], split_rules["n_folds"], split_rules["seed"])
    assert len(split) == targets["date"].nunique() and split["date"].is_unique

    split["date"] = split["date"].dt.strftime("%Y-%m-%d")
    out_path = pair_common.out_dir() / pair_common.SPLIT_FILE
    split.to_csv(out_path, index=False, encoding="utf-8-sig")
    docs_path = pair_common.ROOT / "docs" / "pair_region" / pair_common.SPLIT_FILE
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(docs_path, index=False, encoding="utf-8-sig")

    counts = split.pivot_table(index="month", columns=["role", "fold"], values="date", aggfunc="count", fill_value=0)
    print("월마다 날짜 수 (역할, 겹)")
    print(counts.to_string())
    print(f"시험 {int(split['role'].eq(pair_common.ROLE_TEST).sum())}일, 검증 {int(split['role'].eq(pair_common.ROLE_VALIDATION).sum())}일")
    print("저장:", common.rel(out_path), "|", common.rel(docs_path))


if __name__ == "__main__":
    main()
