"""构建演示数据库与 CSV。

用法：
    python scripts/build_db.py
    python scripts/build_db.py --loans 8000 --seed 7
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risklens.data.generate import generate_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 RiskLens 演示数据")
    parser.add_argument("--loans", type=int, default=6000, help="贷款笔数")
    parser.add_argument("--ab-users", type=int, default=100_000, help="A/B 实验用户数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    summary = generate_all(n_loans=args.loans, n_ab_users=args.ab_users, seed=args.seed)
    print("数据生成完成：")
    for key, value in summary.items():
        print(f"  {key:<10} {value}")


if __name__ == "__main__":
    main()
