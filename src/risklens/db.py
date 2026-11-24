"""数据库连接：只读连接 + SQLite 授权器，双重防止写操作。"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

from .config import MAX_RESULT_ROWS

# 允许的授权动作：只读查询、函数、递归 CTE 等
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


class DatabaseError(RuntimeError):
    pass


def connect_readonly(db_path: Path | str) -> sqlite3.Connection:
    """以只读 URI 方式打开数据库，从文件层面禁止写入。"""
    path = Path(db_path)
    if not path.exists():
        raise DatabaseError(
            f"数据库不存在：{path}。请先运行 `python -m risklens build-data` 生成演示数据。"
        )
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)

    def _authorizer(action, arg1, arg2, dbname, trigger):  # noqa: ANN001
        if action in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_OK
        # 明确拒绝写/DDL/ATTACH/PRAGMA 等
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(_authorizer)
    return conn


@contextmanager
def readonly_cursor(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    conn = connect_readonly(db_path)
    try:
        yield conn
    finally:
        conn.close()


def query_df(
    db_path: Path | str,
    sql: str,
    params: list | tuple | None = None,
    limit: int = MAX_RESULT_ROWS,
) -> pd.DataFrame:
    """执行只读 SQL，返回 DataFrame，并做行数保护。"""
    with readonly_cursor(db_path) as conn:
        try:
            df = pd.read_sql_query(sql, conn, params=params or [])
        except Exception as exc:  # noqa: BLE001
            raise DatabaseError(f"SQL 执行失败：{exc}\nSQL: {sql}\n参数: {params}") from exc
    if len(df) > limit:
        raise DatabaseError(f"结果行数 {len(df)} 超过上限 {limit}，请增加过滤条件。")
    return df


def scalar(db_path: Path | str, sql: str, params: list | tuple | None = None):
    with readonly_cursor(db_path) as conn:
        cur = conn.execute(sql, params or [])
        row = cur.fetchone()
    return None if row is None else row[0]
