"""数据库连接：只读连接 + SQLite 授权器，双重防止写操作。

请求级取消
----------
:func:`deadline_scope` 把当前请求的 :class:`~risklens.agent.deadline.Deadline`
放入 ``ContextVar``。:func:`query_df` 在连接上安装 SQLite ``progress_handler``：
查询执行期间定期检查剩余时间，超时即中断虚拟机并抛出 :class:`QueryTimeout`。

这是 SQLite 原生支持的协作式取消，在**执行过程中**生效，而不是等 DataFrame
全部读完才检查预算。连接在调用线程内创建、使用并关闭，不跨线程共享。
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from .config import MAX_RESULT_ROWS

if TYPE_CHECKING:  # pragma: no cover - 仅类型标注
    from .agent.deadline import Deadline

_current_deadline: ContextVar[Deadline | None] = ContextVar(
    "risklens_deadline", default=None
)

#: SQLite 每执行多少条虚拟机指令检查一次截止时间
PROGRESS_HANDLER_INTERVAL = 1000

# 允许的授权动作：只读查询、函数、递归 CTE 等
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


class DatabaseError(RuntimeError):
    pass


class QueryTimeout(DatabaseError):
    """SQL 执行因请求截止时间被中断（不可当作普通查询错误无限重试）。"""

    error_type = "timeout"


@contextmanager
def deadline_scope(deadline: Deadline | None) -> Iterator[None]:
    """在当前上下文内绑定请求级 Deadline。"""
    token = _current_deadline.set(deadline)
    try:
        yield
    finally:
        _current_deadline.reset(token)


def current_deadline() -> Deadline | None:
    return _current_deadline.get()


def connect_readonly(db_path: Path | str) -> sqlite3.Connection:
    """以只读 URI 方式打开数据库，从文件层面禁止写入。"""
    path = Path(db_path)
    if not path.exists():
        raise DatabaseError(
            f"数据库不存在：{path}。请先运行 `python -m risklens build-data` 生成演示数据。"
        )
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)

    def _authorizer(action, arg1, arg2, dbname, trigger):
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


def _install_deadline_handler(conn: sqlite3.Connection, deadline: Deadline) -> None:
    """在连接上安装进度回调：剩余时间耗尽时中止当前 SQL。"""

    def _progress() -> int:
        return 1 if deadline.is_expired() else 0

    conn.set_progress_handler(_progress, PROGRESS_HANDLER_INTERVAL)


def _raise_if_timed_out(exc: BaseException, deadline: Deadline | None) -> None:
    if deadline is not None and deadline.is_expired():
        raise QueryTimeout("SQL 执行超时：请求截止时间已耗尽") from exc


def query_df(
    db_path: Path | str,
    sql: str,
    params: list | tuple | None = None,
    limit: int = MAX_RESULT_ROWS,
) -> pd.DataFrame:
    """执行只读 SQL，返回 DataFrame，并做行数与截止时间保护。"""
    deadline = current_deadline()
    if deadline is not None:
        deadline.check("sql")
    with readonly_cursor(db_path) as conn:
        if deadline is not None:
            _install_deadline_handler(conn, deadline)
        try:
            df = pd.read_sql_query(sql, conn, params=params or [])
        except DatabaseError:
            raise
        except sqlite3.OperationalError as exc:
            # progress handler 返回非零时 SQLite 报 "interrupted"
            _raise_if_timed_out(exc, deadline)
            if "interrupt" in str(exc).lower():
                raise QueryTimeout("SQL 执行被中断") from exc
            raise DatabaseError(f"SQL 执行失败：{exc}\nSQL: {sql}\n参数: {params}") from exc
        except Exception as exc:
            _raise_if_timed_out(exc, deadline)
            raise DatabaseError(f"SQL 执行失败：{exc}\nSQL: {sql}\n参数: {params}") from exc
    if deadline is not None:
        deadline.check("sql_result")
    if len(df) > limit:
        raise DatabaseError(f"结果行数 {len(df)} 超过上限 {limit}，请增加过滤条件。")
    return df


def scalar(db_path: Path | str, sql: str, params: list | tuple | None = None):
    deadline = current_deadline()
    if deadline is not None:
        deadline.check("sql")
    with readonly_cursor(db_path) as conn:
        if deadline is not None:
            _install_deadline_handler(conn, deadline)
        try:
            cur = conn.execute(sql, params or [])
            row = cur.fetchone()
        except sqlite3.OperationalError as exc:
            _raise_if_timed_out(exc, deadline)
            raise
    return None if row is None else row[0]
