"""RiskLens 贷款级 12 个月违约标签测试。"""
from __future__ import annotations

import pandas as pd
import pytest

from risklens.config import DB_PATH
from risklens.features.label import (
    STATUS_IMMATURE,
    STATUS_NEGATIVE,
    STATUS_NO_EXPOSURE,
    STATUS_POSITIVE,
    STATUS_SHORT_TERM,
    build_loan_labels,
    load_source,
)

EXPECTED_TOTAL = 6000
EXPECTED_ELIGIBLE = 2036
EXPECTED_POSITIVE = 59
EXPECTED_NEGATIVE = 1977

ALL_STATUSES = {
    STATUS_POSITIVE,
    STATUS_NEGATIVE,
    STATUS_SHORT_TERM,
    STATUS_IMMATURE,
    STATUS_NO_EXPOSURE,
}


@pytest.fixture(scope="module")
def label_result():
    """构建一次标签，供本模块所有测试复用。"""
    return build_loan_labels()


@pytest.fixture(scope="module")
def labels(label_result):
    return label_result[0]


@pytest.fixture(scope="module")
def audit(label_result):
    return label_result[1]


@pytest.fixture(scope="module")
def eligible(labels):
    return labels[
        labels["label_status"].isin([STATUS_POSITIVE, STATUS_NEGATIVE])
    ].copy()


@pytest.fixture(scope="module")
def snapshots():
    _, snapshot = load_source(DB_PATH)
    return snapshot


def test_total_loans(labels):
    assert len(labels) == EXPECTED_TOTAL
    assert labels["loan_id"].is_unique


def test_eligible_sample_count(eligible, audit):
    assert len(eligible) == EXPECTED_ELIGIBLE
    assert audit["eligible_total"] == EXPECTED_ELIGIBLE


def test_positive_and_negative_counts(eligible, audit):
    assert (eligible["default_12m"] == 1).sum() == EXPECTED_POSITIVE
    assert (eligible["default_12m"] == 0).sum() == EXPECTED_NEGATIVE
    assert audit["positive"] == EXPECTED_POSITIVE
    assert audit["negative"] == EXPECTED_NEGATIVE


def test_positive_rate(audit):
    assert audit["positive_rate"] == pytest.approx(
        EXPECTED_POSITIVE / EXPECTED_ELIGIBLE, abs=1e-6)
    assert audit["positive"] + audit["negative"] == audit["eligible_total"]


def test_label_status_matches_label_value(labels):
    eligible = labels[
        labels["label_status"].isin([STATUS_POSITIVE, STATUS_NEGATIVE])]
    assert (
        (eligible["label_status"] == STATUS_POSITIVE)
        == (eligible["default_12m"] == 1)
    ).all()
    assert (
        (eligible["label_status"] == STATUS_NEGATIVE)
        == (eligible["default_12m"] == 0)
    ).all()
    assert set(labels["label_status"].unique()) <= ALL_STATUSES


def test_excluded_labels_are_null(labels):
    excluded = labels[labels["label_status"].str.startswith("excluded")]
    assert len(excluded) > 0
    assert excluded["default_12m"].isna().all()


def test_positive_first_default_mob_within_window(labels):
    positive = labels[labels["label_status"] == STATUS_POSITIVE]
    assert positive["first_default_mob"].notna().all()
    assert positive["first_default_mob"].between(1, 12).all()


def test_eligible_samples_have_full_window(eligible):
    assert (eligible["term_months"] >= 12).all()
    assert (eligible["observation_months"] == 12).all()


def test_positive_first_m3_has_positive_balance(labels, snapshots):
    positive = labels[labels["label_status"] == STATUS_POSITIVE]
    m3 = snapshots[
        snapshots["risk_stage"] == "M3+"][["loan_id", "mob", "balance"]]
    first = positive.merge(
        m3,
        left_on=["loan_id", "first_default_mob"],
        right_on=["loan_id", "mob"],
        how="left",
    )
    assert len(first) == EXPECTED_POSITIVE
    assert first["balance"].notna().all()
    assert (first["balance"] > 0).all()


def test_short_term_loans_excluded(labels):
    short = labels[labels["term_months"] < 12]
    assert len(short) > 0
    assert (short["label_status"] == STATUS_SHORT_TERM).all()
    assert short["default_12m"].isna().all()


def test_incomplete_observation_excluded(labels):
    incomplete = labels[
        (labels["term_months"] >= 12) & (labels["observation_months"] < 12)]
    assert len(incomplete) > 0
    assert (incomplete["label_status"] == STATUS_IMMATURE).all()
    assert incomplete["default_12m"].isna().all()
