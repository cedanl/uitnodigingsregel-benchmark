"""Reference rules without a model: what inviting at random or on one variable achieves.

A variable is one column, or a group of columns such as absence per week; a group is
scored by the sum of its columns.
"""

import numpy as np
import pandas as pd

from uitnodigingsregel_benchmark.impact import INVITE_PCT
from uitnodigingsregel_benchmark.settings import SettingsError

RANDOM_STATE = 42


def _mean_sd(values: list[float]) -> tuple[float, float]:
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return round(float(np.mean(values)), 1), round(sd, 1)


def random_reference(tests: list[pd.DataFrame], dropout_col: str) -> dict:
    """Expected precision and recall when 20% of the students is invited at random.

    At random the share of dropouts among the invited equals the dropout rate, and the
    invited reach 20% of all dropouts.
    """
    precision, precision_sd = _mean_sd([test[dropout_col].mean() * 100 for test in tests])
    return {
        "precision": precision,
        "recall": float(INVITE_PCT),
        "precision_sd": precision_sd,
        "recall_sd": 0.0,
    }


def check_reference_variable(
    data: pd.DataFrame, variable: str, columns: list[str], excluded: list[str]
) -> None:
    """Check that a column or group can serve as the reference variable.

    Args:
        data: Student data.
        variable: Name of the column or group.
        columns: Columns of the variable; one for a single column.
        excluded: Columns that are not a feature (dropout and id column).

    Raises:
        SettingsError: If a column is missing, not a feature or not numeric.
    """
    for column in columns:
        if column not in data.columns or column in excluded:
            raise SettingsError(f"De referentievariabele '{variable}' is geen kolom met kenmerken.")
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise SettingsError(
                f"De referentievariabele '{variable}' moet een kolom met getallen zijn."
            )


def is_summable(data: pd.DataFrame, columns: list[str]) -> bool:
    """Whether the sum of the columns means something, as for absence per week.

    Columns with only 0 and 1, one per value of a variable, sum to 1 for everyone.
    """
    numeric = all(pd.api.types.is_numeric_dtype(data[c]) for c in columns)
    return numeric and not all(set(data[c].dropna().unique()) <= {0, 1} for c in columns)


def _score(data: pd.DataFrame, columns: list[str]) -> pd.Series:
    return data[columns].sum(axis=1, min_count=1)


def _invite_on_variable(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str], dropout_col: str
):
    # Direction from the training data: invite the highest or the lowest values first
    train_score = _score(train, columns)
    correlation = train_score.corr(train[dropout_col])
    direction = -1.0 if correlation < 0 else 1.0
    score = _score(test, columns).fillna(train_score.median()).to_numpy() * direction
    # Equal values, such as many students without absence, are invited in random order
    tie_break = np.random.default_rng(RANDOM_STATE).random(len(test))
    order = np.lexsort((tie_break, -score))
    n_invited = round(len(test) * INVITE_PCT / 100)
    dropouts = test[dropout_col].to_numpy()
    reached = dropouts[order[:n_invited]].sum()
    return reached / n_invited * 100, reached / max(dropouts.sum(), 1) * 100


def single_variable_reference(
    splits: list[tuple[pd.DataFrame, pd.DataFrame]],
    variable: str,
    columns: list[str],
    dropout_col: str,
) -> dict:
    """Precision and recall when the 20% students with the highest risk on one variable is invited.

    Whether a high or a low value means more risk follows from the training data.

    Args:
        splits: Train and test set of each split.
        variable: Name of the column or group to invite on.
        columns: Columns of the variable; a group is scored by their sum.
        dropout_col: Name of the dropout column.

    Returns:
        Mean and spread over the splits, the name of the variable and, for a group,
        its columns.
    """
    per_split = [_invite_on_variable(train, test, columns, dropout_col) for train, test in splits]
    precision, precision_sd = _mean_sd([p for p, _ in per_split])
    recall, recall_sd = _mean_sd([r for _, r in per_split])
    return {
        "variable": variable,
        **({"columns": columns} if columns != [variable] else {}),
        "precision": precision,
        "recall": recall,
        "precision_sd": precision_sd,
        "recall_sd": recall_sd,
    }
