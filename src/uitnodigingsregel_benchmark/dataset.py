"""Read the student data and check that the benchmark can use it."""

import codecs
import io
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from numbers_parser import Document

MAX_LISTED_COLUMNS = 5
ROW_NUMBER_ID = "rijnummer"
ZIP_SIGNATURE = b"PK\x03\x04"
# Text that stands for a missing value in exports from Excel, SPSS and databases
MISSING_TEXT = {"na", "n/a", "nan", "null", "none", "nvt", "n.v.t.", "onbekend", "#n/a"}


class DataValidationError(ValueError):
    """The data cannot be used; the message is written for the end user."""


def _list_columns(columns: object) -> str:
    names = [f"'{c}'" for c in columns]
    listed = ", ".join(names[:MAX_LISTED_COLUMNS])
    extra = len(names) - MAX_LISTED_COLUMNS
    return f"{listed} en {extra} andere" if extra > 0 else listed


def _decode(raw: bytes) -> str:
    """Decode text in any encoding Excel or Numbers saves CSV in; never fails."""
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def _read_numbers(raw: bytes) -> pd.DataFrame:
    """Read the first table of a Numbers file; its first row holds the column names."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "data.numbers"
        path.write_bytes(raw)
        rows = Document(path).sheets[0].tables[0].rows(values_only=True)
    return pd.DataFrame(rows[1:], columns=rows[0])


def _whole_numbers_as_int(data: pd.DataFrame) -> pd.DataFrame:
    """Turn float columns that only hold whole numbers into integers, as a CSV would give."""
    for column in data.select_dtypes("float").columns:
        values = data[column]
        if values.notna().all() and (values % 1 == 0).all():
            data[column] = values.astype("int64")
    return data


def _is_missing_text(value: object) -> bool:
    text = str(value).strip()
    return not any(ch.isalnum() for ch in text) or text.lower() in MISSING_TEXT


def _numbers_with_missing_text(data: pd.DataFrame) -> pd.DataFrame:
    """Read text columns that hold numbers plus placeholders such as '.' as number columns.

    Without this, every value of such a column would become a variable of its own.
    """
    for column in data.columns:
        if pd.api.types.is_numeric_dtype(data[column]):
            continue
        values = data[column].dropna()
        missing = values.map(_is_missing_text)
        numbers = pd.to_numeric(values[~missing], errors="coerce")
        if missing.any() and len(numbers) and numbers.notna().all():
            data[column] = pd.to_numeric(data[column].mask(data[column].map(_is_missing_text)))
    return data


def _parse(raw: bytes) -> pd.DataFrame:
    """Read a CSV, Excel or Numbers file, recognised by its content rather than its name.

    Spreadsheets often hold empty rows and columns around the table; these are dropped.
    """
    if not raw.startswith(ZIP_SIGNATURE):
        return pd.read_csv(io.StringIO(_decode(raw)), sep=None, engine="python")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
    if any(name.endswith(".iwa") for name in names):
        data = _read_numbers(raw)
    else:
        data = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
    data = data.dropna(how="all").dropna(axis=1, how="all")
    return _whole_numbers_as_int(data.infer_objects())


def read_student_data(source: str | Path | bytes) -> pd.DataFrame:
    """Read a student file: CSV (any separator and encoding), Excel (.xlsx) or Numbers.

    Args:
        source: Path to the file, or the raw content of an uploaded file.

    Returns:
        The data without duplicate rows.

    Raises:
        DataValidationError: If the file does not exist or cannot be read.
    """
    if isinstance(source, bytes):
        name, raw = "Het bestand", source
    else:
        path = Path(source)
        if not path.exists():
            raise DataValidationError(
                f"Het bestand {path} bestaat niet. Zet je bestand in data/01-raw/user_data/ "
                "en geef het pad op met --train, of gebruik --demo voor de demo-data."
            )
        name, raw = f"Het bestand {path}", path.read_bytes()
    try:
        data = _parse(raw)
    except Exception as e:
        raise DataValidationError(
            f"{name} kan niet worden gelezen ({e}). Gebruik een CSV-, Excel- (.xlsx) "
            "of Numbers-bestand met de kolomnamen in de eerste rij."
        ) from e
    data = _numbers_with_missing_text(data)
    return data.drop_duplicates().reset_index(drop=True)


def validate_student_data(
    data: pd.DataFrame,
    dropout_column: str = "Dropout",
    id_column: str = "Studentnummer",
    cv_folds: int = 5,
) -> None:
    """Check that the data can be used to train and test the models.

    Args:
        data: Student data.
        dropout_column: Name of the dropout column.
        id_column: Name of the student number column.
        cv_folds: Number of folds in the parameter search; sets the minimum group size.

    Raises:
        DataValidationError: With a Dutch message that names the problem and the columns.
    """
    if data.empty:
        raise DataValidationError("De data bevat geen rijen.")
    if dropout_column not in data.columns:
        raise DataValidationError(
            f"In de data ontbreekt de kolom '{dropout_column}'. "
            f"Gevonden kolommen: {_list_columns(data.columns)}. "
            "Heet de kolom anders, zet de naam dan bij dropout_column in config.yaml. "
            "Staat alles in één kolom, dan gebruikt het bestand een scheidingsteken "
            "dat niet herkend wordt. Gebruik tab, puntkomma of komma."
        )

    values = set(data[dropout_column].dropna().unique())
    if data[dropout_column].isna().any() or not values <= {0, 1}:
        raise DataValidationError(
            f"De kolom '{dropout_column}' mag alleen 0 en 1 bevatten, zonder lege cellen."
        )
    counts = data[dropout_column].value_counts()
    # Both groups must be large enough to end up in every fold of the train set
    minimum = 2 * cv_folds
    if len(counts) < 2 or counts.min() < minimum:
        raise DataValidationError(
            f"De data bevat {int(counts.get(1, 0))} uitvallers (1) en "
            f"{int(counts.get(0, 0))} niet-uitvallers (0). "
            f"Van beide zijn er minstens {minimum} nodig."
        )

    features = data.drop(columns=[c for c in (id_column, dropout_column) if c in data.columns])
    if features.select_dtypes(include=["number"]).empty:
        raise DataValidationError(
            f"De data bevat geen kolommen met getallen naast '{dropout_column}'. "
            "Controleer of getallen als getal zijn opgeslagen."
        )


def ensure_id_column(
    data: pd.DataFrame, id_column: str = "Studentnummer"
) -> tuple[pd.DataFrame, str]:
    """Return the data with an identification column, adding row numbers if it is missing.

    The benchmark does not use the identification, so a file without student numbers works.

    Args:
        data: Student data.
        id_column: Name of the student number column.

    Returns:
        The data and the name of the identification column to use.
    """
    if id_column in data.columns:
        return data, id_column
    print(f"Geen kolom '{id_column}' gevonden; de benchmark gebruikt rijnummers.")
    data = data.copy()
    data.insert(0, ROW_NUMBER_ID, range(len(data)))
    return data, ROW_NUMBER_ID
