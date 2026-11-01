import pandas as pd

DATA_PATH = "data/train.csv"


def test_data_schema():
    df = pd.read_csv(DATA_PATH)

    expected_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species",
    ]

    assert list(df.columns) == expected_columns


def test_no_missing_values():
    df = pd.read_csv(DATA_PATH)

    assert df.isnull().sum().sum() == 0


def test_feature_types():
    df = pd.read_csv(DATA_PATH)

    numeric_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]

    for column in numeric_columns:
        assert pd.api.types.is_numeric_dtype(df[column])


def test_feature_ranges():
    df = pd.read_csv(DATA_PATH)

    assert (df["sepal_length"] > 0).all()
    assert (df["sepal_width"] > 0).all()
    assert (df["petal_length"] > 0).all()
    assert (df["petal_width"] > 0).all()


def test_target_values():
    df = pd.read_csv(DATA_PATH)

    expected_species = {
        "setosa",
        "versicolor",
        "virginica",
    }

    assert set(df["species"].unique()).issubset(expected_species)
