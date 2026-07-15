import pytest

from src.features.engineering import FEATURE_COLUMNS, FeatureEngineer


def test_fit_transform_produces_all_feature_columns(sample_dataframe):
    fe = FeatureEngineer()
    engineered = fe.fit_transform(sample_dataframe)

    for col in FEATURE_COLUMNS:
        assert col in engineered.columns

    assert engineered[FEATURE_COLUMNS].isna().sum().sum() == 0


def test_transform_without_fit_raises(sample_dataframe):
    fe = FeatureEngineer()
    with pytest.raises(RuntimeError):
        fe.transform(sample_dataframe)


def test_params_roundtrip(sample_dataframe):
    fe = FeatureEngineer().fit(sample_dataframe)
    params = fe.get_params()

    fe2 = FeatureEngineer().set_params(params)
    out1 = fe.transform(sample_dataframe)
    out2 = fe2.transform(sample_dataframe)

    assert out1["sensor_zscore"].equals(out2["sensor_zscore"])
