from src import synthetic, train
from src.features import build


def test_lags_use_only_the_past():
    c = build(synthetic.make("2019-01-01", "2019-12-31"))
    c = c[c.city == "Cotonou"].reset_index(drop=True)
    assert (c["rain_lag1"].iloc[1:].values == c["obs_rain"].iloc[:-1].values).all()


def test_split_is_chronological_with_embargo():
    df = build(synthetic.make("2019-01-01", "2021-12-31"))
    tr, te, _ = train.split(df)
    assert tr.date.max() < te.date.min()


def test_pipeline_beats_raw_forecast(tmp_path):
    synthetic.save(synthetic.make("2019-01-01", "2022-12-31"), tmp_path)
    m = train.run(tmp_path, tmp_path / "models")
    assert m["rain_occurrence_brier"]["model"] < m["rain_occurrence_brier"]["raw"]
    assert m["tmax_mae"]["model"] < m["tmax_mae"]["raw"]
    assert (tmp_path / "predictions.csv").exists()
