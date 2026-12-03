"""Check the shipped pickle against historical predictions without rebuilding it."""
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Src"))
import week12_src_batch_deployment as deploy


def test_release():
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "predictions.csv"
        scores = deploy.score_file(deploy.INPUT, output)
        expected = pd.read_csv(ROOT / "Reports/week11/tables/cases.csv")
        expected[["Origin", "Dest"]] = expected.Route.str.split("–", expand=True)
        expected = expected.assign(UniqueCarrier=expected.Carrier, TargetPeriod=expected.Month + "-01")
        joined = scores.merge(expected, on=deploy.KEY, validate="one_to_one")
        assert len(joined) == len(scores) == len(expected) == 5
        np.testing.assert_allclose(joined.ForecastPassengers, joined.Forecast, atol=1e-7, rtol=0)
        saved = output.read_bytes()
        invalid = pd.read_csv(deploy.INPUT)
        invalid.loc[0, "PC1"] = np.inf
        invalid_path = Path(tmp) / "invalid.csv"
        invalid.to_csv(invalid_path, index=False)
        try:
            deploy.score_file(invalid_path, output)
        except ValueError as error:
            assert "finite" in str(error)
        else:
            raise AssertionError("Nonfinite input was accepted.")
        assert output.read_bytes() == saved


if __name__ == "__main__":
    test_release()
    print("Week 12 release smoke test passed.")
