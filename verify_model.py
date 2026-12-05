"""Сверка модели с прогнозами, сохранёнными в Colab."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

from predict import ROOT, predict


def main():
    data = pd.read_csv(ROOT / "data" / "verification.csv")
    actual = predict(data.drop(columns=["selling_price", "expected_prediction"]))
    expected = data["expected_prediction"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-6)
    print(f"Совпали все {len(data)} прогнозов.")
    print(f"Максимальное отклонение: {np.max(np.abs(actual - expected)):.10g}")
    print(f"R²: {r2_score(data['selling_price'], actual):.6f}")
    print(f"MSE: {mean_squared_error(data['selling_price'], actual):.2f}")


if __name__ == "__main__":
    main()
