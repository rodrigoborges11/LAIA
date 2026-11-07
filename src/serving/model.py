import pandas as pd


class DummyModel:
    """Placeholder until the trained pipeline is available.

    Has the same interface as the real model: receives a DataFrame with the
    raw BTS columns and returns one class per row, in the same order.
    """

    def predict(self, flights: pd.DataFrame) -> list[str]:
        return ["on_time"] * len(flights)
