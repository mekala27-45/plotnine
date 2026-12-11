import numpy as np
import pandas as pd

from plotnine import aes, geom_count, ggplot

data = pd.DataFrame(
    {
        "x": list("aaaaaaaaaabbbbbbbbbbcccccccccc"),
        "y": [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            1,
            1,
            1,
            1,
            1,
            6,
            6,
            8,
            10,
            10,
            1,
            1,
            2,
            4,
            4,
            4,
            4,
            9,
            9,
            9,
        ],
    }
)


def test_discrete_x():
    p = ggplot(data, aes("x", "y")) + geom_count()

    assert p == "discrete_x"


def test_discrete_y():
    p = ggplot(data, aes("y", "x")) + geom_count()

    assert p == "discrete_y"


def test_continuous_x_y():
    p = ggplot(data, aes("y", "y")) + geom_count()

    assert p == "continuous_x_y"


def test_missing_non_position_aesthetic():
    # Rows with a missing colour must be counted, not dropped. They are
    # drawn with the na_value of the scale, as geom_point does.
    data = pd.DataFrame(
        {
            "x": [1, 1, 2, 2, 3],
            "y": [1, 1, 2, 2, 3],
            "c": [1.0, 1.0, np.nan, np.nan, 2.0],
        }
    )
    p = ggplot(data, aes("x", "y", color="c")) + geom_count()
    out = p.build().layers[0].data.sort_values("x")
    assert out["x"].tolist() == [1, 2, 3]
    assert out["n"].tolist() == [2, 2, 1]
    assert out["prop"].tolist() == [0.4, 0.4, 0.2]
