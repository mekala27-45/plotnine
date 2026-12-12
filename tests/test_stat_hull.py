import pandas as pd
import pytest

from plotnine import aes, geom_point, ggplot, stat_hull
from plotnine.data import mtcars


def test_hull():
    p = (
        ggplot(mtcars)
        + aes("wt", "mpg", color="factor(cyl)")
        + geom_point()
        + stat_hull(size=1)
    )

    assert p == "hull"


def test_hull_area():
    # A 2 x 3 rectangle with one point inside it. The enclosed area
    # is 6 and the perimeter is 10.
    df = pd.DataFrame(
        {
            "x": [0, 2, 2, 0, 1],
            "y": [0, 0, 3, 3, 1.5],
        }
    )
    p = ggplot(df, aes("x", "y")) + stat_hull()
    data = p.layer_data()
    assert data["area"].unique().tolist() == pytest.approx([6])
