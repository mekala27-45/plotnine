import numpy as np
import pandas as pd
import pytest

from plotnine import aes, geom_point, ggplot, stat_summary

random_state = np.random.RandomState(1234567890)

data = pd.DataFrame(
    {
        "x": list("aaaaabbbbcccccc"),
        "y": [1, 2, 3, 4, 5, 1.5, 1.5, 6, 6, 5, 5, 5, 5, 5, 5],
    }
)


def test_mean_cl_boot():
    p = ggplot(data, aes("x", "y")) + stat_summary(
        fun_data="mean_cl_boot", random_state=random_state, size=2
    )

    assert p == "mean_cl_boot"


def test_mean_cl_normal():
    p = ggplot(data, aes("x", "y")) + stat_summary(
        fun_data="mean_cl_normal", size=2
    )

    assert p == "mean_cl_normal"


def test_mean_sdl():
    p = ggplot(data, aes("x", "y")) + stat_summary(fun_data="mean_sdl", size=2)

    assert p == "mean_sdl"


def test_median_hilow():
    p = ggplot(data, aes("x", "y")) + stat_summary(
        fun_data="median_hilow", size=2
    )

    assert p == "median_hilow"


def test_mean_se():
    p = ggplot(data, aes("x", "y")) + stat_summary(fun_data="mean_se", size=2)

    assert p == "mean_se"


def test_funargs():
    p = (
        ggplot(data, aes("x", "y"))
        + stat_summary(fun_data="mean_cl_normal", size=2, color="blue")
        + stat_summary(
            fun_data="mean_cl_normal",
            fun_args={"confidence_interval": 0.5},
            size=2,
            color="green",
        )
    )

    assert p == "fun_args"


def test_summary_functions():
    p = ggplot(data, aes("x", "y")) + stat_summary(
        fun_y=np.mean, fun_ymin=np.min, fun_ymax=np.max, size=2
    )

    assert p == "summary_functions"


def test_stat_summary_raises_on_invalid_parameters():
    with pytest.raises(TypeError):
        geom_point(stat_summary(funy=np.mean))
    with pytest.raises(TypeError):
        geom_point(stat_summary(does_not_exist=1))


def test_mean_cl_boot_interval_is_equal_tailed():
    from plotnine.stats.stat_summary import bootstrap_statistics

    # A statistic whose bootstrap distribution is 0, 1, ..., n-1, so the
    # equal-tailed interval must be symmetric about the median rank.
    def statistic(a, axis=None):
        return np.arange(len(a), dtype=float) if axis == 1 else 0.0

    s = pd.Series([1.0, 2.0, 3.0])
    res = bootstrap_statistics(s, statistic, n_samples=1000)
    np.testing.assert_allclose(res["ymin"], np.quantile(range(1000), 0.025))
    np.testing.assert_allclose(res["ymax"], np.quantile(range(1000), 0.975))

    # A 100% interval spans all the bootstrap means
    res = bootstrap_statistics(
        s, statistic, n_samples=1000, confidence_interval=1
    )
    assert res.loc[0, "ymin"] == 0
    assert res.loc[0, "ymax"] == 999
