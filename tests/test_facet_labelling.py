from matplotlib.text import Text

from plotnine import (
    aes,
    as_labeller,
    facet_grid,
    facet_wrap,
    geom_point,
    ggplot,
    labeller,
)
from plotnine.data import mtcars


def number_to_word(n):
    lst = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    ]
    try:
        return lst[int(n)]
    except IndexError:
        return str(n)


labeller_cols_both = labeller(
    rows="label_value", cols="label_both", multi_line=False
)

labeller_towords = labeller(
    rows="label_both",
    cols="label_both",
    multi_line=False,
    am=number_to_word,
    gear=number_to_word,
)

g = ggplot(mtcars, aes(x="wt", y="mpg")) + geom_point()


def test_label_value():
    p = g + facet_wrap("gear", labeller="label_value")

    assert p == "label_value"


def test_label_both():
    p = g + facet_wrap("gear", labeller="label_both")

    assert p == "label_both"


def test_label_context():
    p = g + facet_wrap("gear", labeller="label_context")

    assert p == "label_context"


def test_label_context_wrap2vars():
    p = g + facet_wrap(["gear", "am"], labeller="label_context")

    assert p == "label_context_wrap2vars"


def test_labeller_cols_both_wrap():
    p = g + facet_wrap(["gear", "am"], labeller=labeller_cols_both)

    assert p == "labeller_cols_both_wrap"


def test_labeller_cols_both_grid():
    p = g + facet_grid("gear", "am", labeller=labeller_cols_both)

    assert p == "labeller_cols_both_grid"


def test_labeller_towords():
    p = g + facet_grid("gear", "am", labeller=labeller_towords)

    assert p == "labeller_towords"


def test_aslabeller_func_hashtag():
    func = as_labeller(lambda s: f"#{s}")
    p = g + facet_wrap(["gear", "am"], labeller=func)

    assert p == "aslabeller_func_hashtagit"


def test_aslabeller_dict_0tag():
    func = as_labeller({"0": "<tag>0</tag>"})
    p = g + facet_wrap(["gear", "am"], labeller=func)

    assert p == "aslabeller_dict_0tag"


def test_uneven_num_of_lines():
    @as_labeller
    def func(s):
        if s == "3":
            s = f"{s}\nline2\nline3\nline4"
        return s

    p = g + facet_wrap(["gear", "am"], labeller=func)
    # NOTE: The allocated space for the strip is still not yet
    # enough for the text
    assert p == "uneven_num_of_lines"


def test_labeller_variable_maps_shared_value():
    # Each variable specific function must only label the value of its
    # own variable, even when another variable has the same value
    from plotnine.iapi import strip_label_details

    info = strip_label_details({"am": "1", "vs": "1"}, {"dimension": "cols"})

    func = labeller(am=lambda s: f"am={s}")
    assert func(info).variables == {"am": "am=1", "vs": "1"}

    func = labeller(am=lambda s: f"am={s}", vs=lambda s: f"vs={s}")
    assert func(info).variables == {"am": "am=1", "vs": "vs=1"}


def test_labeller_variable_maps_shared_value_wrap():
    p = g + facet_wrap(["am", "vs"], labeller=labeller(am=lambda s: f"am={s}"))
    fig = p.draw()
    texts = {t.get_text() for t in fig.findobj(Text)}
    assert {"am=0\n0", "am=0\n1", "am=1\n0", "am=1\n1"} <= texts
