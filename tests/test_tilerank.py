import pytest

from dira import tilerank


def test_under_the_cap_new_tiles_fill_the_free_seats():
    assert tilerank.next_tiles(["a"], {"a": 0.0}, ["b", "c", "d"], 3) == ["a", "b", "c"]


def test_at_the_cap_the_least_diverse_tenth_leaves_for_new_tiles():
    last = [f"t{i:02d}" for i in range(20)]
    H = {t: float(i) for i, t in enumerate(last)}  # t00, t01 the least diverse
    got = tilerank.next_tiles(last, H, ["n0", "n1", "n2"], 20)
    assert len(got) == 20 and set(last) - set(got) == {"t00", "t01"}
    assert {"n0", "n1"} <= set(got) and "n2" not in got


def test_a_small_cap_still_swaps_one_tile_and_none_without_new_tiles():
    H = {"a": 0.9, "b": 0.1, "c": 0.5}
    assert set(tilerank.next_tiles(["a", "b", "c"], H, ["n"], 3)) == {"a", "c", "n"}
    assert set(tilerank.next_tiles(["a", "b", "c"], H, [], 3)) == {"a", "b", "c"}
    assert tilerank.next_tiles(["a", "b", "c"], {}, ["n"], 3) == ["a", "b", "c"]  # no map


def test_entropy_counts_every_class_and_runs_from_0_to_1():
    H = tilerank.entropy({"one": [9, 0, 0, 0], "two": [3, 3, 0, 0], "all": [2, 2, 2, 2]}, 4)
    assert H["one"] == 0.0 and H["two"] == pytest.approx(0.5) and H["all"] == pytest.approx(1.0)
    assert tilerank.entropy({}, 4) == {}
