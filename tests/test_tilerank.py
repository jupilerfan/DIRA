import numpy as np

from dira import tilerank


def world(seed=0):
    """2,000 tiles: 1,950 of one landscape, 50 of a rare one (its signatures elsewhere)."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, 1.0, (1950, 32))
    rare = rng.normal(0.0, 1.0, (50, 32)) + 8.0
    ids = [f"t{i:04d}" for i in range(2000)]
    return ids, np.vstack([common, rare]), set(ids[1950:])


def test_with_no_labels_the_picks_cover_a_rare_landscape():
    ids, vectors, rare = world()
    picked = tilerank.rank(ids, vectors, 10, seed=1)
    assert len(picked) == len(set(picked)) == 10 and rare & set(picked[:3])
    # by chance, 10 of these 2,000 tiles hold a rare one 22% of the time


def test_labels_send_the_picks_to_tiles_like_those_of_the_rare_class():
    ids, vectors, rare = world()
    common = [t for t in ids if t not in rare]
    labeled = {t: {"0": 10} for t in common[:20]} | {sorted(rare)[0]: {"1": 2}}
    picked = tilerank.rank(ids, vectors, 20, labeled, seed=1)
    assert not set(picked) & set(labeled)
    assert len(rare & set(picked)) >= 10  # every other pick goes to the likeliest rare tile
