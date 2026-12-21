from packing import crates


def test_whole_crates():
    assert crates(0) == 0
    assert crates(12) == 1
    assert crates(24) == 2
