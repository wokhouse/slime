from shapely import box


def test_opposite_side_not_an_escape_blocker_unless_through():
    from fieldplace.fronts import blockers

    row = ("R3.2", "GND", ("B.Cu",), box(0, 0, 1, 1))
    assert blockers(box(0, 0, 1, 2), "F.Cu", "BUS_OK", [row]) == set()
    through = ("J1.2", "GND", ("B.Cu", "F.Cu"), row[-1])
    assert blockers(box(0, 0, 1, 2), "F.Cu", "BUS_OK", [row, through]) == {"J1.2"}
    assert not blockers(box(0, 0, 1, 2), "F.Cu", "GND", [through])


def test_front_gap_must_reach_end_of_channel():
    from fieldplace.fronts import blockers

    row = ("R3.2", "GND", ("F.Cu",), box(0, 2, 1, 3))
    assert blockers(box(0, 0, 1, 2), "F.Cu", "BUS_OK", [row]) == {"R3.2"}
    assert not blockers(box(0, 0, 1, 1.99999), "F.Cu", "BUS_OK", [row])
