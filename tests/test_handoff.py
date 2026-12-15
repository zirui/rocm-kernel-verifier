import pytest

import torch

from rocm_kernel_verifier.handoff import check_handoff, check_permutation


@pytest.mark.parametrize("take,first", [(range(3, 7), None), (range(4, 6), None), (range(9, 9), None),
                                         (range(2, 6), 2), (range(5, 8), 7), (range(9, 10), 9)])
def test_handoff(take, first):
    report = check_handoff("write", "read", given=range(3, 7), taken=take)
    assert report["status"] == ("pass" if first is None else "fail")
    assert report.get("first_unowned") == first


@pytest.mark.parametrize("invalid", [range(-1, 4), range(4, 3), range(0, 4, 2)])
def test_invalid_extents_are_not_kernel_failures(invalid):
    with pytest.raises(ValueError):
        check_handoff("write", "read", given=invalid, taken=range(1))


@pytest.mark.parametrize('ids,rows,witness', [([2, 0, 1], 3, {}), ([], 0, {}),
    ([1, 0, 0], 3, {'sorted_position': 1, 'expected': 1, 'actual': 0}),
    ([0, 2], 2, {'sorted_position': 1, 'expected': 1, 'actual': 2}),
    ([-1, 1], 2, {'sorted_position': 0, 'expected': 0, 'actual': -1}),
    ([0], 2, {'actual_count': 1, 'expected_count': 2})])
def test_row_map(ids, rows, witness):
    assert check_permutation(torch.tensor(ids, dtype=torch.int32), rows) == {
        'status': 'fail' if witness else 'pass', **witness}


@pytest.mark.parametrize('ids', [torch.ones(2), torch.ones((1, 2), dtype=torch.long)])
def test_invalid_row_map(ids):
    with pytest.raises(ValueError):
        check_permutation(ids, 2)
