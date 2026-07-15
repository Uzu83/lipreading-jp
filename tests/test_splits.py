"""splits.py のテスト（純 numpy。CI で実行される）。"""

import numpy as np
import pytest

from lipreading.splits import stratified_split_indices


def test_split_is_disjoint_and_complete():
    labels = [0] * 10 + [1] * 7 + [2] * 3
    train, val = stratified_split_indices(labels, val_split=0.2, seed=0)
    assert set(train).isdisjoint(set(val))
    assert sorted(np.concatenate([train, val]).tolist()) == list(range(len(labels)))


def test_every_class_present_in_both_sides():
    # random_split からの置き換え理由そのもの: クラス毎数本でも val からクラスが欠けない。
    labels = [0] * 5 + [1] * 3 + [2] * 2
    train, val = stratified_split_indices(labels, val_split=0.2, seed=1)
    labels = np.asarray(labels)
    assert set(labels[train].tolist()) == {0, 1, 2}
    assert set(labels[val].tolist()) == {0, 1, 2}


def test_singleton_class_goes_to_train():
    # 1 件しかないクラスは train へ（val に回すと学習不能になるため。splits.py 参照）。
    labels = [0] * 6 + [1]
    train, val = stratified_split_indices(labels, val_split=0.2, seed=0)
    labels = np.asarray(labels)
    assert 1 in labels[train].tolist()
    assert 1 not in labels[val].tolist()


def test_split_ratio_is_approximate():
    labels = [0] * 100 + [1] * 100
    train, val = stratified_split_indices(labels, val_split=0.2, seed=0)
    assert val.size == 40  # クラス毎 100 × 0.2 = 20 ずつ


def test_deterministic_with_seed():
    labels = list(range(5)) * 10
    a = stratified_split_indices(labels, val_split=0.2, seed=42)
    b = stratified_split_indices(labels, val_split=0.2, seed=42)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        stratified_split_indices([], val_split=0.2)
    with pytest.raises(ValueError):
        stratified_split_indices([0, 1], val_split=0.0)
    with pytest.raises(ValueError):
        stratified_split_indices([0, 1], val_split=1.0)
