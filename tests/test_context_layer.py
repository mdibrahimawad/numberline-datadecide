from types import SimpleNamespace

import pytest

from src.datadecide_sweep import select_joint_layer


def test_constant_final_embedding_is_not_a_contextual_layer():
    embedding = SimpleNamespace(explained_variance=1., monotonicity=.66)
    block = SimpleNamespace(explained_variance=.22, monotonicity=.95)
    assert select_joint_layer([{0: embedding, 1: block}])["selected_layer"] == 1
    with pytest.raises(RuntimeError):
        select_joint_layer([{0: embedding}])
