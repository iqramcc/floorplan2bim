"""The official test split must stay unreachable unless the freeze gate is explicitly opened."""
import pytest

from src.eval import runner


def test_test_split_refused_without_gate(monkeypatch):
    monkeypatch.delenv('FP_TEST_GATE', raising=False)
    with pytest.raises(ValueError, match='gated'):
        runner.select_samples('test')


def test_test_split_refused_with_wrong_gate_value(monkeypatch):
    monkeypatch.setenv('FP_TEST_GATE', 'yes')
    with pytest.raises(ValueError, match='gated'):
        runner.check_test_gate()


def test_unknown_dataset_rejected():
    with pytest.raises(ValueError):
        runner.select_samples('train')
