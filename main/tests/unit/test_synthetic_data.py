from src.data.synthetic import IrregularDelayedCopyDataset


def test_irregular_timestamps_are_monotone():
    dataset = IrregularDelayedCopyDataset(num_samples=3, seq_len=7, input_dim=2)
    _, timestamps, _ = dataset[0]
    assert (timestamps[1:] > timestamps[:-1]).all()

