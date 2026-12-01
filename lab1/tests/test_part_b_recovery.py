from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "lab1"), str(ROOT)]


def test_majority_vote_preserves_ties_and_ignored_points():
    from segmentation import prepare_scene

    x = np.array([3, -1, 2, 3, -1, 3, 2, 0])
    points = np.column_stack((x, np.zeros((len(x), 2))))
    labels = np.array([1, 2, -1, 2, 1, 2, -1, 0])
    coords, _, votes, inverse = prepare_scene(points, labels, 1.0, 3)
    np.testing.assert_array_equal(coords[inverse], points)
    np.testing.assert_array_equal(votes[inverse], [2, 1, -1, 2, 1, 2, -1, 0])


def test_corrupt_inverse_stops_before_voting(monkeypatch):
    import segmentation as seg

    points = np.zeros((2, 3))
    inverse = np.array([0, 274878100592], dtype=np.int64)
    monkeypatch.setattr(seg, "_voxelize_fast", lambda *args: (points[:1], inverse))
    with pytest.raises(ValueError, match="point-to-voxel"):
        seg.prepare_scene(points, np.array([0, 1]), 0.02, 2)


def test_failed_save_preserves_previous_epoch(tmp_path, monkeypatch):
    import segmentation as seg

    path = tmp_path / "resume.pt"
    seg._save_resume_checkpoint({"epoch": 8}, path)

    def interrupt(state, stream):
        stream.write(b"partial")
        raise OSError("interrupted save")

    monkeypatch.setattr(seg.torch, "save", interrupt)
    with pytest.raises(OSError, match="interrupted save"):
        seg._save_resume_checkpoint({"epoch": 9}, path)
    assert seg.torch.load(path, weights_only=True) == {"epoch": 8}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad_index,reason", [(2, "range"), (1, "roundtrip")])
def test_worker_saves_first_invalid_lookup(tmp_path, monkeypatch, bad_index, reason):
    import segmentation as seg

    folder = tmp_path / "segmentation" / "val"
    folder.mkdir(parents=True)
    points = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    np.savez(folder / "example.npz", coord=points, color=np.zeros_like(points), segment=[0, 1])
    captures = tmp_path / "captures"
    ds = seg.SceneDataset(tmp_path, "val", np.arange(2), failure_dir=captures)
    monkeypatch.setattr(seg.np, "searchsorted", lambda table, keys: np.array([bad_index, 1]))
    with pytest.raises(RuntimeError, match=reason):
        ds[0]
    files = list(captures.glob("*.npz"))
    assert len(files) == 1
    with np.load(files[0], allow_pickle=False) as data:
        assert data["inverse"].tolist() == [bad_index, 1]
        assert data["unique_keys"].tolist() == data["point_keys"].tolist()
        assert str(data["scene"]).endswith("example.npz")
        assert str(data["stage"]) == reason


@pytest.mark.parametrize("corrupt", [2, 5497558198785])
def test_corrupt_label_after_collate_preserves_both_copies(tmp_path, corrupt):
    import segmentation as seg

    sample = dict(name="example", augmentation_seed=10, coords=np.zeros((2, 3), np.int32),
                  feats=np.zeros((2, 3), np.float32), labels=np.array([1, -1]))
    batch = seg.collate([sample], num_classes=100, failure_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    batch["labels"][0] = corrupt
    with pytest.raises(ValueError, match="parent"):
        seg._check_received_labels(batch, 100, tmp_path)
    with np.load(next(tmp_path.glob("*.npz")), allow_pickle=False) as data:
        assert data["worker_sha256"] != data["observed_sha256"]
        assert data["scene_labels"].tolist() == [1, -1]
        assert data["batch_labels"].tolist() == [corrupt, -1]
    sample["labels"][0] = 5497558198785
    with pytest.raises(ValueError, match="worker"):
        seg.collate([sample], num_classes=100, failure_dir=tmp_path)
