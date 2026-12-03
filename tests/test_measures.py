import numpy as np
import pytest

from trajlen.measures import DegenerateTrajectoryError, arc_length, measures, pca


def circle(n, r=1.0):
    t = np.linspace(0, 2 * np.pi, n)
    return r * np.c_[np.cos(t), np.sin(t)]


def embed(path2, k=6, seed=0):
    """Random rotation of a 2-D path into k dimensions, plus a translation."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(k, k)))
    X = np.zeros((path2.shape[0], k))
    X[:, :2] = path2
    return X @ Q.T + rng.normal(size=k)


def test_unit_circle_chordal_length_exact():
    # 100 points with the endpoint repeated = 99 equal chords of angle 2*pi/99.
    assert arc_length(circle(100)) == pytest.approx(99 * 2 * np.sin(np.pi / 99), rel=1e-12)


def test_hand_computed_square():
    # Unit square traversed once, closed, T = 5: centroid (0.4, 0.4), squared distances .32 .52 .72 .52 .32.
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    m = measures(embed(sq))
    assert m["raw_2pc"] == pytest.approx(4.0)
    assert m["rms_radius"] == pytest.approx(np.sqrt(0.48))


def test_rigid_invariance_and_degree_one_homogeneity():
    rng = np.random.default_rng(3)
    base = np.cumsum(rng.normal(size=(80, 5)), axis=0)
    ref = measures(base)
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    for a, X in ((1.0, base @ Q.T + 7.0), (7.3, 7.3 * base), (0.01, 0.01 * base @ Q.T - 4)):
        m = measures(X)
        for col in ("raw_2pc", "rms_radius"):
            assert m[col] == pytest.approx(a * ref[col], rel=1e-9)


def test_pca_rank_deficient_line():
    t = np.linspace(-1, 1, 30)[:, None]
    X = t @ np.array([[1.0, 2.0, -1.0, 0.5]])
    proj, eig = pca(X, 2)
    assert proj.shape == (30, 2)
    assert np.allclose(proj[:, 1], 0, atol=1e-12)
    assert eig[1] == pytest.approx(0, abs=1e-20)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_constant_is_degenerate_at_any_scale(scale):
    with pytest.raises(DegenerateTrajectoryError):
        measures(np.full((20, 4), scale))
    with pytest.raises(DegenerateTrajectoryError):
        measures(np.ones((1, 4)) * scale)
