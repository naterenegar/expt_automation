import numpy as np
import pytest

from expt_automation import calibration as cal
from expt_automation.roi import ROI, roi_mask

W, H = 1280, 800


def _setup(seed=3, shape=(1024, 1024), n=3, margin=0.2):
    mask, ctr = cal.pattern(W, H, n, margin, 8)
    T = cal.example_dmd_to_cam(W, H, shape=shape, seed=seed)
    img = cal.synthetic_image(mask, T, shape=shape, seed=seed)
    return mask, ctr, T, img


def test_fit_recovers_exact_transforms():
    rng = np.random.default_rng(0)
    cam = rng.uniform(0, 1000, (9, 2))
    A = np.array([[0.9, -0.2, 30], [0.25, -1.1, 700], [0, 0, 1]])
    assert np.allclose(cal.fit(cam, cal.apply(A, cam), "affine"), A, atol=1e-9)
    P = A.copy(); P[2, :2] = [1e-5, -2e-5]
    assert np.allclose(cal.fit(cam, cal.apply(P, cam), "projective"), P / P[2, 2], atol=1e-8)
    with pytest.raises(ValueError):
        cal.fit(cam[:2], cam[:2], "affine")
    with pytest.raises(ValueError):          # collinear
        line = np.c_[np.arange(5), np.arange(5)]
        cal.fit(line, line, "affine")


def test_pattern_spot_centres_are_exact():
    mask, ctr = cal.pattern(W, H, 3, 0.2, 8)
    assert len(ctr) == 9
    for i, (x, y) in enumerate(ctr):
        sub = mask[int(y) - 40:int(y) + 40, int(x) - 40:int(x) + 40]
        ys, xs = np.nonzero(sub)
        assert xs.mean() + 0.5 + int(x) - 40 == pytest.approx(x)
        assert ys.mean() + 0.5 + int(y) - 40 == pytest.approx(y)
    assert mask.sum() == (33 ** 2) + (25 ** 2) + 7 * (17 ** 2)


def test_three_clicks_locate_all_and_calibrate():
    mask, ctr, T, img = _setup()
    truth = cal.apply(T, ctr)
    spots = cal.Spots(ctr)
    rng = np.random.default_rng(1)
    for i in (0, 1, 3):
        x, y = truth[i] + rng.uniform(-6, 6, 2)
        spots.cam[i] = cal.refine_spot(img, x, y, 15)[:2]
    assert cal.locate_all(img, spots, 15) == 6
    for model in ("affine", "projective"):
        res = cal.calibrate(spots, model)
        assert res.rms < 0.2 and res.residuals.max() < 0.4
        assert np.abs(cal.apply(res.matrix, truth) - ctr).max() < 0.3


def test_refine_rejects_empty_and_does_not_merge_neighbours():
    img = np.full((200, 200), 100.0) + np.random.default_rng(0).normal(0, 3, (200, 200))
    assert cal.refine_spot(img, 100, 100, 15) is None            # nothing there
    assert cal.refine_spot(img, -5, 100, 15) is None             # outside the image
    img[95:106, 95:106] += 1000                                   # spot centred at 100.5
    img[95:106, 120:131] += 1500                                  # brighter neighbour
    x, y, snr = cal.refine_spot(img, 98, 99, 10)
    assert (x, y) == pytest.approx((100.5, 100.5), abs=0.05) and snr > 50


def test_roi_mask_uses_transform():
    sq = ROI("a", np.array([[10, 10], [30, 10], [30, 30], [10, 30]], float))
    M = np.array([[1, 0, 100], [0, -1, 500], [0, 0, 1]], float)    # shift + flip y
    m = roi_mask(sq, W, H, M)
    ys, xs = np.nonzero(m)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (110, 129, 470, 489)
    assert roi_mask(sq, W, H).sum() == m.sum() == 400
