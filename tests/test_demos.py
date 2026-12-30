import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn.cluster import KMeans

from rules_to_learning.demos import classification, clustering, overfitting, regression


def test_gradient_descent_reaches_the_exact_solution():
    result = regression.train(epochs=300)
    assert result.slopes[-1] == pytest.approx(result.exact_slope, rel=1e-3)
    assert result.intercepts[-1] == pytest.approx(result.exact_intercept, rel=1e-3)


def test_regression_loss_never_increases():
    assert np.all(np.diff(regression.train().losses) <= 0)


def test_curved_boundary_beats_the_straight_line_on_unseen_points():
    accuracy = classification.train().accuracy
    straight, curved = (scores[-1] for scores in accuracy.values())
    assert curved > straight


def test_own_k_means_matches_scikit_learn():
    result = clustering.train()
    points = result.points
    scaled = (points - points.mean(axis=0)) / points.std(axis=0)
    reference = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scaled)
    assert result.inertia == pytest.approx(reference.inertia_, rel=1e-6)


def test_k_means_survives_an_empty_cluster():
    points = np.array([[0.0, 0.0], [1.0, 0.0]])
    centers, _ = clustering.k_means(points, np.array([[0.5, 0.0], [100.0, 100.0]]))
    assert np.all(np.isfinite(centers[-1]))


def test_overfitting_lowers_training_error_but_raises_unseen_error():
    result = overfitting.train()
    train_errors = list(result.train_errors.values())
    assert np.all(np.diff(train_errors) <= 1e-9)
    assert result.test_errors[overfitting.MAX_DEGREE] > 5 * result.test_errors[result.best_degree]


def test_both_remedies_reduce_the_unseen_error():
    result = overfitting.train()
    overfitted = result.test_errors[overfitting.MAX_DEGREE]
    assert result.ridge_error < overfitted / 5
    assert result.more_data_error < overfitted / 5


@pytest.mark.parametrize("demo", [regression, classification, clustering, overfitting])
def test_every_demo_draws_its_first_frame(demo):
    demo.draw(Figure(), demo.train(), 0)
