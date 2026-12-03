"""SAXVSM test code."""

import warnings

import numpy as np
import pytest

from aeon.classification.dictionary_based import SAXVSM
from aeon.datasets import load_unit_test


def test_saxvsm_against_reference():
    """Results are the ones of saxpy, a reference implementation by the authors.

    The expected values were obtained with ``saxpy.saxvsm`` 2.0.1
    (``manyseries_to_wordbag``, ``bags_to_tfidf`` and ``cosine_distance``) with the
    same parameters, numerosity reduction ``"exact"`` and a threshold of 0.01.
    """
    X_train, y_train = load_unit_test(split="train")
    X_test, _ = load_unit_test(split="test")
    clf = SAXVSM(window_size=12, word_length=4, alphabet_size=4)
    clf.fit(X_train, y_train)

    expected_predictions = np.array(
        ["1"] * 12 + ["2", "2", "1", "2", "1", "1", "2", "2", "2", "1"]
    )
    np.testing.assert_array_equal(clf.predict(X_test), expected_predictions)

    assert len(clf.vocabulary_) == 16
    expected_weights = {
        "abcd": [0.0, 1.441359041754604],
        "caad": [1.1155773512899807, 0.0],
        "abbd": [0.0, 1.1155773512899807],
        "dbac": [0.761500010418809, 0.0],
        "cabd": [0.761500010418809, 0.0],
    }
    for word, weights in expected_weights.items():
        (index,) = np.flatnonzero(clf.vocabulary_ == word)
        np.testing.assert_allclose(clf.tfidf_[:, index], weights)


def test_saxvsm_weights():
    """The weights are log(1 + f) log(N / n_t), without the words in all classes."""
    rng = np.random.RandomState(0)
    X = rng.randn(12, 1, 40)
    y = np.repeat(["a", "b", "c"], 4)
    clf = SAXVSM(window_size=8, word_length=4, alphabet_size=3).fit(X, y)

    words, cases = clf._words(X)
    _, y_ind = np.unique(y, return_inverse=True)
    vocabulary, word_ind = np.unique(words, return_inverse=True)
    frequencies = np.zeros((3, len(vocabulary)))
    np.add.at(frequencies, (y_ind[cases], word_ind), 1)
    n_classes_with_word = np.count_nonzero(frequencies, axis=0)
    expected = np.log1p(frequencies) * np.log(3 / n_classes_with_word)
    expected = expected[:, n_classes_with_word < 3]

    assert len(clf.vocabulary_) == expected.shape[1]
    assert np.all(clf.tfidf_.max(axis=0) > 0)
    np.testing.assert_allclose(clf.tfidf_, expected)


def test_saxvsm_unequal_length():
    """Series of different lengths are supported."""
    X_train, y_train = load_unit_test(split="train")
    X_test, _ = load_unit_test(split="test")
    clf = SAXVSM(window_size=12, word_length=4, alphabet_size=4)
    expected = clf.fit(X_train, y_train).predict(X_test)

    X_train_list = [x for x in X_train]
    X_test_list = [x[:, : 24 - i % 5] for i, x in enumerate(X_test)]
    clf_list = SAXVSM(window_size=12, word_length=4, alphabet_size=4)
    clf_list.fit(X_train_list, y_train)
    np.testing.assert_array_equal(clf_list.vocabulary_, clf.vocabulary_)
    np.testing.assert_array_equal(clf_list.tfidf_, clf.tfidf_)
    np.testing.assert_array_equal(clf_list.predict(X_test_list[::5]), expected[::5])
    assert clf_list.predict(X_test_list).shape == (len(X_test),)


def test_saxvsm_numerosity_reduction():
    """Consecutive identical words are counted once with numerosity reduction."""
    X = np.tile(np.sin(np.linspace(0, 4 * np.pi, 64)), (2, 1, 1))
    X[1] = -X[1]
    y = np.array([0, 1])
    words, cases = SAXVSM(window_size=16, word_length=4).fit(X, y)._words(X)
    clf_all = SAXVSM(window_size=16, word_length=4, numerosity_reduction=False)
    words_all, _ = clf_all.fit(X, y)._words(X)
    assert len(words_all) == 2 * 49
    assert len(words) < len(words_all)
    same_series = cases[1:] == cases[:-1]
    assert np.all(words[1:][same_series] != words[:-1][same_series])


def test_saxvsm_almost_constant_windows():
    """Windows with a small standard deviation are centred but not scaled."""
    X = np.zeros((2, 1, 20))
    X[0, 0, :10] = 1e-3 * np.arange(10)
    X[1, 0] = np.arange(20)
    clf = SAXVSM(window_size=10, word_length=2, alphabet_size=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        words, cases = clf.fit(X, np.array([0, 1]))._words(X)
    # The windows of the first series are almost constant: once centred, their PAA
    # values are close to 0, between the two middle breakpoints ("b" or "c").
    assert set(clf._decode(words[cases == 0])) <= {"bb", "bc", "cb", "cc"}
    # The windows of the second series are z-normalised.
    assert set(clf._decode(words[cases == 1])) == {"ad"}


@pytest.mark.parametrize(
    "params, message",
    [
        ({"word_length": 0}, "word_length must be a positive integer"),
        ({"window_size": 3, "word_length": 4}, "window_size must be an integer"),
        ({"alphabet_size": 1}, "alphabet_size must be an integer greater than 1"),
        ({"window_size": 30}, "cannot be greater than the length of a series"),
    ],
)
def test_saxvsm_invalid_parameters(params, message):
    """Invalid parameters raise an error."""
    X_train, y_train = load_unit_test(split="train")
    with pytest.raises(ValueError, match=message):
        SAXVSM(**params).fit(X_train, y_train)
