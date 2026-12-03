"""BOSSVS test code."""

import numpy as np
import pytest

from aeon.classification.dictionary_based import BOSSVS
from aeon.datasets import load_unit_test
from aeon.transformations.collection.dictionary_based import SFA


def _log_frequencies(frequencies):
    frequencies = np.asarray(frequencies, dtype=np.float64)
    return np.where(frequencies > 0, 1 + np.log10(np.maximum(frequencies, 1)), 0)


@pytest.mark.parametrize("norm", [False, True])
def test_bossvs_weights_and_similarities(norm):
    """The weights and the cosine similarity are the ones of the paper."""
    X_train, y_train = load_unit_test(split="train")
    X_test, _ = load_unit_test(split="test")
    clf = BOSSVS(window_size=8, word_length=4, norm=norm).fit(X_train, y_train)

    sfa = SFA(word_length=4, window_size=8, norm=norm, remove_repeat_words=True)
    bags = sfa.fit_transform(X_train)[0]
    vocabulary = sorted(set().union(*bags))
    np.testing.assert_array_equal(clf.vocabulary_, vocabulary)

    # tf(t, C) = 1 + log10(f), idf(t, C) = log10(1 + N / n_t)
    frequencies = np.zeros((2, len(vocabulary)))
    for bag, label in zip(bags, y_train):
        for word, count in bag.items():
            frequencies[int(label) - 1, vocabulary.index(word)] += count
    idf = np.log10(1 + 2 / np.count_nonzero(frequencies, axis=0))
    expected_tfidf = _log_frequencies(frequencies) * idf
    np.testing.assert_allclose(clf.tfidf_, expected_tfidf)

    # The query is represented by 1 + log10(f), and its norm includes the words
    # absent from the training series.
    test_bags = sfa.transform(X_test)[0]
    assert any(set(bag) - set(vocabulary) for bag in test_bags)
    expected = np.zeros((len(X_test), 2))
    for i, bag in enumerate(test_bags):
        tf = np.zeros(len(vocabulary))
        for word, count in bag.items():
            if word in vocabulary:
                tf[vocabulary.index(word)] = _log_frequencies(count)
        norm_query = np.linalg.norm(_log_frequencies(list(bag.values())))
        expected[i] = (expected_tfidf @ tf) / (
            norm_query * np.linalg.norm(expected_tfidf, axis=1)
        )
    np.testing.assert_allclose(clf._cosine_similarity(X_test), expected)
    np.testing.assert_array_equal(
        clf.predict(X_test), clf.classes_[expected.argmax(axis=1)]
    )


def _frequencies(clf):
    """Frequencies of the words in each class, recovered from the weights."""
    n_classes_with_word = np.count_nonzero(clf.tfidf_, axis=0)
    idf = np.log10(1 + clf.n_classes_ / n_classes_with_word)
    positive = clf.tfidf_ > 0
    frequencies = np.zeros_like(clf.tfidf_)
    frequencies[positive] = 10 ** ((clf.tfidf_ / idf)[positive] - 1)
    return frequencies


def test_bossvs_words_in_every_class():
    """The words present in every class have a non-zero weight."""
    X_train, y_train = load_unit_test(split="train")
    clf = BOSSVS(window_size=8, word_length=4).fit(X_train, y_train)
    assert np.any(np.all(clf.tfidf_ > 0, axis=0))
    frequencies = _frequencies(clf)
    np.testing.assert_allclose(frequencies, np.round(frequencies), atol=1e-8)


@pytest.mark.parametrize("numerosity_reduction", [False, True])
def test_bossvs_numerosity_reduction(numerosity_reduction):
    """Without numerosity reduction, every window is counted."""
    X_train, y_train = load_unit_test(split="train")
    clf = BOSSVS(
        window_size=8, word_length=4, numerosity_reduction=numerosity_reduction
    ).fit(X_train, y_train)
    n_words = _frequencies(clf).sum(axis=1)
    n_windows = (X_train.shape[2] - 8 + 1) * np.unique(y_train, return_counts=True)[1]
    if numerosity_reduction:
        assert np.all(n_words < n_windows)
    else:
        np.testing.assert_allclose(n_words, n_windows)


def test_bossvs_window_size_too_large():
    """A window longer than the series raises an error."""
    X_train, y_train = load_unit_test(split="train")
    with pytest.raises(ValueError, match="cannot be greater than the length"):
        BOSSVS(window_size=25).fit(X_train, y_train)
