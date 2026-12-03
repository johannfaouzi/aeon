"""BOSS VS classifier.

Bag of SFA Symbols in Vector Space.
"""

__maintainer__ = []
__all__ = ["BOSSVS"]

import numpy as np

from aeon.classification.base import BaseClassifier
from aeon.transformations.collection.dictionary_based import SFA
from aeon.utils.validation import check_n_jobs


class BOSSVS(BaseClassifier):
    r"""
    Bag of SFA Symbols in Vector Space (BOSS VS).

    Implementation of BOSS VS from [1]_. Each time series is converted into a bag of
    words by sliding a window along it and converting each window into a SFA word,
    as in :class:`IndividualBOSS`. The bags of words of the training series of each
    class are merged into a single bag, and each class is represented by a vector of
    tf-idf weights. A series is assigned to the class whose weight vector has the
    highest cosine similarity with the term frequencies of the series.

    The weight of a word :math:`t` for a class :math:`c` is

    .. math::

        w_{t,c} = \left(1 + \log_{10}(f_{t,c})\right)
        \log_{10}\left(1 + \frac{N}{n_t}\right)

    if :math:`f_{t,c} > 0`, and zero otherwise, where :math:`f_{t,c}` is the number of
    occurrences of :math:`t` in the bags of words of the training series of
    :math:`c`, :math:`N` is the number of classes and :math:`n_t` is the number of
    classes whose series contain :math:`t`. A series is represented by the term
    frequencies :math:`1 + \log_{10}(f_t)` of its words.

    Parameters
    ----------
    window_size : int, default=10
        Length of the sliding window.
    word_length : int, default=8
        Length of the SFA words, i.e. number of Fourier coefficients kept for each
        window.
    alphabet_size : int, default=4
        Number of symbols of the SFA alphabet.
    norm : bool, default=False
        If True, the first Fourier coefficient is dropped, which makes the words
        invariant to the mean of the windows.
    numerosity_reduction : bool, default=True
        If True, consecutive windows of a series converted into the same word are
        only counted once.
    n_jobs : int, default=1
        The number of jobs to run in parallel for both ``fit`` and ``predict``.
        ``-1`` means using all processors.

    Attributes
    ----------
    classes_ : np.ndarray of shape (n_classes,)
        The unique class labels.
    n_classes_ : int
        The number of classes.
    vocabulary_ : np.ndarray of shape (n_words,)
        The words of the training series, encoded as integers by :class:`SFA`.
    tfidf_ : np.ndarray of shape (n_classes, n_words)
        The weight of each word of ``vocabulary_`` for each class.

    See Also
    --------
    IndividualBOSS, BOSSEnsemble

    Notes
    -----
    The parameters are fixed: in [1]_, the window length, the word length and the
    mean normalisation are selected by leave-one-out cross-validation.

    The base of the logarithm is not given in [1]_: base 10 is used, as in the
    author's implementation [2]_. That implementation differs from [1]_ in three
    ways: it divides the term frequency by the inverse document frequency, it sets
    the weight of the words present in every class to zero, and it represents a
    series by the numbers of occurrences of its words.

    References
    ----------
    .. [1] P. Schäfer, "Scalable time series classification", Data Mining and
       Knowledge Discovery, 30(5), pp. 1273-1298, 2016.
    .. [2] https://github.com/patrickzib/SFA

    Examples
    --------
    >>> from aeon.classification.dictionary_based import BOSSVS
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> clf = BOSSVS(window_size=10, word_length=4)
    >>> clf.fit(X_train, y_train)
    BOSSVS(...)
    >>> y_pred = clf.predict(X_test)
    """

    _tags = {
        "capability:multithreading": True,
        "algorithm_type": "dictionary",
    }

    def __init__(
        self,
        window_size=10,
        word_length=8,
        alphabet_size=4,
        norm=False,
        numerosity_reduction=True,
        n_jobs=1,
    ):
        self.window_size = window_size
        self.word_length = word_length
        self.alphabet_size = alphabet_size
        self.norm = norm
        self.numerosity_reduction = numerosity_reduction
        self.n_jobs = n_jobs

        super().__init__()

    def _fit(self, X, y):
        """Fit BOSS VS to training data.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, 1, n_timepoints)
            The training data.
        y : np.ndarray of shape (n_cases,)
            The class labels.

        Returns
        -------
        self :
            Reference to self.
        """
        if self.window_size > X.shape[2]:
            raise ValueError(
                f"window_size ({self.window_size}) cannot be greater than the "
                f"length of the series ({X.shape[2]})."
            )

        self._sfa = SFA(
            word_length=self.word_length,
            alphabet_size=self.alphabet_size,
            window_size=self.window_size,
            norm=self.norm,
            binning_method="equi-depth",
            remove_repeat_words=self.numerosity_reduction,
            n_jobs=check_n_jobs(self.n_jobs),
        )
        bags = self._sfa.fit_transform(X)[0]

        # Frequency of each word in the bags of the series of each class
        self.vocabulary_ = np.unique(np.concatenate([list(bag) for bag in bags]))
        y_ind = np.searchsorted(self.classes_, y)
        frequencies = np.zeros((self.n_classes_, len(self.vocabulary_)))
        for i, bag in enumerate(bags):
            words = np.searchsorted(self.vocabulary_, list(bag))
            frequencies[y_ind[i], words] += list(bag.values())

        idf = np.log10(1 + self.n_classes_ / np.count_nonzero(frequencies, axis=0))
        self.tfidf_ = _log_frequencies(frequencies) * idf
        self._tfidf_norms = np.linalg.norm(self.tfidf_, axis=1)
        return self

    def _predict(self, X):
        """Predict class values of n instances in X.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, 1, n_timepoints)
            The data to make predictions for.

        Returns
        -------
        y : np.ndarray of shape (n_cases,)
            Predicted class labels.
        """
        return self.classes_[np.argmax(self._cosine_similarity(X), axis=1)]

    def _cosine_similarity(self, X):
        """Cosine similarity between each series and each class.

        The series are represented by their term frequencies, whose norm includes
        the words absent from the training series.
        """
        bags = self._sfa.transform(X)[0]
        similarities = np.zeros((len(bags), self.n_classes_))
        for i, bag in enumerate(bags):
            words = np.fromiter(bag.keys(), dtype=np.int64, count=len(bag))
            tf = _log_frequencies(
                np.fromiter(bag.values(), dtype=np.float64, count=len(bag))
            )
            ind = np.searchsorted(self.vocabulary_, words)
            ind[ind == len(self.vocabulary_)] = 0
            in_vocabulary = self.vocabulary_[ind] == words
            dot = self.tfidf_[:, ind[in_vocabulary]] @ tf[in_vocabulary]
            norms = np.linalg.norm(tf) * self._tfidf_norms
            similarities[i] = np.divide(
                dot, norms, out=np.zeros_like(dot), where=norms > 0
            )
        return similarities

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default={}
            Parameters to create testing instances of the class.
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        """
        return {"window_size": 6, "word_length": 4}


def _log_frequencies(frequencies):
    """Logarithmic term frequencies, 1 + log10(f) if f > 0 and 0 otherwise."""
    log_frequencies = np.zeros_like(frequencies, dtype=np.float64)
    positive = frequencies > 0
    log_frequencies[positive] = 1 + np.log10(frequencies[positive])
    return log_frequencies
