"""SAX-VSM classifier.

Symbolic Aggregate approXimation in Vector Space Model.
"""

__maintainer__ = []
__all__ = ["SAXVSM"]

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_matrix

from aeon.classification.base import BaseClassifier
from aeon.transformations.collection.dictionary_based import SAX


class SAXVSM(BaseClassifier):
    r"""
    Symbolic Aggregate approXimation in Vector Space Model (SAX-VSM).

    Implementation of SAX-VSM from [1]_. Each time series is converted into a bag of
    words by sliding a window along it and converting each window into a SAX word.
    The bags of words of the training series of each class are merged into a single
    bag, and each class is represented by a vector of tf-idf weights. A series is
    assigned to the class whose weight vector has the highest cosine similarity with
    the frequencies of the words of the series.

    The weight of a word :math:`t` for a class :math:`c` is

    .. math::

        w_{t,c} = \log(1 + f_{t,c}) \log\left(\frac{N}{n_t}\right)

    where :math:`f_{t,c}` is the number of occurrences of :math:`t` in the bag of
    :math:`c`, :math:`N` is the number of classes and :math:`n_t` is the number of
    classes whose bag contains :math:`t`. The words present in every class have a
    zero weight and are discarded, as in the reference implementations [2]_.

    Parameters
    ----------
    window_size : int, default=30
        Length of the sliding window.
    word_length : int, default=6
        Length of the SAX words, i.e. number of PAA segments of each window.
    alphabet_size : int, default=4
        Number of symbols of the SAX alphabet.
    numerosity_reduction : bool, default=True
        If True, consecutive windows of a series converted into the same word are
        only counted once.
    znorm_threshold : float, default=0.01
        Each window is z-normalised before being converted into a word, unless its
        standard deviation is lower than ``znorm_threshold``, in which case it is
        only centred.

    Attributes
    ----------
    classes_ : np.ndarray of shape (n_classes,)
        The unique class labels.
    n_classes_ : int
        The number of classes.
    vocabulary_ : np.ndarray of shape (n_words,)
        The words with a non-zero weight for at least one class, written with the
        letters ``"a"``, ``"b"``, etc.
    tfidf_ : np.ndarray of shape (n_classes, n_words)
        The weight of each word of ``vocabulary_`` for each class.

    Notes
    -----
    The parameters are fixed: in [1]_, they are selected by cross-validation with
    the DIRECT optimisation algorithm. PAA uses segments of (almost) equal lengths,
    whereas the reference implementations [2]_ use fractional PAA when the window
    size is not a multiple of the word length.

    References
    ----------
    .. [1] P. Senin and S. Malinchik, "SAX-VSM: Interpretable Time Series
       Classification Using SAX and Vector Space Model", IEEE 13th International
       Conference on Data Mining, pp. 1175-1180, 2013.
    .. [2] https://github.com/jMotif/jmotif-R and https://github.com/seninp/saxpy

    Examples
    --------
    >>> from aeon.classification.dictionary_based import SAXVSM
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> clf = SAXVSM(window_size=12, word_length=4)
    >>> clf.fit(X_train, y_train)
    SAXVSM(...)
    >>> y_pred = clf.predict(X_test)
    """

    _tags = {
        "X_inner_type": ["np-list", "numpy3D"],
        "capability:unequal_length": True,
        "algorithm_type": "dictionary",
    }

    def __init__(
        self,
        window_size=30,
        word_length=6,
        alphabet_size=4,
        numerosity_reduction=True,
        znorm_threshold=0.01,
    ):
        self.window_size = window_size
        self.word_length = word_length
        self.alphabet_size = alphabet_size
        self.numerosity_reduction = numerosity_reduction
        self.znorm_threshold = znorm_threshold

        super().__init__()

    def _fit(self, X, y):
        """Fit SAX-VSM to training data.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, 1, n_timepoints) or list of 2D
            np.ndarray of shape (1, n_timepoints_i)
            The training data.
        y : np.ndarray of shape (n_cases,)
            The class labels.

        Returns
        -------
        self :
            Reference to self.
        """
        if not isinstance(self.word_length, int) or self.word_length < 1:
            raise ValueError("word_length must be a positive integer.")
        if not isinstance(self.window_size, int) or self.window_size < self.word_length:
            raise ValueError(
                "window_size must be an integer greater than or equal to word_length."
            )
        if not isinstance(self.alphabet_size, int) or self.alphabet_size < 2:
            raise ValueError("alphabet_size must be an integer greater than 1.")

        words, cases = self._words(X)
        y_ind = np.searchsorted(self.classes_, y)

        # Frequency of each word in the bag of each class
        vocabulary, word_ind = np.unique(words, return_inverse=True)
        frequencies = np.zeros((self.n_classes_, len(vocabulary)))
        np.add.at(frequencies, (y_ind[cases], word_ind), 1)

        idf = np.log(self.n_classes_ / np.count_nonzero(frequencies, axis=0))
        # The words present in every class (zero idf) are discarded.
        support = idf > 0
        self._vocabulary = vocabulary[support]
        self.tfidf_ = np.log1p(frequencies[:, support]) * idf[support]
        self.vocabulary_ = self._decode(self._vocabulary)
        return self

    def _predict(self, X):
        """Predict class values of n instances in X.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, 1, n_timepoints) or list of 2D
            np.ndarray of shape (1, n_timepoints_i)
            The data to make predictions for.

        Returns
        -------
        y : np.ndarray of shape (n_cases,)
            Predicted class labels.
        """
        return self.classes_[np.argmax(self._cosine_similarity(X), axis=1)]

    def _cosine_similarity(self, X):
        """Cosine similarity between each series and each class."""
        words, cases = self._words(X)
        # Frequencies of the words of the vocabulary in each series
        word_ind = np.searchsorted(self._vocabulary, words)
        word_ind[word_ind == len(self._vocabulary)] = 0
        in_vocabulary = (
            self._vocabulary[word_ind] == words
            if len(self._vocabulary) > 0
            else np.zeros(len(words), dtype=bool)
        )
        frequencies = csr_matrix(
            (
                np.ones(np.count_nonzero(in_vocabulary)),
                (cases[in_vocabulary], word_ind[in_vocabulary]),
            ),
            shape=(len(X), len(self._vocabulary)),
        )

        dot = np.asarray(frequencies @ self.tfidf_.T)
        norms = np.outer(
            np.sqrt(np.asarray(frequencies.multiply(frequencies).sum(axis=1))).ravel(),
            np.linalg.norm(self.tfidf_, axis=1),
        )
        return np.divide(dot, norms, out=np.zeros_like(dot), where=norms > 0)

    def _words(self, X):
        """SAX words of the sliding windows of each series.

        Returns the words, encoded as integers, and the index of the series each
        word comes from.
        """
        windows = []
        for x in X:
            if x.shape[0] != 1:
                raise ValueError("SAXVSM only supports univariate series.")
            if x.shape[1] < self.window_size:
                raise ValueError(
                    f"window_size ({self.window_size}) cannot be greater than the "
                    f"length of a series ({x.shape[1]})."
                )
            windows.append(sliding_window_view(x[0], self.window_size))
        n_windows = np.array([len(w) for w in windows])
        windows = np.concatenate(windows)

        # z-normalisation, without scaling the almost constant windows
        windows = windows - windows.mean(axis=1, keepdims=True)
        stds = windows.std(axis=1, keepdims=True)
        windows = windows / np.where(stds >= self.znorm_threshold, stds, 1)

        sax = SAX(
            n_segments=self.word_length,
            alphabet_size=self.alphabet_size,
            znormalized=True,
        )
        with warnings.catch_warnings():
            # The almost constant windows are only centred, which is expected.
            warnings.filterwarnings(
                "ignore", message=".*very little variation", category=UserWarning
            )
            symbols = sax.fit_transform(windows[:, None, :])[:, 0, :]
        powers = self.alphabet_size ** np.arange(self.word_length - 1, -1, -1)
        words = symbols.astype(np.int64) @ powers
        cases = np.repeat(np.arange(len(n_windows)), n_windows)

        if self.numerosity_reduction:
            # Keep the first window of each series and the windows whose word
            # differs from the word of the previous window.
            keep = np.ones(len(words), dtype=bool)
            keep[1:] = (words[1:] != words[:-1]) | (cases[1:] != cases[:-1])
            words, cases = words[keep], cases[keep]
        return words, cases

    def _decode(self, words):
        """Write integer-encoded words with letters."""
        letters = np.array([chr(ord("a") + i) for i in range(self.alphabet_size)])
        symbols = (
            words[:, None]
            // self.alphabet_size ** np.arange(self.word_length - 1, -1, -1)
            % self.alphabet_size
        )
        return np.array(["".join(letters[s]) for s in symbols], dtype=str)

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
        return {"window_size": 6, "word_length": 3, "alphabet_size": 3}
