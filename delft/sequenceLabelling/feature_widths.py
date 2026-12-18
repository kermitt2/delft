"""
The number of feature columns of the documents of a CRF matrix file, and what to do
when they differ.

The meaning of a feature column is its position, so documents of different widths
come from different feature schemas: the training files of a GROBID model can mix
versions of it, a column having been added in between. The columns a run reads are
then either present in every document, and the surplus ones are trailing, or they
are not, and a document lacks features the model reads (they are taken as unseen
values when they are transformed).

``check_feature_widths`` applies one of three modes to the documents of a file:

- ``accept``: keep them all and print what differs, which is what DeLFT always did;
- ``fail``: stop, naming the widths and how many documents hold each;
- ``drop``: keep the documents holding every column the run reads, or, when the run
  reads every column there is, those of the width most documents have.

The functions take the features as ``load_data_and_labels_crf_file`` returns them:
one list of rows per document, one list of values per row.
"""

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ACCEPT = "accept"
FAIL = "fail"
DROP = "drop"

MODES = (ACCEPT, FAIL, DROP)

DEFAULT_MODE = ACCEPT

OPTION_NAME = "--on-inconsistent-feature-widths"

# the (narrowest, widest) row of a document, None for a document without rows
DocumentWidth = Optional[Tuple[int, int]]


class InconsistentFeatureWidthsError(ValueError):
    pass


def document_width(document: Iterable[Sequence]) -> DocumentWidth:
    widths = [len(row) for row in document]
    if not widths:
        return None
    return min(widths), max(widths)


def single_width(width: DocumentWidth) -> Optional[int]:
    """The number of columns of every row of a document, None when its rows differ."""
    if width is None or width[0] != width[1]:
        return None
    return width[0]


def width_counts(widths: Sequence[DocumentWidth]) -> Dict[Optional[int], int]:
    """
    The number of documents of each width, in the order the widths first appear;
    the documents whose rows differ are counted under None.
    """
    counts = Counter()
    for width in widths:
        if width is not None:
            counts[single_width(width)] += 1
    return dict(counts)


def format_width_counts(counts: Dict[Optional[int], int]) -> str:
    def describe(width):
        return "rows of different widths" if width is None else f"{width} columns"

    def documents(count):
        return f"{count} document" + ("" if count == 1 else "s")

    return ", ".join(f"{describe(width)}: {documents(count)}" for width, count in counts.items()) or "no rows"


def read_columns(
    architecture: str,
    features_indices: Optional[Iterable[int]] = None,
    continuous_features_indices: Optional[Iterable[int]] = None,
    text_features_indices: Optional[Iterable[int]] = None,
) -> Optional[Set[int]]:
    """
    The feature columns a run reads, None when it reads every column there is: a
    ``*_FEATURES`` architecture without ``features_indices``. The columns the text of
    a token is taken from are read by every architecture.
    """
    columns = set(text_features_indices or ())
    if architecture and architecture.endswith("FEATURES"):
        if not features_indices:
            return None
        columns.update(features_indices)
        columns.update(continuous_features_indices or ())
    return columns


def model_read_columns(model_config, preprocessor) -> Optional[Set[int]]:
    """The feature columns a trained model reads: the ones its features preprocessor was fitted on."""
    feature_preprocessor = getattr(preprocessor, "feature_preprocessor", None)
    return read_columns(
        model_config.architecture,
        features_indices=getattr(feature_preprocessor, "features_indices", None),
        continuous_features_indices=getattr(feature_preprocessor, "continuous_features_indices", None),
        text_features_indices=getattr(model_config, "text_features_indices", None),
    )


def required_width(columns: Optional[Set[int]]) -> Optional[int]:
    """The number of columns a row needs to hold ``columns``, None when every column is read."""
    if columns is None:
        return None
    return max(columns) + 1 if columns else 0


def majority_width(counts: Dict[Optional[int], int]) -> Optional[int]:
    """The width most documents have, the first one to appear on a tie."""
    candidates = [width for width in counts if width is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda width: (counts[width], -candidates.index(width)))


def check_feature_widths(
    features: Sequence[Sequence[Sequence]],
    columns: Optional[Set[int]] = None,
    mode: str = DEFAULT_MODE,
    description: str = "documents",
) -> Optional[List[bool]]:
    """
    Apply ``mode`` to the feature widths of ``features``, for a run reading ``columns``
    (None: every column there is).

    Returns which documents to keep, None to keep them all. Raises
    ``InconsistentFeatureWidthsError`` in mode ``fail`` when the documents differ in
    width or some lack a column the run reads, and in mode ``drop`` when no document
    would be left.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}, one of {MODES}")
    if features is None or (columns is not None and not columns):
        # nothing is read from the features: their widths do not matter
        return None
    widths = [document_width(document) for document in features]
    counts = width_counts(widths)
    uniform = len(counts) <= 1 and None not in counts
    needed = required_width(columns)
    lacking = 0 if needed is None else sum(1 for width in widths if width is not None and width[0] < needed)
    summary = format_width_counts(counts)

    if mode == FAIL:
        if lacking:
            raise InconsistentFeatureWidthsError(
                f"{lacking} of the {len(widths)} {description} have rows with fewer than the {needed} feature "
                f"columns read ({summary}). Pass {OPTION_NAME} {DROP} to leave them out, or {ACCEPT} to take "
                "their missing columns as unseen values."
            )
        if not uniform:
            raise InconsistentFeatureWidthsError(
                f"The {description} do not all have the same number of feature columns ({summary}): they come "
                f"from different feature schemas. Pass {OPTION_NAME} {ACCEPT} to use them all, or {DROP} to leave "
                "out the ones without the columns read."
            )
        return None

    if mode == ACCEPT:
        if not uniform:
            print(f"Warning: the {description} do not all have the same number of feature columns ({summary})")
        if lacking:
            print(
                f"Warning: {lacking} of the {len(widths)} {description} have rows with fewer than the {needed} "
                "feature columns read, which are taken as unseen values"
            )
        return None

    # DROP
    if needed is None:
        target = majority_width(counts)
        if target is None or uniform:
            return None
        keep = [single_width(width) == target for width in widths]
        reason = f"do not have the {target} columns most of them have"
    else:
        keep = [width is None or width[0] >= needed for width in widths]
        reason = f"have rows with fewer than the {needed} feature columns read"
    dropped = keep.count(False)
    if not dropped:
        if not uniform:
            print(f"Warning: the {description} do not all have the same number of feature columns ({summary})")
        return None
    if dropped == len(keep):
        raise InconsistentFeatureWidthsError(
            f"All the {len(keep)} {description} {reason} ({summary}): none would be left"
        )
    print(f"Warning: dropping {dropped} of the {len(keep)} {description}, which {reason} ({summary})")
    return keep


def keep_documents(keep: Optional[List[bool]], *arrays):
    """
    The documents of each of ``arrays`` that ``keep`` keeps, an array staying an array
    (``load_data_and_labels_crf_file`` returns arrays of objects) and None staying None.
    """
    if keep is None:
        return arrays

    def kept(array):
        if array is None:
            return None
        if isinstance(array, np.ndarray):
            return array[np.asarray(keep, dtype=bool)]
        return [item for item, is_kept in zip(array, keep) if is_kept]

    return tuple(kept(array) for array in arrays)
