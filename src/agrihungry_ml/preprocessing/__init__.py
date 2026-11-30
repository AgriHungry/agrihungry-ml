"""Normalization, quality checks and (later) ML preprocessing.

:mod:`.kamis_quality` turns validated collector artifacts into normalized CSV and a
descriptive quality report without imputation. Raw-data normalization and ML imputation
must stay separate; any statistics used for model preprocessing are fitted on the training
segment only. See ``docs/collection-plan.md``.
"""
