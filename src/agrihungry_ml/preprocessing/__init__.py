"""Normalization, quality checks and (later) ML preprocessing.

:mod:`.kamis_quality` turns validated collector artifacts into normalized CSV and a
descriptive quality report without imputation. :mod:`.kamis_freeze` freezes a MARKET-only
experimental snapshot (no 평균/평년) from a validated completed run. Raw-data normalization
and ML imputation must stay separate; any statistics used for model preprocessing are fitted
on the training segment only. See ``docs/collection-plan.md``.
"""
