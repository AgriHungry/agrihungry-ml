"""KAMIS acquisition.

* :mod:`.kamis_probe` - bounded single-request source probe and the validated transport
  (origin checks, credential redaction, exclusive per-attempt artifacts).
* :mod:`.kamis_catalog` - checked-in provisional sample catalog and deterministic plan.
* :mod:`.kamis_collector` - resumable serial collector (checkpoint, pacing, bounded retry).

Planned scope: ``docs/collection-plan.md``; verified source facts:
``docs/kamis-source-contract.md``. Raw output goes to ``data/raw`` (git-ignored).
"""
