import pytest

from experiments.exact_line_context_holdout_worker import freeze


def test_line_cache_holdout_requires_fifteen_unique_phases(tmp_path):
    with pytest.raises(ValueError, match='15 unique'):
        freeze(tmp_path, target_spec=tmp_path/'target.json', source_specs=(), source_atlases=(), phases=tuple(range(14)))
