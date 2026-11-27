import pytest

from validate_physics import tensile_probe


@pytest.mark.parametrize('material', ['cotton', 'nylon', 'cloth'])
def test_load_extension_and_unload_recovery(material):
    result = tensile_probe(material)
    assert result['passed'], result
    assert result['samples'][1]['extension_m'] > result['samples'][0]['extension_m'] > 0
    assert abs(result['samples'][2]['extension_m']) < 1e-5
