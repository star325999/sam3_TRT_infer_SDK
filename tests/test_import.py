def test_public_import():
    from sam3_sdk import SAM3, PredictionResult
    assert SAM3 is not None and PredictionResult is not None
