def test_prompt_embedding_is_cached(model, images):
    _, image = images[0]
    before = model.text.execution_count
    first = model.predict(image, "gold wire")
    after_first = model.text.execution_count
    second = model.predict(image, "gold wire")
    assert after_first in (before, before + 1)
    assert model.text.execution_count == after_first
    assert (first == second).all()
