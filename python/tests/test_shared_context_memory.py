def test_contexts_share_one_device_allocation(model):
    engines = (model.vision, model.text, model.decoder)
    pointers = {engine._external_device_memory.ptr for engine in engines}
    assert len(pointers) == 1
    assert model.shared_context_memory_size == max(model.context_memory_sizes.values())
    assert all(model.shared_context_memory_size >= engine.context_device_memory_size for engine in engines)
