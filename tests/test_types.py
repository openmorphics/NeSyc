from neurosym.data.types import DomainRegistry


def test_domain_registry_shapes_and_dupes():
    reg = DomainRegistry()
    reg.register("Person", 4)
    reg.register("Location", 3)
    assert reg.shape_of(["Person"]) == (4,)
    assert reg.shape_of(["Person", "Location"]) == (4, 3)
    try:
        reg.register("Person", 5)
        assert False, "Expected duplicate domain registration to fail"
    except ValueError:
        pass
