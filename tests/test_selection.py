"""Selection state and the tag encoding that carries it to the viewport."""

from __future__ import annotations

import pytest

from anyfem.geometry.entities import EntityRef
from anyfem.selection import (
    SELECTION_MODES,
    Selection,
    entity_tag,
    mode_label,
    parse_entity_tag,
)


def test_tag_round_trip():
    for kind in SELECTION_MODES:
        ref = EntityRef(kind, 42)
        assert parse_entity_tag(entity_tag(ref)) == ref


def test_unknown_tags_parse_to_none():
    assert parse_entity_tag("") is None
    assert parse_entity_tag("something_else") is None
    assert parse_entity_tag("ent_solid3") is None
    assert parse_entity_tag("ent_face") is None
    assert parse_entity_tag("ent_facex") is None


def test_default_mode_and_switching():
    selection = Selection()
    assert selection.mode == "face"

    selection.set_mode("edge")
    assert selection.mode == "edge"

    with pytest.raises(ValueError, match="unknown selection mode"):
        selection.set_mode("solid")


def test_switching_mode_drops_the_wrong_kind():
    selection = Selection(mode="face")
    selection.select(EntityRef("face", 1))
    assert len(selection) == 1

    selection.set_mode("edge")
    assert selection.is_empty()


def test_selecting_replaces_unless_extended():
    selection = Selection(mode="face")
    selection.select(EntityRef("face", 1))
    selection.select(EntityRef("face", 2))
    assert selection.items == [EntityRef("face", 2)]

    selection.select(EntityRef("face", 3), extend=True)
    assert selection.items == [EntityRef("face", 2), EntityRef("face", 3)]


def test_extending_an_already_selected_item_toggles_it_off():
    selection = Selection(mode="face")
    selection.select(EntityRef("face", 1))
    selection.select(EntityRef("face", 1), extend=True)
    assert selection.is_empty()


def test_selection_order_is_preserved():
    """Arcs are defined start, via, end, so click order has to survive."""

    selection = Selection(mode="vertex")
    for point in (7, 3, 5):
        selection.select(EntityRef("vertex", point), extend=True)
    assert [ref.id for ref in selection.items] == [7, 3, 5]


def test_selecting_the_wrong_kind_is_refused():
    selection = Selection(mode="face")
    with pytest.raises(ValueError, match="cannot select a vertex"):
        selection.select(EntityRef("vertex", 1))


def test_handle_tag_selects_and_clears():
    selection = Selection(mode="face")
    assert selection.handle_tag(entity_tag(EntityRef("face", 4))) == EntityRef(
        "face", 4
    )
    # A click on empty space clears.
    assert selection.handle_tag("") is None
    assert selection.is_empty()


def test_handle_tag_ignores_the_wrong_kind():
    selection = Selection(mode="face")
    selection.select(EntityRef("face", 1))
    assert selection.handle_tag(entity_tag(EntityRef("edge", 2))) is None
    assert selection.is_empty()


def test_shift_click_on_empty_space_keeps_the_selection():
    selection = Selection(mode="face")
    selection.select(EntityRef("face", 1))
    selection.handle_tag("", extend=True)
    assert len(selection) == 1


def test_tags_reflect_the_selection():
    selection = Selection(mode="edge")
    selection.select_many([EntityRef("edge", 1), EntityRef("edge", 2)])
    assert selection.tags() == ["ent_edge1", "ent_edge2"]


def test_select_many_filters_by_mode():
    selection = Selection(mode="edge")
    selection.select_many(
        [EntityRef("edge", 1), EntityRef("face", 9), EntityRef("edge", 2)]
    )
    assert [ref.id for ref in selection.items] == [1, 2]


def test_listeners_fire_on_change():
    selection = Selection(mode="face")
    seen = []
    selection.add_listener(lambda: seen.append(1))

    selection.select(EntityRef("face", 1))
    selection.select(EntityRef("face", 1))  # no change, no notification
    selection.clear()
    assert len(seen) == 2


def test_describe_reads_naturally():
    selection = Selection(mode="face")
    assert selection.describe() == "No plate selected"
    selection.select(EntityRef("face", 3))
    assert selection.describe() == "Plate 3"
    selection.select(EntityRef("face", 4), extend=True)
    assert selection.describe() == "2 plates selected"


def test_mode_labels_use_modelling_words():
    assert mode_label("vertex") == "Point"
    assert mode_label("edge") == "Line"
    assert mode_label("face") == "Plate"


class _Owner:
    def __init__(self, key, kind=None):
        self.key = key
        if kind is not None:
            self.kind = kind


def test_owner_to_ref_parses_canonical_short_and_odd_keys():
    from anyfem.selection import MeshEntityRef, owner_to_ref, selection_key

    for ref in (EntityRef("edge", 12), MeshEntityRef("node", 0),
                MeshEntityRef("element", 10**12), MeshEntityRef("element_face", (3, 4))):
        adapted = owner_to_ref(_Owner(selection_key(ref)))
        assert adapted == ref and type(adapted) is type(ref)
        assert hash(adapted) == hash(ref)
    node = owner_to_ref(_Owner("mesh.node:7"))
    assert (node.kind, node.id, node.mesh_id) == ("node", 7, None)
    assert owner_to_ref(_Owner("mesh/element/9")) is None
    assert owner_to_ref(_Owner("mesh.element/9")) == MeshEntityRef("element", 9)
    assert owner_to_ref(_Owner("element_face5.6")) == MeshEntityRef("element_face", (5, 6))
    assert owner_to_ref(_Owner("face7")) == EntityRef("face", 7)
    assert owner_to_ref(_Owner("٣", "node")) == MeshEntityRef("node", 3)
    assert owner_to_ref(_Owner("mesh.node:٣")) is None


def test_owner_to_ref_hint_precedence_unwrap_and_errors():
    from anyfem.selection import MeshEntityRef, owner_to_ref

    assert owner_to_ref(_Owner("geometry.face:3", "mesh.element")) == MeshEntityRef("element", 3)
    assert owner_to_ref(_Owner("x-4-y", "vertex")) == EntityRef("vertex", 4)

    class Hit:
        owner = _Owner("mesh.element:2")

    assert owner_to_ref(Hit()) == MeshEntityRef("element", 2)
    ref = EntityRef("face", 1)
    assert owner_to_ref(ref) is ref
    assert owner_to_ref(object()) is None
    with pytest.raises(ValueError, match="cannot adapt pick owner: pick owner has no key"):
        owner_to_ref(object(), strict=True)
    with pytest.raises(ValueError, match="pick owner key is empty"):
        owner_to_ref(_Owner(""), strict=True)
    with pytest.raises(ValueError, match="unknown owner kind 'solid'"):
        owner_to_ref(_Owner("a1", "solid"), strict=True)
    with pytest.raises(ValueError, match="does not belong to geometry"):
        owner_to_ref(_Owner("geometry.node:1"), strict=True)
    with pytest.raises(ValueError, match="carries no supported entity ID"):
        owner_to_ref(_Owner("nonsense"), strict=True)
    assert owner_to_ref(_Owner(None)) is None


@pytest.fixture
def ref_cache():
    from anyfem import selection as module

    module._cached_owner_ref.cache_clear()
    yield module._cached_owner_ref
    module._cached_owner_ref.cache_clear()


_PRODUCTION_OWNERS = (
    ("ent_face1", "geometry.face", EntityRef("face", 1)),
    ("ent_element1", "mesh.element", None),
    ("ent_element_face1_0", "mesh.element_face", None),
    ("ent_node1", "mesh.node", None),
)


def test_owner_ref_cache_hits_production_and_dotted_keys(ref_cache):
    from anyfem.selection import MeshEntityRef, owner_to_ref

    expected = {
        "ent_face1": EntityRef("face", 1),
        "ent_element1": MeshEntityRef("element", 1),
        "ent_element_face1_0": MeshEntityRef("element_face", (1, 0)),
        "ent_node1": MeshEntityRef("node", 1),
    }
    for key, hint, _ in _PRODUCTION_OWNERS:
        assert owner_to_ref(_Owner(key, hint)) == expected[key]
    assert ref_cache.cache_info().misses == 4
    for key, hint, _ in _PRODUCTION_OWNERS:
        owner = _Owner(key, hint)
        assert owner_to_ref(owner) is owner_to_ref(_Owner(key, hint))
    info = ref_cache.cache_info()
    assert (info.misses, info.hits) == (4, 8)
    # dotted selection_key spellings, with and without a hint
    first = [owner_to_ref(_Owner(f"mesh.element:{n}", "mesh.element")) for n in range(1, 501)]
    again = [owner_to_ref(_Owner(f"mesh.element:{n}", "mesh.element")) for n in range(1, 501)]
    assert all(a is b for a, b in zip(first, again))
    assert type(first[0]) is MeshEntityRef and first[0].id == 1
    assert ref_cache.cache_info().currsize == 504
    assert owner_to_ref(_Owner("mesh.element:1")) == first[0]
    assert ref_cache.cache_info().currsize == 505
    with pytest.raises(AttributeError):  # shared results stay immutable
        first[0].id = 99


def test_owner_ref_cache_retains_no_owners_or_failures(ref_cache):
    import gc
    import weakref
    from anyfem.selection import owner_to_ref

    class Weak(_Owner):
        pass

    owner = Weak("ent_face5", "geometry.face")
    watcher = weakref.ref(owner)
    assert owner_to_ref(owner) == EntityRef("face", 5)
    del owner
    gc.collect()
    assert watcher() is None
    size = ref_cache.cache_info().currsize
    for key, hint in (("ent_solid3", ""), ("geometry.node:1", ""), ("mesh.node:x", ""),
                      ("ent_face1", "solid"), ("mesh.node:٣", "")):
        assert owner_to_ref(_Owner(key, hint)) is None
        with pytest.raises(ValueError):
            owner_to_ref(_Owner(key, hint), strict=True)
    assert ref_cache.cache_info().currsize == size


def test_owner_ref_cache_is_bounded_and_bypasses_untrusted_inputs(ref_cache):
    from anyfem.selection import MeshEntityRef, owner_to_ref

    assert ref_cache.cache_info().maxsize == 16384
    huge = "mesh.element:" + "9" * 500
    assert owner_to_ref(_Owner(huge)).id == int("9" * 500)
    assert owner_to_ref(_Owner("mesh.element:1", "x" * 40), strict=False) is None
    # legacy / noncanonical / unprefixed keys bypass the cache but parse exactly
    assert owner_to_ref(_Owner("x-4-y", "vertex")) == EntityRef("vertex", 4)
    assert owner_to_ref(_Owner("element_face5.6")) == MeshEntityRef("element_face", (5, 6))
    assert owner_to_ref(_Owner("face7")) == EntityRef("face", 7)
    assert owner_to_ref(_Owner("٣", "node")) == MeshEntityRef("node", 3)
    info = ref_cache.cache_info()
    assert (info.hits, info.misses, info.currsize) == (0, 0, 0)
    # a key spelled oddly but prefixed still parses exactly as before
    assert owner_to_ref(_Owner("mesh.element:007")) == MeshEntityRef("element", 7)
    assert owner_to_ref(_Owner("mesh.node:-1", "mesh.node")) == MeshEntityRef("node", 1)
    assert owner_to_ref(_Owner("geometry.face:3", "mesh.element")) == MeshEntityRef("element", 3)
    assert owner_to_ref(_Owner("geometry.face:3")) == EntityRef("face", 3)  # hint is part of the key
    assert owner_to_ref(_Owner("mesh.node:٣")) is None


def test_owner_ref_cache_keeps_duplicates_rejections_and_strict_behaviour(ref_cache):
    from anyfem.selection import MeshEntityRef

    selection = Selection(mode="element", domain="mesh")
    owners = [_Owner("ent_element1", "mesh.element"), _Owner("ent_element1", "mesh.element"),
              _Owner("ent_face1", "geometry.face"), _Owner("ent_element2", "mesh.element"),
              _Owner("ent_bogus", "mesh.element")]
    for _ in range(2):  # the second pass is served from the cache
        change = selection.apply_owners(owners)
        assert selection.items == [MeshEntityRef("element", 1), MeshEntityRef("element", 2)]
        assert len(change.rejected) == 2
    assert ref_cache.cache_info().hits > 0


def test_apply_owners_large_replace_keeps_order_duplicates_and_rejections():
    from anyfem.selection import MeshEntityRef

    selection = Selection(mode="element", domain="mesh")
    owners = [_Owner(f"mesh.element:{number % 3000}") for number in range(10000)]
    owners.insert(5, _Owner("geometry.face:1"))
    owners.append(_Owner("bogus"))
    change = selection.apply_owners(owners)
    assert selection.items == [MeshEntityRef("element", number) for number in range(3000)]
    assert len(change.rejected) == 2
    assert selection.last_rejection == "the picked owner has no supported ANYfem entity reference"
    assert selection.apply_owners([_Owner("bogus")]).after == tuple(selection.items)
    assert selection.apply_owners([]).after == ()
