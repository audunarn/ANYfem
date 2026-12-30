from __future__ import annotations

from dataclasses import dataclass

from tools.check_licenses import INSTALLED_LICENSE_ALIASES, _license_from_metadata,_declared_requirements
import pytest


@dataclass
class _Distribution:
    metadata: dict[str, str]


def test_separate_extras_record_each_requirement_without_losing_source_pins():
    metadata={"build-system":{"requires":[]},"project":{"optional-dependencies":{
        "gui":["Viewer @ git+https://example.com/viewer@abc"],"qt":["Viewer>=1"]}}}
    assert _declared_requirements(metadata)=={("viewer","optional:gui"):"Viewer @ git+https://example.com/viewer@abc",
        ("viewer","optional:qt"):"Viewer>=1"}
    metadata["project"]["optional-dependencies"]["qt"].append("Viewer>=2")
    with pytest.raises(SystemExit,match="duplicate"):_declared_requirements(metadata)


@pytest.mark.parametrize("expression", [
    "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "BSD-3-Clause AND 0BSD AND MIT AND CC0-1.0"])
def test_numpy_spdx_expression_is_preserved_and_accepted(expression) -> None:
    distribution = _Distribution({"License-Expression": expression})

    assert _license_from_metadata(distribution, name="numpy") == expression
    assert expression in INSTALLED_LICENSE_ALIASES["numpy"]
    assert expression.replace("CC0-1.0", "GPL-3.0-only") not in INSTALLED_LICENSE_ALIASES["numpy"]


def test_reviewed_scipy_legacy_notice_is_normalized() -> None:
    distribution = _Distribution(
        {
            "License": "\n".join(
                (
                    "Copyright (c) 2001-2002 Enthought, Inc.",
                    "Name: OpenBLAS",
                    "License: BSD-3-Clause",
                    "Name: GCC runtime library",
                    "GPL-3.0-or-later WITH GCC-exception-3.1",
                )
            )
        }
    )

    assert _license_from_metadata(
        distribution, name="scipy"
    ) == "BSD-3-Clause AND bundled-component-licenses"


def test_incomplete_scipy_legacy_notice_is_not_normalized() -> None:
    legacy = "\n".join(
        (
            "Copyright (c) 2001-2002 Enthought, Inc.",
            "Name: OpenBLAS",
            "License: BSD-3-Clause",
        )
    )
    distribution = _Distribution({"License": legacy})

    assert _license_from_metadata(distribution, name="scipy") == legacy


@pytest.mark.parametrize('reported',['MIT','MIT License'])
def test_ezdxf_installed_metadata_accepts_verified_mit_aliases(monkeypatch, reported):
    from tools import check_licenses
    monkeypatch.setattr(check_licenses.importlib_metadata,'distribution',lambda name:_Distribution({'License':reported}))
    check_licenses._check_installed([{'name':'ezdxf','scope':'optional:drawings'}])


def test_ezdxf_installed_metadata_still_refuses_other_licenses(monkeypatch):
    from tools import check_licenses
    monkeypatch.setattr(check_licenses.importlib_metadata,'distribution',lambda name:_Distribution({'License':'GPL-3.0-only'}))
    with pytest.raises(SystemExit,match='review-required'):
        check_licenses._check_installed([{'name':'ezdxf','scope':'optional:drawings'}])


def _not_installed(name):
    from tools import check_licenses
    raise check_licenses.importlib_metadata.PackageNotFoundError(name)


def test_missing_core_dependency_still_fails(monkeypatch):
    from tools import check_licenses
    monkeypatch.setattr(check_licenses.importlib_metadata,'distribution',_not_installed)
    with pytest.raises(SystemExit,match='not installed'):
        check_licenses._check_installed([{'name':'numpy','scope':'runtime'}])


def test_missing_optional_extra_dependency_is_skipped_with_note(monkeypatch,capsys):
    from tools import check_licenses
    monkeypatch.setattr(check_licenses.importlib_metadata,'distribution',_not_installed)
    check_licenses._check_installed([{'name':'pypardiso','scope':'optional:fast'}])
    note=capsys.readouterr().out
    assert 'pypardiso' in note and 'optional:fast' in note


def test_installed_optional_dependency_wrong_license_still_fails(monkeypatch):
    from tools import check_licenses
    monkeypatch.setattr(check_licenses.importlib_metadata,'distribution',lambda name:_Distribution({'License':'GPL-3.0-only'}))
    with pytest.raises(SystemExit,match='review-required'):
        check_licenses._check_installed([{'name':'pypardiso','scope':'optional:fast'}])


@pytest.mark.parametrize('name,license,accepted',[('anybuckling','GPL-3.0-or-later',True),('anybuckling','AGPL-3.0-or-later',False),
    ('anybuckling','GPL-2.0-only',False),('anyfatigue','GPL-3.0-or-later',False),('pyside6','GPL-3.0-or-later',False)])
def test_a_reviewed_copyleft_license_is_accepted_for_its_own_package_only(monkeypatch,name,license,accepted):
    from tools import check_licenses
    monkeypatch.setattr(check_licenses.importlib_metadata,'distribution',lambda _name:_Distribution({'License-Expression':license}))
    if accepted:
        check_licenses._check_installed([{'name':name,'scope':'optional:x'}])
    else:
        with pytest.raises(SystemExit,match='review-required'):
            check_licenses._check_installed([{'name':name,'scope':'optional:x'}])


def test_installed_optional_lookup_uses_normalized_name(monkeypatch):
    from tools import check_licenses
    def lookup(name):
        if name!='pypardiso':
            raise check_licenses.importlib_metadata.PackageNotFoundError(name)
        return _Distribution({'License':'GPL-3.0-only'})
    monkeypatch.setattr(check_licenses.importlib_metadata,'distribution',lookup)
    with pytest.raises(SystemExit,match='review-required'):
        check_licenses._check_installed([{'name':'pypardiso ','scope':'optional:fast'}])
