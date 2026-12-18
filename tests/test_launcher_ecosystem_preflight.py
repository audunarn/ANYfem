"""Headless checks for the latest-only source launcher."""

from __future__ import annotations

from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path
import runpy
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_launcher_import_paths(monkeypatch):
    """Launcher promotion is intentional; each test owns its temporary sys.path."""
    monkeypatch.setattr(sys, 'path', list(sys.path))


def _namespace():
    return runpy.run_path(str(ROOT / "run_gui.py"), run_name="preflight_test")


def _versions() -> dict[str, str]:
    return {
        "ANYmaterial": "0.2.0",
        "ANYloads": "0.1.0",
        "ANYgeometry": "0.4.7",
        "ANYfileio": "0.3.4",
        "ANYmesher": "0.5.1",
        "ANY3dView": "0.5.6",
        "ANYpostFE": "0.1.3",
        "ANYfeSolver-results": "2.2.0",
        "ANYtk3D": "0.5.5",
        "ANYfeSolver": "0.5.0",
        "ANYfem": "0.4.2",
    }


def _origins(namespace) -> dict[str, str]:
    return {
        module: str(source / module / "__init__.py")
        for _distribution, module, source in namespace["_SOURCE_PROJECTS"]
    }


def test_launcher_recognizes_hosted_ecosystem_checkout_layout(monkeypatch):
    ecosystem = ROOT / ".ecosystem"
    original_is_dir = Path.is_dir

    def is_dir(path: Path) -> bool:
        if path == ecosystem:
            return True
        return original_is_dir(path)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    namespace = _namespace()

    assert namespace["_ECOSYSTEM_WORKSPACE"] == ecosystem
    assert namespace["_ANY3DVIEW_PROJECT"] == ecosystem / "ANY3dView"
    assert namespace["_ANYTK3D_PROJECT"] == ecosystem / "ANYtk3D"
    assert namespace["_ANYFESOLVER_PROJECT"] == ecosystem / "ANYfeSolver"
    assert ("ANYfeSolver-results", "anyfesolver_results",
            ecosystem / "ANYfeSolver" / "packages" / "results" / "src") in namespace["_SOURCE_PROJECTS"]


def test_existing_editable_paths_are_promoted_ahead_of_installed_packages(monkeypatch, tmp_path):
    namespace = _namespace()
    sources = list(dict.fromkeys(source for _dist, _module, source in namespace["_SOURCE_PROJECTS"] if source.is_dir()))
    installed = tmp_path / "site-packages"
    package = installed / "anymaterial"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    # An editable .pth can already expose all siblings after an installed wheel.
    # Use alternate separators to also exercise equivalent Windows path strings.
    monkeypatch.setattr(sys, "path", [str(installed), *sys.path, *(p.as_posix() for p in sources)])
    assert PathFinder.find_spec("anymaterial", sys.path).origin == str(package / "__init__.py")
    namespace = _namespace()
    assert sys.path[:len(sources)] == [str(source) for source in sources]
    material = next(source for _dist, module, source in namespace["_SOURCE_PROJECTS"] if module == "anymaterial")
    assert PathFinder.find_spec("anymaterial", sys.path).origin == str(material / "anymaterial" / "__init__.py")


def test_latest_sources_and_metadata_pass_without_importing_tk():
    namespace = _namespace()
    versions = _versions()
    origins = _origins(namespace)

    namespace["require_compatible_ecosystem"](
        versions.__getitem__, origins.__getitem__
    )


def test_launcher_rejects_geometry_below_mesher_floor():
    namespace = _namespace()
    versions = {**_versions(), "ANYgeometry": "0.4.6"}
    with pytest.raises(RuntimeError, match="ANYgeometry.*0.4.7"):
        namespace["require_compatible_ecosystem"](
            versions.__getitem__, _origins(namespace).__getitem__
        )


def test_launcher_selects_the_coordinated_viewer_source_trees():
    namespace = _namespace()
    core = namespace["_ANY3DVIEW_PROJECT"]
    software = namespace["_ANYTK3D_PROJECT"]
    command = namespace["editable_repair_command"]()

    assert namespace["_version_at_least"](
        namespace["_declared_project_version"](core), "0.5.1"
    )
    assert namespace["_version_at_least"](
        namespace["_declared_project_version"](software), "0.5.1"
    )
    assert f'-e "{core}[gpu,qt]"' in command
    assert f'-e "{software}"' in command
    assert command.index(str(core)) < command.index(str(software))


def test_launcher_selects_a_compatible_anymesher_checkout():
    namespace = _namespace()
    project = namespace["_ANYMESHER_PROJECT"]

    assert namespace["_version_at_least"](
        namespace["_declared_project_version"](project), "0.5.0"
    )
    assert f'-e "{project}"' in namespace["editable_repair_command"]()


def test_mesher_selector_skips_below_floor_checkout(tmp_path,monkeypatch):
    namespace=_namespace();select=namespace['_qualified_anymesher_project']
    for relative,version in [('ANYmesher','0.5.0'),('ANYfeSolver/.compat_anymesher_025','0.5.1')]:
        path=tmp_path/relative;path.mkdir(parents=True)
        (path/'pyproject.toml').write_text('[project]\nversion = "'+version+'"\n')
    monkeypatch.delenv('ANYMESHER_SOURCE',raising=False);monkeypatch.delenv('ANYMESHER_025_SOURCE',raising=False)
    monkeypatch.setitem(select.__globals__,'_ECOSYSTEM_WORKSPACE',tmp_path)
    assert select()==tmp_path/'ANYfeSolver/.compat_anymesher_025'
    (tmp_path / "ANYmesher" / "pyproject.toml").write_text('[project]\nversion = "0.5.1"\n')
    assert select() == tmp_path / "ANYmesher"


def test_runtime_source_version_and_origin_are_separately_checked(monkeypatch):
    namespace=_namespace();read=namespace['_active_distribution_version']
    monkeypatch.setattr(namespace['metadata'],'version',lambda name:'2.0.0')
    declared=namespace['_declared_project_version'](namespace['_ANYFESOLVER_PROJECT']/'packages/results')
    assert read('ANYfeSolver-results')==declared
    origins=_origins(namespace);origins['anyfesolver_results']='C:/unrelated/site-packages/anyfesolver_results/__init__.py'
    assert any('anyfesolver_results' in error for error in namespace['ecosystem_origin_problems'](origins.__getitem__))


@pytest.mark.parametrize("source_version", ["0.5.1", "0.5.2", "1.0.0"])
def test_launcher_uses_selected_source_version_when_metadata_is_stale(
    monkeypatch, tmp_path, source_version,
):
    namespace = _namespace()
    versions = _versions()
    versions["ANYmesher"] = "0.3.2"
    monkeypatch.setattr(namespace["metadata"], "version", versions.__getitem__)
    source = tmp_path / "ANYmesher"
    (source / "src").mkdir(parents=True)
    (source / "pyproject.toml").write_text(
        f'[project]\nversion = "{source_version}"\n', encoding="utf-8"
    )
    reader = namespace["_active_distribution_version"]
    monkeypatch.setitem(reader.__globals__, "_SOURCE_PROJECTS", tuple(
        (distribution, module, source / "src" if distribution == "ANYmesher" else path)
        for distribution, module, path in namespace["_SOURCE_PROJECTS"]
    ))

    assert reader("ANYmesher") == source_version

    def source_aware_reader(name: str) -> str:
        if name == "ANYmesher":
            return namespace["_active_distribution_version"](name)
        return versions[name]

    assert namespace["ecosystem_compatibility_problems"](source_aware_reader) == ()


def test_newer_major_generations_are_not_rejected_by_version_alone():
    namespace = _namespace()
    versions = _versions()
    versions.update(
        {
            "ANYgeometry": "4.0.0",
            "ANYmesher": "3.0.0",
            "ANYfeSolver": "1.0.0",
            "ANYfem": "1.0.0",
        }
    )

    assert namespace["ecosystem_compatibility_problems"](
        versions.__getitem__
    ) == ()


def test_stale_metadata_fails_with_one_dependency_order_repair_command():
    namespace = _namespace()
    versions = _versions()
    origins = _origins(namespace)
    versions["ANYfeSolver"] = "0.2.9"

    with pytest.raises(RuntimeError) as raised:
        namespace["require_compatible_ecosystem"](
            versions.__getitem__, origins.__getitem__
        )

    message = str(raised.value)
    assert "ANYfeSolver>=0.5.0,<0.6: installed metadata reports 0.2.9" in message
    command = namespace["editable_repair_command"]()
    assert command in message
    mesh_project = str(namespace["_ANYMESHER_PROJECT"])
    assert command.index("ANYgeometry") < command.index(mesh_project)
    assert command.index(mesh_project) < command.index("ANYfileIO")
    tk_project = str(namespace["_ANYTK3D_PROJECT"])
    solver_project = str(namespace["_ANYFESOLVER_PROJECT"])
    assert command.index(mesh_project) < command.index(tk_project)
    assert command.index(tk_project) < command.index(f'-e "{solver_project}"')
    assert command.index(f'-e "{solver_project}"') < command.index(
        f'-e "{ROOT}[qt,tk]"'
    )
    runtime_project=str(namespace["_ANYFESOLVER_PROJECT"] / "packages" / "results")
    assert command.index(f'-e "{solver_project}"') < command.index(runtime_project)
    assert command.index(runtime_project) < command.index("ANYpostFE")


def test_wrong_module_origin_is_rejected_before_gui_import():
    namespace = _namespace()
    origins = _origins(namespace)
    origins["anymesher"] = r"C:\stale\site-packages\anymesher\__init__.py"

    problems = namespace["ecosystem_origin_problems"](origins.__getitem__)

    assert len(problems) == 1
    assert "ANYmesher" in problems[0]
    assert "C:\\stale\\site-packages" in problems[0]


def test_missing_distribution_metadata_is_actionable():
    namespace = _namespace()
    versions = _versions()

    def reader(name: str) -> str:
        if name == "ANYfileio":
            raise metadata.PackageNotFoundError(name)
        return versions[name]

    assert namespace["ecosystem_compatibility_problems"](reader) == (
        "ANYfileio>=0.3.4,<0.4: distribution metadata is missing",
    )
