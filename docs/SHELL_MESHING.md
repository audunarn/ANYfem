# Shell meshing in ANYfem

Use **Generate mesh** for a full rebuild. Choose **Automatic** and **Linear**
and set the target size in model length units. On eligible shells, leave the
native, layout and recovery controls untouched so ANYmesher can choose point
placement and geometric approximation. Editing a control group submits its
displayed values. Saved choices still apply.

## Target size and geometry error

Target size controls element spacing. The geometry error limits how far the
mesh may depart from the source surface. Both use model length units.

| Request | What ANYfem sends |
| --- | --- |
| No error supplied | Inherit the saved bound. With no saved bound, allow owner defaults on eligible surfaces. |
| Positive finite error on a curved source | Pass the bound to ANYmesher after qualifying the source. |
| Positive finite error on an ordinary planar face | Keep the bound in preparation metadata. Skip curved qualification and omit the scalar from planar generation. |
| Zero, negative, nonfinite or nonnumeric value | Reject the request. |

In the Qt Mesh panel, **Additional mesh options** accepts a JSON object.
For example, use `{"geometry_approximation_error": 0.0025}` for an explicit
bound. Full workbench commands save it with the native settings. Removing the
key from the next request inherits the saved value. Use a full rebuild when
changing this setting. The [regional update](REGIONAL_REMESHING.md) command
works from an existing baseline.

## Python entry points

For an existing project with no saved bound, choose one of these calls.
`Project.generate_mesh` returns a candidate. It does not allocate permanent
numbers or replace the active workbench mesh.

```python
mesh = project.generate_mesh(0.25, strategy="auto", order="linear")

mesh = project.generate_mesh(
    0.25, strategy="auto", order="linear", geometry_approximation_error=0.0025
)
```

For permanent numbering and an active record, use a mesh session. The job
takes its bound from the project's native settings. This example preserves
other stored parameters and controls.

```python
from anyfem.mesh_jobs import MeshSettings
from anyfem.native_meshing import NativeMeshSettings

current = project.native_mesh_settings or NativeMeshSettings.create(0.25)
data = current.to_dict()
data["parameters"]["geometry_approximation_error"] = 0.0025
project.set_native_mesh_settings(NativeMeshSettings.from_dict(data))

session = project.mesh_session()
request = MeshSettings.create(0.25, strategy="auto", element_order="linear")
published = session.generate_mesh(request)
```

To return to owner defaults, remove the saved parameter with
`data["parameters"].pop("geometry_approximation_error", None)`, apply the
settings again and generate a full mesh. The workbench methods
`generate_mesh` and `generate_mesh_async` accept the same scalar keyword.
The asynchronous method returns a job record. Check its status and diagnostic
before using the result.

## When generation stops

ANYmesher decides whether the source needs material transfer. ANYfem qualifies
the uncut extraction before automatic structural connections (CONNECT).
A component request prepares the structural neighborhood but generates only
its selected faces or members. A qualification token identifies the extraction.
Publishing still requires the owner's live cell and chord evidence for the
generated mesh. Reopening a project restores the saved mesh and numbers.
A new publication needs current proof, even when node IDs match.

A refusal or cancellation leaves the previous active publication in place.
Check the failing stage and owner message. Missing source services, unresolved
clearance, unsupported curves and stale partitions require resolution before
publication. The [Automatic fallback](AUTOMATIC_MESH_RECOVERY.md) is limited
to an eligible structured element-limit refusal.

**Known limitation.** An imprinted spline wall sharing its edge with two
planar deck faces remains unsupported. Automatic clearance and explicit
planar spline sampling have separate proof requirements. Keep CONNECT on.
The [full-cut NURBS](NURBS_CUT_MESH_RELEASE_HOLD.md) and
[reported spline](REPORTED_SPLINE_MESH_RELEASE_HOLD.md) holds remain active. A flat plate that goes
through a curved free-form plate away from its edges makes such a closed cut: the
mesh is refused by plate number after the connections are planned.

## Focused checks

- [Project and native qualification](../tests/test_nurbs_project_source_publication.py)
  checks closure identity, cached preparation and source remapping.
- [App and worker requests](../tests/test_source_request_paths.py) covers
  stored bounds, rejected updates, cancellation and stale snapshots.
- [Mixed spline diagnostic](../diagnostics/test_imprinted_source_routing.py)
  compares full Project and job refusals at size 0.25 against the local mixed
  selection candidate. It is separate from release qualification.
- [Regional edit and reopen](../diagnostics/test_mesh_general_update.py)
  checks successful regeneration and permanent numbering on supported surfaces.
