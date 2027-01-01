"""Persisted, engineering-neutral presentation state and deterministic sampling."""
from __future__ import annotations
from copy import deepcopy
import json
import math
import numpy as np


def validate_presentation(value):
    if not isinstance(value, dict):
        raise ValueError('presentation must be an object')
    if not value:
        return {}
    if value.get('version') != 1:
        raise ValueError('unsupported presentation metadata version')
    if set(value) - {'version', 'views', 'annotations', 'workspace'}:
        raise ValueError('unknown presentation metadata member')
    for key in ('views', 'workspace'):
        if key in value and not isinstance(value[key], dict):
            raise ValueError(f'presentation.{key} must be an object')
    if not isinstance(value.get('annotations', []), list):
        raise ValueError('presentation.annotations must be a list')
    # JSON boundary refuses non-finite values, mutable runtime objects and cycles.
    return json.loads(json.dumps(value, allow_nan=False))


def store_presentation(session, change, label='Presentation settings'):
    """Use document transactions while preserving model/mesh/job identities."""
    with session.transaction(label, solver_affecting=False):
        state=deepcopy(session.project.presentation) or {'version': 1}
        change(state)
        session.project.presentation=validate_presentation(state)


def store_workspace(session, record, label='Presentation settings'):
    """Replace ``presentation['workspace']`` with ``record``.

    Only an exact ``DocumentSession`` over an exact ``Project`` that is idle and
    writable, with ordinary JSON data in both the old presentation and the new
    record, takes the one-serialization route.  Everything else (subclasses,
    instance overrides, open transactions, read-only, custom containers,
    non-finite numbers) takes the general ``store_presentation`` transaction
    before any side-effectful validation.  An invalid old presentation is
    refused (``ValueError``) and left untouched on either route.
    """
    if _eligible(session, record):
        old = session.project.presentation
        state = validate_presentation(old) or {'version': 1}
        state['workspace'] = record
        session._replace_presentation(validate_presentation(state), label)
        return
    store_presentation(session, lambda state: state.update(workspace=record), label)


_OVERRIDABLE = ('transaction', '_make_revision', '_commit', '_replace_presentation')


def _plain_json(value, depth=0):
    """True only for ordinary finite JSON data built from exact builtin types.

    Lists and exact ``tuple`` values are both accepted as sequences."""
    if depth > 64:
        return False
    kind = type(value)
    if value is None or kind in (str, bool, int):
        return True
    if kind is float:
        return math.isfinite(value)
    if kind is list or kind is tuple:
        # Exact built-in tuples (e.g. contour levels from parse_numeric_sequence)
        # are ordinary JSON input; validate_presentation normalizes them to lists.
        # Tuple subclasses such as namedtuples are rejected by the exact-type test.
        return all(_plain_json(item, depth + 1) for item in value)
    if kind is dict:
        return all(type(key) is str and _plain_json(item, depth + 1) for key, item in value.items())
    return False


def _eligible(session, record):
    from ..document import DocumentSession
    from ..model.project import Project
    if type(session) is not DocumentSession:
        return False
    attributes = vars(session)
    if any(name in attributes for name in _OVERRIDABLE):
        return False
    project = attributes.get('project')
    if type(project) is not Project or 'presentation' not in vars(project):
        return False
    if attributes.get('read_only') is not False or attributes.get('_transaction_depth') != 0:
        return False
    return _plain_json(vars(project)['presentation']) and _plain_json(record) and type(record) is dict


def stable_sample_ids(ids, maximum=2000):
    if isinstance(maximum, bool) or not 1 <= int(maximum) <= 2000:
        raise ValueError('glyph sample count must be between 1 and 2000')
    ids=sorted(set(int(i) for i in ids))
    if len(ids) <= maximum:
        return tuple(ids)
    return tuple(ids[i] for i in np.linspace(0, len(ids)-1, int(maximum), dtype=int))


def annotation_stale(record, document_id, mesh_identity):
    return (not mesh_identity or not record.get('mesh_identity') or record.get('document_id') != document_id or record.get('mesh_identity') != mesh_identity)


def section_box_values(center, half_extents, orientation=(0,0,0,1)):
    c=np.asarray(center,dtype=float); h=np.asarray(half_extents,dtype=float);q=np.asarray(orientation,dtype=float)
    if c.shape!=(3,) or h.shape!=(3,) or q.shape!=(4,) or not all(np.isfinite(v).all() for v in (c,h,q)):
        raise ValueError('section box needs finite center xyz, positive half-extents xyz and quaternion xyzw')
    if np.any(h<=0) or np.linalg.norm(q)<=1e-12:
        raise ValueError('section box half-extents and quaternion norm must be positive')
    return c.tolist(),h.tolist(),(q/np.linalg.norm(q)).tolist()


def camera_record(canvas):
    state=canvas.export_view_state()
    def point(v):return [float(v.x),float(v.y),float(v.z)]
    return dict(position=point(state.camera_position),target=point(state.camera_target),
                up=point(state.camera_world_up),fov=state.fov,near=state.near,far=state.far)


def apply_camera(canvas, record):
    from dataclasses import replace
    from any3dview import Point3D
    state=canvas.export_view_state()
    canvas.apply_view_state(replace(state,camera_position=Point3D(*record['position']),
        camera_target=Point3D(*record['target']),camera_world_up=Point3D(*record['up']),
        fov=float(record['fov']),near=float(record['near']),far=float(record['far'])))
