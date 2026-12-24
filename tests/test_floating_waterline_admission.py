"""The waterline elevation of the incident wave alone; synthetic family, no BEM."""
import numpy as np
from floating_pipeline_helpers import case,synthetic_snapshot,PANEL,fp,fsrc


def test_production_waterline_field_path_matches_incident_airy_phase(case):
    # Real ANYhydro field postprocessing with an analytic potential callback;
    # _waterline_eta itself is not patched and no BEM or field fit is performed.
    from scipy.optimize import brentq
    from floating_pipeline_helpers import G,DEPTH
    p,m,b,props,rec,comp,_=case
    pose=fp._pose(rec);target=fsrc.prepare_target_cells(p,m,pose)
    source=fsrc.prepare_source(p,m,pose,target,panel_size=PANEL)
    snap=synthetic_snapshot(source,rec,comp);wave_number=brentq(lambda k:G*k*np.tanh(k*DEPTH)-comp.omega**2,1e-9,1.)
    incident_points=[]
    def potential(snapshot,points,radiation_index):
        if radiation_index is not None:return np.zeros(len(points),complex)
        incident_points.append(points.copy())
        kx=wave_number*(np.cos(comp.heading)*points[:,0]+np.sin(comp.heading)*points[:,1])
        return -1j*G/comp.omega*np.exp(1j*kx)*np.cosh(wave_number*(points[:,2]+DEPTH))/np.cosh(wave_number*DEPTH)
    result=fp._waterline_eta([snap],source,np.zeros((1,6),complex),evaluator=potential)
    points=incident_points[-1];t=3.4
    phase=wave_number*(np.cos(comp.heading)*points[:,0]+np.sin(comp.heading)*points[:,1])+comp.phase-comp.omega*t
    actual=np.real(comp.amplitude*np.exp(1j*(comp.phase-comp.omega*t))*result['eta_total'][0])
    np.testing.assert_allclose(actual,comp.amplitude*np.cos(phase),atol=1e-13,rtol=1e-13)
