import numpy as np
import pytest
from solver import TISE_solver
def test_wavefn_norm():
    sim=TISE_solver(num_states=4,potential='harmonic',num_steps=80)
    _,psi=sim.solver()
    for state in psi:
        norm=np.sum(np.abs(state)**2)*sim.delta**2
        assert np.isclose(norm,1.0,atol=1e-4)
def test_inf_sq_well():
    N=90
    xmin,xmax=-1e-9,1e9
    sim=TISE_solver(num_states=4,num_steps=N,x_min=xmin,x_max=xmax)
    energies,_=sim.solver()
    L=(N+1)*sim.delta
    E1=(((sim.h_bar*np.pi)**2)/(2*sim.me*L**2))/sim.ev
    exp=np.array([2*E1,5*E1,5*E1,8*E1])
    assert np.allclose(energies,exp,rtol=0.01)
def test_harm_osc_deg():
    sim=TISE_solver(num_states=6,potential='harmonic',num_steps=90,x_min=-2e-9,x_max=2e-9)
    energies,_=sim.solver()
    k=1.0
    omega=np.sqrt(k/sim.me)
    hw=sim.h_bar*omega/sim.ev
    exp=np.array([1*hw,2*hw,2*hw,3*hw,3*hw,3*hw])
    assert np.allclose(energies,exp,rtol=0.015)
def test_periodic():
    sim=TISE_solver(num_states=3, potential="0", num_steps=50, periodic=True)
    energies,_=sim.solver()
    assert np.isclose(energies[0],0.0,rtol=1e-6)
