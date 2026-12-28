import argparse
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

class TISE_solver:
    def __init__(self,num_states:int=5,potential:str='0',num_steps:int=100,x_min:float=-1e-9,x_max:float=1e-9,periodic:bool=False):
        self.num_states=num_states
        self.potential=potential
        self.num_steps=num_steps
        self.x_min=x_min
        self.x_max=x_max
        self.periodic=periodic
        
        self.preset_pot={'coulomb':'-1.6e-19/(4*pi*8.85e-12*sqrt(r**2+0.01**2)*1e-9)','harmonic':'0.5*1*(r*1e-9)**2/1.6e-19','coulombx':'-1.6e-19/(4*pi*8.85e-12*sqrt(x**2+0.01**2)*1e-9)',
                   'coulomby':'-1.6e-19/(4*pi*8.85e-12*sqrt(y**2+0.01**2)*1e-9)','harmonicx':'0.5*1*(x*1e-9)**2/1.6e-19','harmonicy':'0.5*1*(y*1e-9)**2/1.6e-19'}

        self.x=np.linspace(self.x_min,self.x_max,self.num_steps,endpoint= not self.periodic)
        self.X,self.Y=np.meshgrid(self.x,self.x)
        self.delta=self.x[1]-self.x[0]
        
        self.h_bar=1.0545e-34
        self.me=9.1e-31
        self.ev=1.6e-19
        self.pot_fn,self.Vf,self.V_ev=self.parse_pot(self.potential)
        self.Energy_ev=None
        self.Psi=None
         
    def parse_pot(self,expr=str,Vx_min:float | None=None,Vx_max:float | None=None):
        if Vx_min is None:
            Vx_min=self.x_min
        if Vx_max is None:
            Vx_max=self.x_max
        if expr is None:
            in_bound=(self.X>=Vx_min)&(self.X<=Vx_max) & (self.Y>=Vx_min)&(self.Y<=Vx_max)
            V_ev = np.zeros_like(self.X)
            Vf=V_ev.flatten()    
            return lambda x,y:np.zeros_like(x),Vf,V_ev
        else:
            key = expr.strip().lower()
            if key in self.preset_pot:
                    expr=self.preset_pot[key]
            expr=expr.replace('^','**')
            def pot_fn(x,y):
                r=np.sqrt(x**2+y**2)
                safe_env = {"__builtins__": {},"x": x,"y": y,"r": r,"sin": np.sin,"cos": np.cos,"tan": np.tan,"exp": np.exp,
                            "sqrt": np.sqrt,"abs": np.abs,"log": np.log,"where": np.where,"pi": np.pi,"e": np.e}
                V_ev=eval(expr,safe_env)
                if np.isscalar(V_ev):
                    return np.full_like(x,float(V_ev))
                return V_ev
            in_bound=(self.X>=Vx_min)&(self.X<=Vx_max) & (self.Y>=Vx_min)&(self.Y<=Vx_max)
            V_ev=np.where(in_bound,pot_fn(self.X*1e9,self.Y*1e9),0)
            Vf=(V_ev*self.ev).flatten()    
        return pot_fn,Vf,V_ev
    
    def solver(self):
        mdiag=-2*np.ones(self.num_steps)
        odiag=np.ones(self.num_steps-1)
        I=eye(self.num_steps)
        if not self.periodic:
            lap1d=diags([odiag,mdiag,odiag],[-1,0,1])/self.delta**2
        else:
            lap1d=diags([np.ones(1),odiag,mdiag,odiag,np.ones(1)],[-(self.num_steps-1),-1,0,1,(self.num_steps-1)])/self.delta**2
        lap2d=kron(lap1d,I)+kron(I,lap1d)
        
        H=(-self.h_bar**2/(2*self.me))*lap2d + diags(self.Vf)
        E,psi=eigsh(H,k=self.num_states+1,which='SA')
        eig=np.argsort(E.real)
        self.Energy_ev=E[eig][:self.num_states]/self.ev
        psis=[]
        psi=psi[:,eig]
        for i in range(self.num_states):
            psi_i=psi[:, i].real
            psi_i=(psi_i/np.sqrt(np.sum(np.abs(psi_i)**2)*self.delta**2)).reshape(self.num_steps,self.num_steps)
            psis.append(psi_i)
        self.Psi=np.array(psis)
        return self.Energy_ev,self.Psi
    
    def plotter(self):
        E,Psi=self.solver()
        for idx,i in enumerate(self.Psi):
            fig=plt.figure()
            ax=fig.add_subplot(111, projection='3d')
            P=i**2
            surf=ax.plot_surface(self.X,self.Y,P,cmap='twilight_shifted',rcount=self.num_states,ccount=self.num_steps,antialiased=True)
            ax.view_init(elev=45,azim=-60)
            plt.title(f"State {idx} of probability density")
            plt.xlabel("x (m)")
            plt.ylabel("y (m)")
            ax.set_zlabel("|ψ(x,y)|^2")
            fig.colorbar(surf,ax=ax,shrink=0.5,aspect=12,pad=0.1)
        plt.show()
        print(f"The energies in terms of electron volt are{E.real}")
        
    def plot_grid(self,save_path : str):
        if self.Psi is None or self.Energy_ev is None:
            self.solver()
        tot_pans=self.num_states+1
        cols=min(3,tot_pans)
        rows=int(np.ceil(tot_pans/cols))
        fig=plt.figure(figsize=(cols*5,rows*6))
        ax0=fig.add_subplot(rows,cols,1,projection='3d')
        surf0=ax0.plot_surface(self.X*1e9,self.Y*1e9,self.V_ev,cmap='hot',antialiased=True)
        fig.colorbar(surf0,ax=ax0,shrink=0.5,aspect=12,pad=0.1)
        ax0.set_title(f"Potential V(x,y) [{self.potential}]")
        ax0.set_xlabel("x (nm)")
        ax0.set_ylabel("y (nm)")
        ax0.set_zlabel("V (eV)")
        for idx,i in enumerate(self.Psi):
            ax=fig.add_subplot(rows,cols,idx+2,projection='3d')
            P=i**2
            surf=ax.plot_surface(self.X,self.Y,P,cmap='twilight_shifted',rcount=self.num_states,ccount=self.num_steps,antialiased=True)
            ax.view_init(elev=45,azim=-60)
            plt.title(f"State {idx} of probability density")
            plt.xlabel("x (m)")
            plt.ylabel("y (nm)")
            ax.set_zlabel("|ψ(x,y)|^2")
            fig.colorbar(surf,ax=ax,shrink=0.5,aspect=12,pad=0.1)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved summary plot to {save_path}")
        plt.show()    
def parse_args():
    parser = argparse.ArgumentParser(description="2D Time-Independent Schrödinger Equation Solver")
    parser.add_argument("-p","--potential",type=str,default=None,help="Potential preset (harmonic, coulomb, periodic) or formula in eV")
    parser.add_argument("-n","--states",type=int,default=5,help="Number of eigenstates to compute (default: 5)")
    parser.add_argument("-g","--grid",type=int,default=100,help="Grid resolution N x N (default: 100)")
    parser.add_argument("--range-nm",type=float,default=1.0,help="Half-width of spatial domain in nm (default: 1.0 -> [-1, 1] nm)")
    parser.add_argument("--periodic",action="store_true",help="Enable periodic boundary conditions",)
    parser.add_argument("--save",type=str,default=None,help="Filepath to save the output PNG (e.g., assets/harmonic.png)")
    return parser.parse_known_args()[0]


if __name__ == "__main__":
    args = parse_args()
    pot_expr = args.potential
    if pot_expr is None:
        print("Presets: coulomb, harmonic, periodic | Or enter custom V(x,y) in eV")
        pot_expr = input("V(x, y) = ").strip() or "0"
    sim = TISE_solver(
    num_states=args.states,
    potential=pot_expr,
    num_steps=args.grid,
    x_min=-args.range_nm * 1e-9,
    x_max=args.range_nm * 1e-9,
    periodic=args.periodic,)
    energies, _ = sim.solver()
    print("\nAllowed Energy Levels (eV):")
    for i, e_val in enumerate(energies):
        print(f"  State {i}: {e_val:.5f} eV")

    sim.plot_grid(save_path=args.save)
   
