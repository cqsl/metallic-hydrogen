import flax.linen as nn 
from utils import create_cubic_grid, coordinate_difference_utri, coordinate_difference, smallest_wavevectors_twist
from jax.nn.initializers import zeros, ones
from typing import Union
import jax.numpy as jnp
from MPNN_one_body import MPNN as MPNN_pp
from MPNN_two_body import MPNN
import jax 
from mlp import MLP
from netket.utils import HashableArray


def yukawa_pseudopotential(dist: jnp.array, a: float, b: float) -> jnp.array:
    return a * (1 - jnp.exp(-dist/b)) / dist
    
def pade_pseudopotential(dist: jnp.array, a: float, b: float) -> jnp.array:
    return a * dist / (1 + b * dist)

def sine_diff(x: jnp.array, L: Union[jnp.array,float]) -> jnp.array:
    return (L/jnp.pi) * jnp.sin(jnp.pi * x / L)  # for the slope to be 1 at r->0

class BFYijJastrowPseudopotsBFyiyISlaterBlochLikeOrbsTABC(nn.Module):

    grid_n_max: int
    d: int
    n_per_spin: tuple
    L: float
    n_backflow_iter: int
    proton_coordinates: HashableArray
    param_dtype: jnp.float64

    @nn.compact
    def __call__(self, x):

        flag = 1 if x.ndim == 1 else 0
        x = x[None] if x.ndim == 1 else x

        d = self.d
        if isinstance(self.L, tuple):
            L = jnp.array(self.L)
        else:
            L = self.L
        N_e_spin_up, N_e_spin_down = self.n_per_spin

        batch_shape, hilb_size = x.shape  # assumes batched samples
        N_e = hilb_size // d - 1  # N_e = number of electrons = number of protons

        twist_angles = x[:,-d:]  # (M,d) 
        ri = x[:,:N_e*d].reshape(batch_shape,N_e,d)  # electron coordinates (M,N_e,d)
        RI = jnp.array(self.proton_coordinates)  # proton coordinates (N_p,d)  

        N_e_spin_up, N_e_spin_down = self.n_per_spin
        MPNN_ee = MPNN(
            n_up=N_e_spin_up,
            n_down=N_e_spin_down,
            L=L,
            embedding_dim=8,
            intermediate_dim=8,
            mlp_layers=1,
            attention_dim=8,
            n_features=8,
            n_interactions=self.n_backflow_iter,
        )

        ## Calculate electronic and protonic backflow 
        yi, Yij, *_ = MPNN_ee(ri, RI)

        N_p_spin_up, N_p_spin_down = self.n_per_spin
        _MPNN_pp = MPNN_pp(
            n_up=N_p_spin_up,
            n_down=N_p_spin_down,
            L=L,
            embedding_dim=8,
            intermediate_dim=8,
            mlp_layers=1,
            attention_dim=8,
            n_features=8,
            n_interactions=self.n_backflow_iter,
        )

        yI, *_ = _MPNN_pp(RI, RI)

        diff_ee = coordinate_difference_utri(ri)  # (M,N_e(N_e-1)/2,d)
        diff_ep = coordinate_difference(ri, RI)  # (M,N_p,N_e,d)

        dist_ee = jnp.linalg.norm(sine_diff(diff_ee, L), axis=-1)  # (M,N_e(N_e-1)/2,d),(M,_,d)->(M,N_e(N_e-1)/2)
        dist_ep = jnp.linalg.norm(sine_diff(diff_ep, L), axis=-1)  # (M,N_p,N_e)

        ## Jastrow part
        jastrow_weights_ee = self.param('jastrow_weights_ee', ones, (2,), self.param_dtype)
        u_ee = yukawa_pseudopotential(dist_ee, *jastrow_weights_ee)  # (M,N_e(N_e-1)/2)

        jastrow_weights_ep = self.param('jastrow_weights_ep', ones, (2,), self.param_dtype)
        u_ep = pade_pseudopotential(dist_ep, *jastrow_weights_ep)  # (M,N_e,N_p)

        w_ee = self.param("jastrow_ee_2", zeros, (1,), self.param_dtype)
        w_ep = self.param("jastrow_ep_2", zeros, (1,), self.param_dtype)
        jastrow_term = -w_ee * jnp.sum(u_ee, axis=-1) - w_ep * jnp.sum(u_ep, axis=(-1,-2)) 

        bf_jastrow_weight = self.param("bf_jastrow_weight", zeros, (1,), float)
        mlp_jastrow = MLP(out_dim=1, hidden_layers=(8,) * 1)
        jastrow_term += bf_jastrow_weight * jnp.sum(mlp_jastrow(Yij).squeeze(), axis=(-1,-2))  # (M,)


        ## Slater part
        N_up = N_e_spin_up
        N_down = N_e_spin_down

        # Add electronic backflow in the orbitals
        bf_ri_weights_re = self.param("bf_ri_weights_re", zeros, (d,yi.shape[-1]), jnp.float64)
        bf_ri_weights_im = self.param("bf_ri_weights_im", zeros, (d,yi.shape[-1]), jnp.float64)
        bf_ri_weights = bf_ri_weights_re + 1j * bf_ri_weights_im
        ri_yi = ri + jnp.einsum('ij,klj->kli', bf_ri_weights, yi)  # (M,N_e,d)

        n_max = 5
        assert N_up == N_down  # the following assumes N_up = N_down (to avoid redundant calculations), so we assume k_up = k_down
        ks_up = jax.vmap(smallest_wavevectors_twist, in_axes=(None,None,0,None,None))(L, d, twist_angles, n_max, N_up)  # (M,d,),(M,d)->(M,N_k_up,d)
        n_times_L = create_cubic_grid(d=d, n_max=self.grid_n_max) * L  # (N_n,d)

        # Calculate electronic-protonic distance (with electronic backflow only -- no protonic backflow)
        diff_ep_yi = coordinate_difference(ri_yi, RI)  # (M,N_p,N_e,d)
        ri_minus_RI_minus_nL = diff_ep_yi[:,:,:,None,:] - n_times_L[None,None,None,:,:]  # (M,N_p,N_e,1,d),(1,1,1,N_n,d)->(M,N_p,N_e,N_n,d)
        periodized_ep_dist_up = jnp.linalg.norm(ri_minus_RI_minus_nL[:,:,:N_up,...], axis=-1)  # (M,N_p,N_e_up,N_n,d)->(M,N_p,N_e_up,N_n,)
        periodized_ep_dist_down = jnp.linalg.norm(ri_minus_RI_minus_nL[:,:,N_up:,...], axis=-1) 

        gaussian_width = self.param('gaussian_width', ones, (1,), float)
        gaussians_up = jnp.exp(-0.5 * periodized_ep_dist_up ** 2 /  gaussian_width ** 2)  # (M,N_p,N_e_up,N_n,)
        gaussians_down = jnp.exp(-0.5 * periodized_ep_dist_down ** 2 / gaussian_width ** 2)

        bf_RI_weights_re = self.param("bf_RI_weights_re", zeros, (d,yI.shape[-1]), jnp.float64)
        bf_RI_weights_im = self.param("bf_RI_weights_im", zeros, (d,yI.shape[-1]), jnp.float64)
        bf_RI_weights = bf_RI_weights_re + 1j * bf_RI_weights_im
        RI_yI = RI + jnp.einsum('ij,klj->kli', bf_RI_weights, yI)  # (M,N_p,d)

        RI_yI_nL = RI_yI[:,:,None,:] + n_times_L[None,None,:,:]  # (M,N_p,1,d),(1,1,N_n,d)->(M,N_p,N_n,d)
        oscillating_part_up = jnp.exp(1j * jnp.einsum('mij,mklj->mikl', ks_up, RI_yI_nL))  # (M,N_k_up,d), (M,N_p,N_n,d) -> (M,N_k_up,N_p,N_n)
        oscillating_part_down = oscillating_part_up

        orbitals_up = jnp.einsum('...ipq,...pjq->...ij', oscillating_part_up, gaussians_up)  # (M,N_k_up,N_p,N_n), (M,N_p,N_e_up,N_n) -> (M,N_k_up,N_e_up)
        orbitals_down = jnp.einsum('...ipq,...pjq->...ij', oscillating_part_down, gaussians_down)  

        sign_up, logdet_up = jnp.linalg.slogdet(orbitals_up) if N_up != 0 else (1.,0.)  # (M,), (M,)
        sign_down, logdet_down = jnp.linalg.slogdet(orbitals_down) if N_down != 0 else (1.,0.)  # (M,), (M,)

        slater_term = jnp.log(sign_down) + logdet_down + jnp.log(sign_up) + logdet_up

        log_psi = jastrow_term + slater_term
        log_psi = log_psi[0] if flag == 1 else log_psi
        return log_psi

