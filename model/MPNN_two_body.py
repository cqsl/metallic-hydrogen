import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from typing import Callable, Union, Tuple, Any
from jax.nn.initializers import lecun_normal, zeros
from mlp import MLP


class MLPFactory:
    def __init__(self, embedding_dim, intermediate_dim, mlp_layers):
        """ To instantiate MLPs.
        Args:
            intermediate_dim: dimension of the hidden layers
            embedding_dim: dimension of the output layer
            mlp_layers: number of hidden layers
        """
        self.embedding_dim = embedding_dim
        self.intermediate_dim = intermediate_dim
        self.mlp_layers = mlp_layers

    def build_mlp(self):
        return MLP(self.embedding_dim, (self.intermediate_dim,) * self.mlp_layers)

class MPNNLayer(nn.Module):
    """ Implement one message passing iteration/layer. Here we assume a complete graph, as seen from the sum over all
    messages M_{ij} (for all j for a fixed i). The messages are calculated with an attention mechanism. """
    mlp_factory: Callable
    attention_dim: int

    @nn.compact
    def __call__(self, yi, Yij, YiI, Iij, IiI, i):
        """
        Args:
            yi (Array): electron (e) vertex states
            Yij (Array): e-e edge states
            YiI (Array): e-p edge states
            Iij (Array): (static) input tensor containing e-e physical information
            IiI (Array): (static) input tensor containing e-p physical information
            i (int): message passing iteration/layer

        Returns:
            yi (Array): updated electron vertex states
            yI (Array): updated proton vertex states
            Yij (Array): updated e-e edge states
            YiI (Array): updated e-p edge states (M,Ne,Np,X)
        """

        Ne = yi.shape[1]  # number of electrons

        def _mlp():
            return self.mlp_factory.build_mlp()

        #################################
        #  Electron-proton edge update  #
        #################################

        ## Compute the attention weights
        qep = self.param(f'query_ep_{i}', lecun_normal(), (YiI.shape[-1], self.attention_dim), np.float64)  # (X,a)
        kep = self.param(f'key_ep_{i}', lecun_normal(), (YiI.shape[-1], self.attention_dim), np.float64)  # (X,a)
        QiI = jnp.dot(YiI, qep)  # (M,Ne,Np,X),(X,a)->(M,Ne,Np,a)
        KiI = jnp.dot(YiI, kep)  # (M,Ne,Np,X),(X,a)->(M,Ne,Np,a)
        WiI = _mlp()(QiI * KiI / jnp.sqrt(self.attention_dim))  # (M,Ne,Np,a),(M,Ne,Np,a)->(M,Ne,Np,e)

        ## Compute e-p messages
        MiI = WiI * _mlp()(YiI)  # (M,Ne,Np,e)

        ## Update e-p edge states
        YiI = jnp.concatenate((IiI, _mlp()(jnp.concatenate((YiI, MiI), axis=-1))), axis=-1)

        ##############################################################
        #  Electron-electron edge update and electron vertex update  #
        ##############################################################

        ## Compute the attention weights
        qee = self.param(f'query_ee_{i}', lecun_normal(), (Yij.shape[-1], self.attention_dim), np.float64)
        kee = self.param(f'key_ee_{i}', lecun_normal(), (Yij.shape[-1], self.attention_dim), np.float64)
        Qij = jnp.dot(Yij, qee)
        Kij = jnp.dot(Yij, kee)
        Wij = _mlp()(jnp.einsum('...ijk,...jlk->...ilk', Qij, Kij) / jnp.sqrt(self.attention_dim))

        ## Compute e-e messages
        Mij = Wij * _mlp()(Yij)

        ## Compute cross species contributions
        Aij = jnp.einsum('...ijk,...pjk->...ipk', _mlp()(YiI), _mlp()(YiI))  # (M,Ne,Np,e),(M,Ne,Np,e)->(M,Ne,Ne,e)

        ## Update e-e edge states
        Yij = jnp.concatenate((Iij, _mlp()(jnp.concatenate((Yij, Mij, Aij), axis=-1))), axis=-1)

        ## Update the vertex states by aggregating (i.e. summing here) the messages coming at each vertex
        CiI = _mlp()(YiI)  # (M, Ne, Np, output_dim)
        yi = _mlp()(jnp.concatenate((yi, jnp.mean(Mij, axis=-2), jnp.mean(CiI, axis=-2)), axis=-1))

        return yi, Yij, YiI


class MPNN(nn.Module):
    n_up: int
    n_down: int
    L: Union[jnp.array, float]
    embedding_dim: int
    intermediate_dim: int
    mlp_layers: int
    attention_dim: int
    n_features: int
    n_interactions: int

    @nn.compact
    def __call__(self, ri, RI):  
        """
        We assume N_e=N_p
        ri: electron coordinates (M,N_e,d)
        RI: proton coordinates (N_p,d) or (M,N_p,d) (if protons are sampled or not)
        """

        M, N, _ = ri.shape
        if RI.ndim == 2:
            RI = RI[None]

        ## Instantiate the network factory to generate the MLPs
        mlp_factory = MLPFactory(self.embedding_dim, self.intermediate_dim, self.mlp_layers)

        ## Initialize 2 hidden variables to be optimized 
        num_embeddings = 3
        embedding_func = nn.Embed(
            num_embeddings=num_embeddings,  
            features=self.n_features,
            dtype=np.float64,
            param_dtype=np.float64,
            embedding_init=lecun_normal(),
        )
        hidden_vars = jnp.tile(embedding_func(jnp.arange(num_embeddings))[None, ...], (M, 1, 1))  # (M,num_embeddings,n_features)

        #####################################
        #  Electron-electron contributions  #
        #####################################  

        ## Compute coordinate differences, periodized coordinate differences and periodized distances
        rij = ri[...,:,None,:] - ri[...,None,:,:]  # (M,N,N,d)
        sin_cos_rij = jnp.concatenate((jnp.sin(2 * jnp.pi / self.L * rij), jnp.cos(2 * jnp.pi / self.L * rij)), axis=-1)
        # numerically more stable to add 1 on the vanishing diagonal entries before taking the norm
        d_sin_rij = jnp.linalg.norm(jnp.sin(jnp.pi / self.L * rij) + jnp.eye(N)[..., None], axis=-1, keepdims=True) 
        d_sin_rij *= (1. - jnp.eye(N)[..., None])  # revert back to 0's on the diagonal

        ## Initialize spin labels and compute si * sj
        si = jnp.hstack((self.n_up * [1], self.n_down * [-1]))
        sisj = jnp.outer(si, si)[..., None]

        ## Initialize vertex states yi with one dynamic (hi0) hidden variable 
        hi0 = jnp.tile(hidden_vars[:, 0, :][:, None, :], (1, N, 1))  # (M,N,n_features)
        yi = hi0  # (M,N,n_features)

        ## Initialize edge states Yij with the physical information (Iij) and one dynamic (Hij0) hidden variable
        Iij = jnp.concatenate((sin_cos_rij, d_sin_rij, jnp.tile(sisj[None, :, :, :], (M, 1, 1, 1))), axis=-1)
        Hij0 = jnp.tile(hidden_vars[:, 1, :][:, None, None, :], (1, N, N, 1))  # (M,N,N,n_features)
        Yij = jnp.concatenate((Iij, Hij0), axis=-1)

        ###################################
        #  Electron-proton contributions  #
        ###################################  

        ## Compute electron-proton coordinate periodized differences and the associated periodized distances
        riI = ri[...,:,None,:] - RI[...,None,:,:]  # (M,Ne,Np,d), Ne=Np 
        # riI = ri[..., None, :] - RI[None, :, :]  # (M,N,N=N_p,d)  # if protons are fixed
        sin_cos_riI = jnp.concatenate((jnp.sin(2 * jnp.pi / self.L * riI), jnp.cos(2 * jnp.pi / self.L * riI)), axis=-1)
        d_sin_riI = jnp.linalg.norm(jnp.sin(jnp.pi / self.L * riI), axis=-1, keepdims=True) 

        ## Initialize edge states YIJ with the physical information (IIJ) and one dynamic (HI0) hidden variable
        IiI = jnp.concatenate((sin_cos_riI, d_sin_riI), axis=-1)
        HiI0 = jnp.tile(hidden_vars[:, 2, :][:, None, None, :], (1, N, N, 1))  # (M,N,N,n_features)
        YiI = jnp.concatenate((IiI, HiI0), axis=-1)


        ## Perform message passing iterations
        for i in range(self.n_interactions):
            layer = MPNNLayer(mlp_factory, self.attention_dim)
            yi, Yij, YiI = layer(yi, Yij, YiI, Iij, IiI, i)
        return yi, Yij, YiI