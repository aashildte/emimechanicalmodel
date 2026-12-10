"""

Åshild Telle / UW / 2024

Material model; the Holzapfel-Odgen model adapted to the EMI framework
including intracellular substructures (sarcomere, z-lines, connections, cytoskeleton).

"""

import numpy as np
import dolfin as df

try:
    import ufl
except ModuleNotFoundError:
    import ufl_legacy as ufl

def assign_discrete_values(function, subdomain_map, subdomain_value_min, subdomain_value_max):
    """

    Assigns function values to a function based on a subdomain map;
    usually just element by element in a DG-0 function.

    Here assuming all subunits have idts in a 1000-range

    Args:
        function (df.Function): function to be changed
        subdomain_map (df.MeshFunction): subdomain division,
            extracellular space expected to have value 0,
            intracellular space expected to have values >= 1
        value_i: to be assigned to omega_i
        value_e: to be assigned to omega_e

    """
    mask = np.logical_and(subdomain_map >= subdomain_value_min, subdomain_map <= subdomain_value_max)
    local = function.vector().get_local().copy()
    local[:] = 0
    local[mask] = 1
    function.vector().set_local(local)
    function.vector().apply("insert")



class SarcomereHolzapfelMaterial:
    """

    Adaption of Holzapfel material model to the EMI framework; simply let all material parameters
    be discrete functions, assigned to be zero for anisotropic terms.

    Strain energy terms:
      - isotropic term (all subdomains)
      - fiber direction term: sarcomeres (only when stretched), cytoskeleton and connections (always)
      - transverse direction term: Z-lines and connections (always)

    Args:
        U - function space for discrete function; DG-0 is a good choice
        subdomain_map - mapping from volume array to U; for DG-0 this is trivial
        a and b values - material properties

    """

    def __init__(
        self,
        U,
        subdomain_map,
        subdomains,
        sarcomere_scaling,
        a_i_sarcomeres=df.Constant(5.0),
        a_if_sarcomeres=df.Constant(5.0),
        a_i_zlines=df.Constant(375.0),
        a_i_cytoskeleton=df.Constant(1.0),
        a_if_cytoskeleton=df.Constant(5.0),
        a_i_connections=df.Constant(5.0),
        a_i_nucleus=df.Constant(10.0),
        a_e=df.Constant(1.0),
        a_t_connections=df.Constant(100.0),
        a_t_zlines=df.Constant(100.0),
        b=df.Constant(15.0),
        b_f=df.Constant(15.0),
        b_t=df.Constant(15.0),
    ):
        self.subdomain_map = subdomain_map
        self.subdomains = subdomains
        self.dim = U.mesh().topology().dim()
        
        assert isinstance(subdomain_map, np.ndarray)
        # assign material paramters via characteristic functions
        xi_ECM = df.Function(U)
        xi_sarcomeres = df.Function(U)
        xi_zlines = df.Function(U)
        xi_cytoskeleton = df.Function(U)
        xi_connections = df.Function(U)
        xi_nucleus = df.Function(U)
        
        assign_discrete_values(xi_ECM, subdomain_map, 0, 0)
        assign_discrete_values(xi_sarcomeres, subdomain_map, 1, 1999)
        assign_discrete_values(xi_zlines, subdomain_map, 2000, 2000) 
        assign_discrete_values(xi_cytoskeleton, subdomain_map, 3000, 3000)
        assign_discrete_values(xi_connections, subdomain_map, 4000, 4001)
        assign_discrete_values(xi_nucleus, subdomain_map, 5000, 5003) 

        total = xi_sarcomeres.vector()[:] + xi_zlines.vector()[:] + xi_cytoskeleton.vector()[:] + xi_connections.vector()[:] + xi_nucleus.vector()[:] + xi_ECM.vector()[:]          
        subdomains = list(set(subdomain_map))
        subdomains.sort()
        print("subdomains: ", subdomains)
        assert sum(total) == len(total), "Error: A part of the domain is not assigned material properties."
        
        # isotropic term
        a = (
            a_i_sarcomeres    * sarcomere_scaling
          + a_i_zlines        * xi_zlines
          + a_i_cytoskeleton  * xi_cytoskeleton
          + a_i_connections   * xi_connections
          + a_i_nucleus       * xi_nucleus
          + a_e               * xi_ECM
        )

        a_f_cond = a_if_sarcomeres * sarcomere_scaling

        a_f_always = (
            a_if_cytoskeleton * xi_cytoskeleton
          + a_if_cytoskeleton * xi_connections
        )

        a_trans = a_t_zlines * xi_zlines + a_t_connections * xi_connections

        self.a, self.b, self.b_f = a, b, b_f
        self.a_f_cond, self.a_f_always = a_f_cond, a_f_always
        self.a_t, self.b_t = a_trans, b_t

    
    def get_strain_energy_term(self, F, e1=df.as_vector([1.0, 0.0, 0.0])):

        a, b, b_f = self.a, self.b, self.b_f
        a_f_cond, a_f_always = self.a_f_cond, self.a_f_always
        a_t, b_t = self.a_t, self.b_t

        dim = 3          # for F a 3x3 tensor
        J = df.det(F)
        C = F.T * F
        J_iso = J**(-2.0/dim)
        C_iso = J_iso * C

        # unit fiber direction, and the transverse direction exactly 90 degrees from it
        e1 = e1 / df.sqrt(df.inner(e1, e1))
        e2 = df.as_vector([-e1[1], e1[0], 0.0])

        IIFx = df.tr(C_iso)
        I4f = df.inner(C_iso * e1, e1)
        I4t = df.inner(C_iso * e2, e2)

        cond = lambda x: ufl.conditional(x > 0, x, 0)

        # isotropic term
        W_hat = a / (2 * b) * (df.exp(b * (IIFx - dim)) - 1)
        # fiber direction: sarcomeres, only when stretched
        W_f_sarcomeres = a_f_cond / (2 * b_f) * (df.exp(b_f * cond(I4f - 1) ** 2) - 1)
        # fiber direction: cytoskeleton and connections, always
        W_f_other = a_f_always / (2 * b_f) * (df.exp(b_f * (I4f - 1) ** 2) - 1)
        # transverse direction: Z-lines and connections, always
        W_t = a_t / (2 * b_t) * (df.exp(b_t * (I4t - 1) ** 2) - 1)

        return W_hat + W_f_sarcomeres + W_f_other + W_t
