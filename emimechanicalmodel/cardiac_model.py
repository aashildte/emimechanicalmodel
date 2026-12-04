"""

Åshild Telle / University of Washington, Simula Research Laboratory / 2022–2023

This is the main implementation; all continuum mechanics is defined through this code.
We employ an active strain formulation, through an active function, and  express the
stress-strain relationship through a strain energy function. These both need to be
specified in classes implementing CardiacModel through heritage.

"""

from abc import ABC, abstractmethod
import dolfin as df
import numpy as np
from mpi4py import MPI

from emimechanicalmodel.deformation_experiments import (
    Contraction,
    StretchFF,
    StretchSS,
    StretchNN,
    ShearNS,
    ShearNF,
    ShearFN,
    ShearFS,
    ShearSF,
    ShearSN,
)

from emimechanicalmodel.nonlinear_problem import NewtonSolver, NonlinearProblem


class CardiacModel(ABC):
    def __init__(
        self,
        mesh,
        experiment,
        active_model,
        compressibility_model,
        verbose=0,
        robin_bcs_value=0,
        isometric=False,
    ):
        """

        Module for modeling cardiac tissue in general; meant as an abstract
        module inherited by TissueModel and EMIModel respectively.

        Args:
            mesh (df.Mesh): Domain to be used
            experiment (str): Which experiment - "contraction", "stretch_ff, "strain_fs", ...
            active_model (str): Active model - "active_stress" or "active_strain"
            compressibility_model (str): Compressibility model - "incompressible" or "nearly_incompressible"
            verbose (int): Set to 0 (no verbose output; default), 1 (some),
                or 2 (quite a bit)

        """

        self.mesh = mesh
        self.dim = mesh.topology().dim()
        self.verbose = verbose
        self.active_model = active_model
        self.compressibility_model = compressibility_model
        self.experiment_str = experiment
        self.robin_bcs_value = robin_bcs_value
        self.isometric = isometric

        self._set_direction_vectors()
        self._set_cartesian_vectors()

        # define variational form
        self._define_state_space()
        self._define_state_functions()
        self._define_active_fn()
        self._set_fenics_parameters()

        # boundary conditions

        exp_dict = {
            "contraction": Contraction,
            "stretch_ff": StretchFF,
            "stretch_ss": StretchSS,
            "stretch_nn": StretchNN,
            "shear_ns": ShearNS,
            "shear_nf": ShearNF,
            "shear_fn": ShearFN,
            "shear_fs": ShearFS,
            "shear_sf": ShearSF,
            "shear_sn": ShearSN,
        }
        self.deformation = exp_dict[experiment](mesh, self.V_CG)


        self.ds = self.deformation.ds
        self._define_external_load()

        self._define_kinematic_variables()

        if experiment=="contraction" and isometric:
            self.deformation.set_isometric_bcs()
        self.bcs = self.deformation.bcs

        # define solver and initiate tracked variables
        self._define_solver(verbose)
        self._define_projections()
        self._initialize_vertex_indices()
        self.initialize_sarcomere_side_vertices()
    
    def _set_cartesian_vectors(self):
        dim = self.dim

        # set directions, assuming alignment with the Cartesian axes
        if dim == 3:
            self.xdir = df.as_vector([1, 0, 0])
            self.ydir = df.as_vector([0, 1, 0])
            self.zdir = df.as_vector([0, 0, 1])

        elif dim == 2:
            self.xdir = df.as_vector([1, 0])
            self.ydir = df.as_vector([0, 1])
        else:
            raise NotImplementedError

    def _set_direction_vectors(self):
        dim = self.dim

        # set directions, assuming alignment with the Cartesian axes
        if dim == 3:
            self.fiber_dir = df.as_vector([1, 0, 0])
            self.sheet_dir = df.as_vector([0, 1, 0])
            self.normal_dir = df.as_vector([0, 0, 1])

        elif dim == 2:
            self.fiber_dir = df.as_vector([1, 0])
            self.sheet_dir = df.as_vector([0, 1])
        else:
            raise NotImplementedError

    def _define_solver(self, verbose):
        """

        Defines the problem (initiates the matrices) to be used
        for solving our mechanical problem.

        Args:
            verbose - 0, 1, 2; how much information to pront

        """

        J = df.fem.formmanipulations.derivative(self.weak_form, self.state)
        self.problem = NonlinearProblem(J, self.weak_form, self.bcs)
        self._solver = NewtonSolver(self.mesh, verbose=verbose)

    def _set_fenics_parameters(self):
        """

        Default parameters for form compiler + solver

        """

        df.parameters["form_compiler"]["cpp_optimize"] = True
        df.parameters["form_compiler"]["representation"] = "uflacs"
        df.parameters["form_compiler"]["quadrature_degree"] = 4
        df.parameters["ghost_mode"] = 'shared_facet'

    def _define_state_space(self):
        """

        Defines function spaces for test and trial functions.
        This function needs to be called before defining boundary
        conditions and weak form.

        Args:
            experiment (str): what kind of experiment to be performed
                (if this is "contraction" we create a subspace for avoiding
                rigid motion using Lagrangian multipliers)

        """

        mesh = self.mesh

        P1 = df.FiniteElement("Lagrange", mesh.ufl_cell(), 1)
        P2 = df.VectorElement("Lagrange", mesh.ufl_cell(), 2)

        if self.dim == 3:
            P3 = df.VectorElement("Real", mesh.ufl_cell(), 0, 6)
        else:
            P3 = df.VectorElement("Real", mesh.ufl_cell(), 0, 3)

        mixed_elements = [P2]

        if self.compressibility_model == "incompressible":
            mixed_elements += [P1]

        if self.experiment_str == "contraction":
            mixed_elements += [P3]

        state_space = df.FunctionSpace(mesh, df.MixedElement(mixed_elements))
        
        self.V_CG = state_space.extract_sub_space([0])
        self.state_space = state_space

        if self.verbose:
            dofs = len(state_space.dofmap().dofs())
            print("Degrees of freedom: ", dofs, flush=True)

    def _define_state_functions(self):
        """

        Defines function spaces for test and trial functions.
        This function needs to be called before defining boundary
        conditions and weak form.

        Args:
            experiment (str): what kind of experiment to be performed
                (if this is "contraction" we create a subspace for avoiding
                rigid motion using Lagrangian multipliers)

        """

        state_space = self.state_space

        state = df.Function(state_space, name="state")
        test_state = df.TestFunction(state_space)

        u = p = r = v = q = s = df.Constant(0)

        if self.compressibility_model == "incompressible":
            if self.experiment_str == "contraction":
                u, p, r = df.split(state)
                v, q, s = df.split(test_state)
            else:
                u, p = df.split(state)
                v, q = df.split(test_state)
            self.p = p
        else:
            if self.experiment_str == "contraction":
                u, r = df.split(state)
                v, _ = df.split(test_state)
            else:
                u = state
                v = test_state

        self.state = state
        self.test_state = test_state

        self.u, self.p, self.r, self.v, self.q, self.s = u, p, r, v, q, s

        self.state_functions = [u, p, r]
        self.test_state_functions = [v, q, s]
    
    def _define_external_load(self):
        """

        Defines functions for external load, which later might be updated
        in order to apply a force in a given direction.

        Functions are ordered in a dictionary with wall idts as key values.

        """

        self.Gext = {}

        for idt in [1, 2, 3, 4]:
            self.Gext[idt] = df.Constant(0)

        if self.dim == 3:
            self.Gext[5] = df.Constant(0)
            self.Gext[6] = df.Constant(0)


    def update_external_load(self, load_values):
        """

        Args:
            load_values: assumed dictionary with wall indices as key values.

        """

        for wall_idt in load_values.keys():
            load_value = load_values[wall_idt]
            self.Gext[wall_idt].assign(load_value)

    def assign_stretch(self, stretch_value):
        """

        Assigns stretch / shear values to the experiments,
        if applicable for the given deformation mode.

        Args:
            stretch_value (float); relative to the size
            of the domain (0.1 = 10% of length between fixed bcs)

        """

        self.deformation.assign_stretch(stretch_value)

    @abstractmethod
    def _define_active_fn(self):
        """

        Defines an active strain function for active contraction;
        supposed to be updated by update_active_fn step by step.
        This function gives us "gamma" in the active strain approach,
        / T_a in the active stress approach, and will be differently
        defined for tissue and emi models respectively.

        """
        pass

    @abstractmethod
    def update_active_fn(self, value):
        """

        Updates the above active active function.

        Args:
            value (float) – value to be assigned to the active strain function

        """
        pass

    def _calculate_P(self, F):
        """

        Defines the first Piola-Kirchhoff stress tensor:
        ..math::
            \mathbf{P} &=& \mathrm{det} (\mathbf{F_a}) \frac{\partial \psi (\mathbf{F_p})}{\partial \mathbf{F_p}} \mathbf{F_a}^{-T} + J p \mathbf{F}^{-T}

        This is calculated either using an active strain or an active stress
        approach. For all passive deformation modes, these should be equal.

        Args:
            F (ufl form) - deformation tensor
        """

        active_fn, comp_model, active_model, mat_model = (
            self.active_fn,
            self.comp_model,
            self.active_model,
            self.mat_model,
        )

        assert active_model in [
            "active_stress",
            "active_strain",
        ], "Error: Unknown active model, please specify as 'active_stress' or 'active_strain'."


        if self.dim == 2:
            # 3D axisymmetric assumption: Z-axis widens identically to Y-axis
            F33 = F[1, 1]   #df.sqrt(1.0 / F[0, 0])
            
            F_3d = df.as_tensor([[ F[0, 0], F[0, 1], 0],
                              [ F[1, 0], F[1, 1], 0],
                              [ 0,       0,       F33]])
            F = df.variable(F_3d)
            e1 = df.as_vector([self.fiber_dir[0], self.fiber_dir[1], 0.0])
        else:
            e1 = self.fiber_dir

        if active_model == "active_stress":
            J = df.det(F)
            C = pow(J, -2/3) * F.T * F
            I4 = df.inner(C * e1, e1)
            psi_active = active_fn / 2.0 * (I4 - 1)
            psi_passive = mat_model.get_strain_energy_term(F, e1)
            psi_comp = comp_model.get_strain_energy_term(F, self.p)
            psi = psi_active + psi_passive + psi_comp
            P = df.diff(psi, F)
        else:
            a = df.Constant(1) - active_fn
            sqrt_fun = a**(-0.5)
            
            # FIXED: F_a must be 3D to match our 3D-embedded F matrix
            F_a = df.as_tensor(((a, 0, 0),
                                (0, sqrt_fun, 0),
                                (0, 0, sqrt_fun)))
            
            F_e = df.variable(F * df.inv(F_a))
            psi_passive = mat_model.get_strain_energy_term(F_e)
            psi_comp = comp_model.get_strain_energy_term(F_e, self.p)
            psi = psi_passive + psi_comp
            P = df.det(F_a) * df.diff(psi, F_e) * df.inv(F_a.T)

        if self.dim == 2:
            P = df.as_tensor([[P[0, 0], P[0, 1]],
                              [P[1, 0], P[1, 1]]])


        """
        if self.dim == 2:
            J2 = df.det(F)

            #if self.compressibility_model == "nearly_incompressible":
            F33 = 1.0 / J2      # 3D‑like behavior
            #else:
            #    F33 = 1.0           # true 2D area behavior

            F = df.as_tensor([[F[0,0], F[0,1], 0],
                              [F[1,0], F[1,1], 0],
                              [0,        0,    F33]])
            F = df.variable(F)

        
            e1 = df.as_vector([self.fiber_dir[0], self.fiber_dir[1], 0.0])
        else:
            e1 = self.fiber_dir
        
        if active_model == "active_stress":
            
            J = df.det(F)
            #C = pow(J, -float(self.dim) / 3) * F.T * F
            C = pow(J, -2/3) * F.T * F
            I4 = df.inner(C * e1, e1)
        
            psi_active = active_fn / 2.0 * (I4 - 1)
            psi_passive = mat_model.get_strain_energy_term(F, e1)
            psi_comp = comp_model.get_strain_energy_term(F, self.p)

            psi = psi_active + psi_passive + psi_comp
            P = df.diff(psi, F)
        else:

            a = df.Constant(1) - active_fn
            sqrt_fun = a**(-0.5)

            #if self.dim == 3:
            F_a = df.as_tensor(((a, 0, 0),
                               (0, sqrt_fun, 0),
                               (0, 0, sqrt_fun)))
            #else:
            #    F_a = df.as_tensor(((df.Constant(1) - active_fn, 0), (0, sqrt_fun)))
 
            F_e = df.variable(F * df.inv(F_a))

            psi_passive = mat_model.get_strain_energy_term(F_e)
            psi_comp    = comp_model.get_strain_energy_term(F_e, self.p)
            psi = psi_passive + psi_comp

            P = df.det(F_a) * df.diff(psi, F_e) * df.inv(F_a.T)

        if self.dim == 2:
            P = df.as_tensor([[P[0,0], P[0,1]],
                              [P[1,0], P[1,1]]])
        """
        assert P.ufl_shape == df.grad(self.v).ufl_shape

        return P



    @abstractmethod
    def _define_projections(self):
        pass

    def _define_kinematic_variables(self):
        """

        Defines test and trial functions, as well as derived quantities
        and the weak form which we aim to solve.

        """

        u, p, r = self.state_functions
        v, q, _ = self.test_state_functions

        # Kinematics
        d = len(u)
        I = df.Identity(d)  # Identity tensor

        F = df.variable(I + df.grad(u))  # Deformation gradient
        P = self._calculate_P(F)

        C = F.T * F  # the right Cauchy-Green tensor
        E = 0.5 * (C - I)  # the Green-Lagrange strain tensor


        # TODO move to separate function
        x = self.xdir
        lambda_x = df.sqrt(df.dot(x, df.dot(C, x)))
        self.fiber_shortening = lambda_x

        y = self.ydir
        lambda_y = df.sqrt(df.dot(y, df.dot(C, y)))
        self.sheet_shortening = lambda_y

        self.shear_angle_fs = 2.0 * df.dot(x, df.dot(E, y))

        sigma = (1 / df.det(F)) * P * F.T
        N = df.FacetNormal(self.mesh)

        ds = self.deformation.ds
        Gext_sum = 0

        for wall_idt in self.Gext.keys():
            Gext_sum -= self.Gext[wall_idt] * df.inner(v, df.det(F) * df.inv(F) * N) * ds(wall_idt)

        # then define the weak form
        weak_form = self._elasticity_term(P, v) + Gext_sum

        if self.compressibility_model == "incompressible":
            weak_form += self._pressure_term(q, F)

        if self.experiment_str == "contraction":
            state, test_state = self.state, self.test_state
            weak_form += self._remove_rigid_motion_term(u, r, state, test_state)

            if not self.isometric:
                weak_form += self._add_robin_bnd_term()
        
        (self.F, self.E, self.sigma, self.P, self.u, self.weak_form,) = (
            F,
            E,
            sigma,
            P,
            u,
            weak_form,
        )

    def _elasticity_term(self, P, v):
        """

        Defines the part of the weak form which defines an equilibrium of
        stresses.

        Args:
            P (ufl form): Piola-Kirchhoff stress tensor
            v (dolfin function): test function for displacement

        Returns:
            weak form term

        """

        return df.inner(P, df.grad(v)) * df.dx

    def _pressure_term(self, q, F):
        """

        Defines the part of the weak form imposing the incompressibility part.

        Args:
            q (dolfin function): test function for the pressure
            F: deformation tensor

        Returns:
            weak form term

        """
        return q * (df.det(F) - 1) * df.dx

    def _remove_rigid_motion_term(self, u, r, state, test_state):
        """

        Defines the part of the weak form which removes rigid motion,
        i.e. non-uniqueness in translation and rotation.

        Args:
            u (dolfin funciton): displacement function
            r (dolfin function): test function for the space of rigid motion
            state, triplet: all three trial functions
            test_state, triplet: all three test functions

        Returns:
            weak form term

        """

        position = df.SpatialCoordinate(self.mesh)

        if self.dim == 3:
            RM = [
                df.Constant((1, 0, 0)),
                df.Constant((0, 1, 0)),
                df.Constant((0, 0, 1)),
                df.cross(position, df.Constant((1, 0, 0))),
                df.cross(position, df.Constant((0, 1, 0))),
                df.cross(position, df.Constant((0, 0, 1))),
            ]
        else:
            RM = [
                df.Constant((1, 0)),
                df.Constant((0, 1)),
                df.Expression(("-x[1]", "x[0]"), degree=1),
            ]

        Pi = sum(df.dot(u, zi) * r[i] * df.dx for i, zi in enumerate(RM))

        return df.derivative(Pi, state, test_state)

    def _add_robin_bnd_term(self):
        """

        Defines a Robin boundary condition for all sides, to model resistance from surrounding tissue during contraction.

        """
        
        ds = self.ds
        robin_value = df.Constant(self.robin_bcs_value)
        robin_bcs_term = df.inner(robin_value * self.u, self.v) * ds(1) \
                + df.inner(robin_value * self.u, self.v) * ds(2)

        return robin_bcs_term


    def solve(self, project=False):
        """

        The main function to make anything happen; this will solve the
        equation and find appropriate values for u and p solving the
        weak form subject to imposed boundary conditions.

        Typically you would update a given variable, e.g. the active function
        or boundary conditions, then call this function.

        Args:
            project (bool): If True, we update all projection after solving

        """ 

        df.solve(
            self.weak_form == 0,
            self.state,
            self.bcs,
            solver_parameters={
                "newton_solver": {
                    "absolute_tolerance": 1e-5,
                    "maximum_iterations": 30,
                }
            },
            form_compiler_parameters={"optimize": True},
        )

        # save stress and strain to fenics functions
        if project:
            for proj_fun in self.projections:
                proj_fun.project()
        
    def integrate_subdomain(self, fun, subdomain_ids):
        """

        Args:
            fun (ufl form): function f that we want to integrate
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math::
            \int_{\Omega_subdomain_id} f dx

        """

        if isinstance(subdomain_ids, int) or isinstance(subdomain_ids, np.uint64):
            subdomain_ids = [subdomain_ids]

        integral = 0
        for subdomain_id in subdomain_ids:
            integral += df.assemble(fun * self.dx(int(subdomain_id)))        

        return integral

    def calculate_volume(self, subdomain_ids):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math::
            \int_{\Omega_subdomain_id} 1 dx

        """

        return self.integrate_subdomain(1, subdomain_ids)

    def evaluate_subdomain_stress(self, unit_vector, subdomain_ids, absolute_value=False):
        """

        Args:
            unit_vector (dolfin vector): vector e determining the direction to
               evaluate the Cauchy stress in
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math::
            \sum \int_{\Omega_subdomain_id} v \cdot \sigma v dx

        where
            ..math::
            v = \frac{F \cdot e} \frac{|| F \cdot e ||}

        """
        v = self.F * unit_vector
        v /= df.sqrt(df.dot(v, v))
        if absolute_value:
            stress = abs(df.inner(v, self.sigma * v))
        else:
            stress = df.inner(v, self.sigma * v)

        volume = self.calculate_volume(subdomain_ids)
        if volume < 1E-13:
            return self.integrate_subdomain(stress, subdomain_ids)  # or 0?

        return self.integrate_subdomain(stress, subdomain_ids) / volume
    

    def evaluate_normal_load(self):
        """

        Evaluates the load in the normal direction of the direction of deformation,
        i.e., in the direction of the normal of the surface being moved.

        Returns:
            normal load L (float)

        """
        l = self.deformation.evaluate_normal_load(self.F, self.P)
        return l

    def evaluate_shear_load(self):
        """

        Evaluates the load in the shear direction of the direction of deformation,
        i.e., in the direction the surface being moved moves.

        Returns:
            shear load L (float)

        """

        return self.deformation.evaluate_shear_load(self.F, self.P)

    def evaluate_subdomain_stress_fiber_dir(self, subdomain_ids, use_cartesian=True, absolute_value=False):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math:: \overline{\sigma_{ff}}
            (see eq. (17) in the paper)

        """
        if use_cartesian:
            unit_vector = self.xdir
        else:
            unit_vector = self.fiber_dir

        stress = self.evaluate_subdomain_stress(unit_vector, subdomain_ids, absolute_value)
        return stress


    def evaluate_subdomain_stress_sheet_dir(self, subdomain_ids, use_cartesian=True, absolute_value=False):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math:: \overline{\sigma_{ss}}
            (see eq. (17) in the paper)

        """
        
        if use_cartesian:
            unit_vector = self.ydir
        else:
            unit_vector = self.sheet_dir

        return self.evaluate_subdomain_stress(unit_vector, subdomain_ids, absolute_value)

    
    def evaluate_subdomain_stress_fiber_sheet_dir(self, subdomain_ids, use_cartesian=True, absolute_value=False):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math::
            \sum \int_{\Omega_subdomain_id} v \cdot \sigma v dx

        where
            ..math::
            v = \frac{F \cdot e} \frac{|| F \cdot e ||}

        """

        if use_cartesian:
            e1 = self.xdir
            e2 = self.ydir
        else:
            e1 = self.fiber_dir
            e2 = self.sheet_dir

        f = self.F * e1
        f /= df.sqrt(df.dot(f, f))

        s = self.F * e2
        s /= df.sqrt(df.dot(s, s))

        if absolute_value:
            stress = abs(df.inner(f, self.sigma * s))
        else:
            stress = df.inner(f, self.sigma * s)
                
        volume = self.calculate_volume(subdomain_ids)
        if volume < 1E-13:
            return self.integrate_subdomain(stress, subdomain_ids)

        return self.integrate_subdomain(stress, subdomain_ids) / volume



    def evaluate_subdomain_stress_normal_dir(self, subdomain_ids, use_cartesian=True):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math:: \overline{\sigma_{nn}}
            (see eq. (17) in the paper)

        """
        if self.dim == 2:
            return 0

        unit_vector = self.normal_dir # TODO or zdir?
        return self.evaluate_subdomain_stress(unit_vector, subdomain_ids)

    def evaluate_subdomain_strain(self, unit_vector, subdomain_ids):
        """

        Args:
            unit_vector (dolfin vector): vector e determining the direction to
               evaluate the Cauchy stress in
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math::
            \int_{\Omega_subdomain_id} e \cdot E e dx

        (see eq. (16) in the paper)

        """
        strain = df.inner(unit_vector, self.E * unit_vector)
         
        return self.integrate_subdomain(strain, subdomain_ids) / self.calculate_volume(
            subdomain_ids
        )


    def evaluate_subdomain_strain_fiber_dir(self, subdomain_ids, use_cartesian=True):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math:: \overline{E_{fs}}

        """
        if use_cartesian:
            unit_vector = self.xdir
        else:
            unit_vector = self.fiber_dir

        strain = self.evaluate_subdomain_strain(unit_vector, subdomain_ids)

        return strain
    

    def evaluate_subdomain_strain_fiber_sheet_dir(self, subdomain_ids):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math:: \overline{E_{ff}}
            (see eq. (16) in the paper)

        """
        

        strain = df.inner(self.fiber_dir, self.E * self.sheet_dir)
         
        strain_val = self.integrate_subdomain(strain, subdomain_ids) / self.calculate_volume(
            subdomain_ids
        )
        
        return strain_val



    def evaluate_subdomain_strain_sheet_dir(self, subdomain_ids, use_cartesian=True):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math:: \overline{E_{ss}}
            (see eq. (16) in the paper)

        """
        
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        
        if use_cartesian:
            unit_vector = self.ydir
        else:
            unit_vector = self.sheet_dir
        
        strain= self.evaluate_subdomain_strain(unit_vector, subdomain_ids)
        
        return strain

    def evaluate_subdomain_strain_normal_dir(self, subdomain_ids, use_cartesian=True):
        """

        Args:
            subdomain_ids (integer or list of integers): cell idt(s) or/and ECM idt

        Returns:
            ..math:: \overline{E_{nn}}
            (see eq. (16) in the paper)

        """

        if self.dim == 2:
            return 0

        if use_cartesian:
            unit_vector = self.normal_dir
        else:
            unit_vector = self.zdir

        return self.evaluate_subdomain_strain(unit_vector, subdomain_ids)

    
    def evaluate_active_tension(self, subdomain_ids):
    
        f = self.active_fn

        return self.integrate_subdomain(f, subdomain_ids) / self.calculate_volume(
            subdomain_ids
        )



    def evaluate_ds(self, f, wall_idt):
        F = self.F
        normal_vector = df.FacetNormal(self.mesh)
        ds = self.deformation.ds

        area = df.assemble(         # = total length in 2D
            #df.det(F)
            #* df.inner(df.inv(F).T * normal_vector, normal_vector)
            df.Constant(1) * ds(wall_idt)
        )
    
        if area < 1E-14:
            return 0

        return df.assemble(f*ds(wall_idt)) / area


    def evaluate_average_shortening(self, use_cartesian=True):
        """
        
        Taken as average displacement at the "xmax" wall minus the "xmin" wall,
        divided by original domain length.

        """
        if use_cartesian:
            unit_vector = self.xdir
        else:
            unit_vector = self.fiber_dir
        
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        
        
        xcomp = df.inner(self.u, unit_vector)
        disp_min = self.evaluate_ds(xcomp, 1)
        disp_max = self.evaluate_ds(xcomp, 2)

        mpi_comm = self.mesh.mpi_comm()
        coords = self.mesh.coordinates()[:]
        
        xcoords = coords[:, 0]        
        xmin = mpi_comm.allreduce(min(xcoords), op=MPI.MIN)
        xmax = mpi_comm.allreduce(max(xcoords), op=MPI.MAX)
         
        length = xmax - xmin
        
        relative_shortening = (disp_max - disp_min)/length
        
        if self.verbose:
            print("relative shortening: ", relative_shortening*100, "(%)", flush=True)

        return relative_shortening

    def evaluate_lambda(self, subdomain_ids):
             
        l = self.integrate_subdomain(self.fiber_shortening, subdomain_ids) / self.calculate_volume(
            subdomain_ids
        )
        return l

    def evaluate_lambda_T(self, subdomain_ids):
         
        l = self.integrate_subdomain(self.sheet_shortening, subdomain_ids) / self.calculate_volume(
            subdomain_ids
        )
        return l

    def evaluate_shear_angle(self, subdomain_ids):
        l = self.integrate_subdomain(self.shear_angle_fs, subdomain_ids) / self.calculate_volume(subdomain_ids)
        return l

    def _initialize_vertex_indices(self):
        """
        Precompute vertex indices for each subdomain.
        Call this once after mesh and subdomains are loaded.
        """

        self.subdomain_vertices = {}

        mesh = self.mesh
        dim = mesh.geometry().dim()

        # get coordinates once
        coords = mesh.coordinates()
        self.coords = coords

        # volumes: MeshFunction over cells
        for rid in self.volumes.array():  # loop over all subdomain IDs
            self.subdomain_vertices[rid] = []

        # map vertices to subdomain IDs
        for cell in df.cells(mesh):
            cid = int(self.volumes[cell])
            for v in cell.entities(0):
                self.subdomain_vertices[cid].append(v)

        # remove duplicates
        for rid in self.subdomain_vertices:
            self.subdomain_vertices[rid] = np.unique(self.subdomain_vertices[rid])

    def initialize_sarcomere_side_vertices(self):
        """
        Identify left and right boundary vertices for each subdomain region.
        Stores them as self.left_vertices and self.right_vertices.
        """

        coords = self.mesh.coordinates()
        self.left_vertices = {}
        self.right_vertices = {}

        tol = 1e-8  # small numerical tolerance

        for rid, verts in self.subdomain_vertices.items():
            if len(verts) == 0:
                continue

            xvals = coords[verts, 0]
            xmin, xmax = np.min(xvals), np.max(xvals)

            left_verts = [v for v in verts if abs(coords[v, 0] - xmin) < tol]
            right_verts = [v for v in verts if abs(coords[v, 0] - xmax) < tol]

            self.left_vertices[rid] = np.array(left_verts, dtype=int)
            self.right_vertices[rid] = np.array(right_verts, dtype=int)

        print(f"Initialized side vertices for {len(self.subdomain_vertices)} subdomains.")

    def compute_regional_shortening(self):
        """
        Compute relative shortening for all subdomains based on
        average displacement along the fiber direction (x-direction).

        Returns:
            dict: region_id -> relative shortening
        """

        comm = MPI.COMM_WORLD

        # Fiber direction (assumed x)
        f0 = df.Constant([1.0, 0.0])

        # Project x-displacement component to CG1
        V = df.FunctionSpace(self.mesh, "CG", 1)
        xcomp = df.project(df.inner(self.u, f0), V)

        # Extract vertex-wise displacement values
        u_vals_global = xcomp.compute_vertex_values(self.mesh)
        coords = self.mesh.coordinates()

        # Compute global reference shortening
        global_short = self.evaluate_average_shortening()
        print(f"Global shortening for reference: {global_short:.6f}")

        results = {}

        # Iterate over internal subdomains
        for rid, verts in self.subdomain_vertices.items():
            left_vertices = self.left_vertices[rid]
            right_vertices = self.right_vertices[rid]

            if len(left_vertices) == 0 or len(right_vertices) == 0:
                results[rid] = 0.0
                continue

            # Get original x-coordinates
            x_orig = coords[:, 0]
            xmin = np.min(x_orig[verts])
            xmax = np.max(x_orig[verts])

            # Compute current x-positions = original + displacement
            x_left = x_orig[left_vertices] + u_vals_global[left_vertices]
            x_right = x_orig[right_vertices] + u_vals_global[right_vertices]

            # Average left/right surface positions
            avg_left = np.mean(x_left)
            avg_right = np.mean(x_right)

            # Compute sarcomere length change
            L_current = avg_right - avg_left
            L0 = xmax - xmin
            rel_short = (L_current - L0) / L0

            results[rid] = rel_short

            # Optional: sanity check against global shortening
            if abs(rel_short) < 0.5 * abs(global_short):
                print(
                    f"WARNING: Sarcomere {rid} relative shortening much smaller than global!\n"
                    f"avg_left={avg_left:.6e}, avg_right={avg_right:.6e}, "
                    f"L0={L0:.6e}, rel_short={rel_short:.6e}"
                )

            print(f"Sarcomere {rid}: left {len(left_vertices)} vertices, right {len(right_vertices)} vertices")

        return results

