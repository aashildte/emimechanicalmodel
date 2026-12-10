"""

Åshild Telle / University of Washington / 2024

"""

import dolfin as df
from mpi4py import MPI
import numpy as np
from scipy.spatial import cKDTree

from emimechanicalmodel.cardiac_model import CardiacModel
from emimechanicalmodel.sarcomere_holzapfel_material import SarcomereHolzapfelMaterial
from emimechanicalmodel.sarcomere_holzapfel_material import assign_discrete_values
from emimechanicalmodel.compressibility import IncompressibleMaterial, SarcomereNearlyIncompressibleMaterial
from emimechanicalmodel.proj_fun import ProjectionFunction
from emimechanicalmodel.emi_holzapfelmaterial import EMIHolzapfelMaterial


class SarcomereModel(CardiacModel):
    """

    Module for our EMI model extended with sarcomere structure.

    Note: One of fix_x_bnd, fix_y_bnd and fix_middle must be true.
    No more than one of these can be true.

    Args:
        mesh (df.Mesh): Domain to be used
        experiment (str): Which experiment - "contraction", "stretch_ff", "shear_fs", ...
        material_properties: parameters to underlying material model,
            default empty dictionary which means default values will be used
        verbose (int): Set to 0 (no verbose output; default), 1 (some),
            or 2 (quite a bit)
    """

    def __init__(
        self,
        mesh,
        volumes,
        experiment,
        sarcomere_angles=None,
        nucleus_angles=None,
        material_model="holzapfel",
        material_parameters={},
        active_model="active_strain",
        compressibility_model="incompressible",
        compressibility_parameters={},
        verbose=0,
        robin_bcs_value=0,
        fraction_sarcomeres_disabled=0.0,
        isometric=False,
    ):
        # mesh properties, subdomains
        self.verbose = verbose
        self.volumes = volumes
        
        U = df.FunctionSpace(mesh, "DG", 0)
        
        self.set_subdomains(volumes)
        self.set_sarcomere_scaling(U)
        self.sarcomere_angles = sarcomere_angles
        self.nucleus_angles = nucleus_angles
        
        subdomain_map = volumes.array()  # only works for DG-0
        mat_model = SarcomereHolzapfelMaterial(U, subdomain_map, self.subdomains, self.sarcomere_scaling, **material_parameters)

        if compressibility_model=="incompressible":
            comp_model = IncompressibleMaterial()
        elif compressibility_model=="nearly_incompressible":
            comp_model = SarcomereNearlyIncompressibleMaterial(U, subdomain_map, **compressibility_parameters)
        else:
            print("Error: Unknown material model; please specify as 'incompressible' or 'nearly_incompressible'.")

        self.fraction_sarcomeres_disabled = fraction_sarcomeres_disabled

        self.U, self.subdomain_map, self.mat_model, self.comp_model = \
                U, subdomain_map, mat_model, comp_model
        
        super().__init__(
            mesh,
            experiment,
            active_model,
            compressibility_model,
            verbose,
            robin_bcs_value,
            isometric,
        )

    def _compute_sarcomere_angles(self):
        sarcomere_angles = self.sarcomere_angles
        nucleus_angles = self.nucleus_angles
        mesh = self.mesh
        cell_domains = self.volumes

        Q = df.FunctionSpace(mesh, "DG", 0)
        angle_fn = df.Function(Q, name="Angle distribution (radians)")

        dofmap = Q.dofmap()
        angle_array = angle_fn.vector().get_local()
        
        for cell in df.cells(mesh):
            cell_idx = cell.index()
            dof = dofmap.cell_dofs(cell_idx)[0]
            subdomain_id = cell_domains[cell_idx]
            
            if subdomain_id < 2000:
                angle_array[dof] = sarcomere_angles[subdomain_id - 1]
            else:
                angle_array[dof] = 0.0

            if subdomain_id == 4001:
                angle_array[dof] = nucleus_angles[0]
            elif subdomain_id == 4002:
                angle_array[dof] = nucleus_angles[1]

        angle_fn.vector().set_local(angle_array)
        angle_fn.vector().apply("insert")

        return angle_fn

    def _set_direction_vectors(self):
        if self.sarcomere_angles is None:
            if self.dim == 2:
                self.fiber_dir, self.sheet_dir = df.as_vector([1., 0.]), df.as_vector([0., 1.])
            else:
                self.fiber_dir, self.sheet_dir = df.as_vector([1., 0., 0.]), df.as_vector([0., 1., 0.])
            return

        angle_fn = self._compute_sarcomere_angles()
        dofmap_Q = angle_fn.function_space().dofmap()
        angle_array = angle_fn.vector().get_local()

        V = df.VectorFunctionSpace(self.mesh, "DG", 0)
        dofmap_V = V.dofmap()
        cells = list(df.cells(self.mesh))
        ids = [c.index() for c in cells]

        mid_x = np.array([c.midpoint().x() for c in cells])                  # position along the row
        is_sarc = np.array([1 <= self.volumes[i] < 2000 for i in ids])
        theta = angle_array[[dofmap_Q.cell_dofs(i)[0] for i in ids]]         # exact angle in sarcomeres

        # sarcomere positions and angles from all processes, sorted by position
        comm = self.mesh.mpi_comm()
        x_ref = np.concatenate(comm.allgather(mid_x[is_sarc]))
        a_ref = np.concatenate(comm.allgather(theta[is_sarc]))
        order = np.argsort(x_ref)
        x_ref, a_ref = x_ref[order], a_ref[order]

        # all other elements take the angle of the closest sarcomere column
        j = np.clip(np.searchsorted(x_ref, mid_x), 1, len(x_ref) - 1)
        nearest = np.where(np.abs(mid_x - x_ref[j - 1]) <= np.abs(x_ref[j] - mid_x), a_ref[j - 1], a_ref[j])
        theta = np.where(is_sarc, theta, nearest)

        fiber_dir = df.Function(V, name="Fiber direction")
        sheet_dir = df.Function(V, name="Sheet direction")
        dofs = np.array([dofmap_V.cell_dofs(i) for i in ids])
        fiber, sheet = fiber_dir.vector().get_local(), sheet_dir.vector().get_local()
        fiber[dofs[:, 0]], fiber[dofs[:, 1]] = np.cos(theta), np.sin(theta)
        sheet[dofs[:, 0]], sheet[dofs[:, 1]] = -np.sin(theta), np.cos(theta)    # 90 degrees from the fiber
        for fn_, arr in ((fiber_dir, fiber), (sheet_dir, sheet)):
            fn_.vector().set_local(arr)
            fn_.vector().apply("insert")

        self.fiber_dir, self.sheet_dir = fiber_dir, sheet_dir
        print("fiber direction set")

        with df.XDMFFile(self.mesh.mpi_comm(), "fiber_direction2.xdmf") as xdmf_fiber:
            xdmf_fiber.write(fiber_dir)
        with df.XDMFFile(self.mesh.mpi_comm(), "sheet_direction2.xdmf") as xdmf_sheet:
            xdmf_sheet.write(sheet_dir)


    def set_subdomains(self, volumes):
        mesh = volumes.mesh()
        mpi_comm = MPI.COMM_WORLD
        rank = mpi_comm.Get_rank()

        # Original subdomain labels (local array)
        local_subdomains = volumes.array()

        # New MeshFunction with remapped labels
        new_subdomains = df.MeshFunction(
            "size_t", mesh, mesh.topology().dim()
        )
        new_subdomains.set_all(0)  # default background

        # Iterate over cells and remap
        for cell in df.cells(mesh):
            old_id = volumes[cell]
            
            if 1 <= old_id < 2000:
                new_subdomains[cell] = 1  # sarcomere
            elif old_id == 2000:
                new_subdomains[cell] = 2  # cytoskeleton
            elif old_id == 3000:
                new_subdomains[cell] = 3  # cytoskeleton
            elif old_id == 4000:
                new_subdomains[cell] = 4  # connection
            elif old_id >= 5000:
                new_subdomains[cell] = 5  # nucleus 
            """

            if 1 <= old_id < 1000:
                new_subdomains[cell] = 1  # sarcomere
            elif 1000 <= old_id < 2000:
                new_subdomains[cell] = 2  # z-line
            elif 2000 <= old_id < 3000:
                new_subdomains[cell] = 3  # cytoskeleton
            elif old_id==3000:
                new_subdomains[cell] = 4  # cytoskeleton
            elif old_id==3001:
                new_subdomains[cell] = 5  # connection
            elif old_id == 5000:
                new_subdomains[cell] = 6  # nucleus/substrate
            """
        # Store results
        
        self.local_subdomains = local_subdomains
        self.subdomains = new_subdomains

        self.dx = df.Measure("dx", domain=mesh, subdomain_data=self.subdomains)

    def set_sarcomere_scaling(self, U):
        comm = U.mesh().mpi_comm()
        rank = comm.Get_rank()
        
        sarcomere_scaling = df.Function(U)
        sarcomere_scaling_values = sarcomere_scaling.vector().get_local()

        cell_to_subdomain = self.volumes.array()
        cell_map = U.dofmap().entity_dofs(U.mesh(), U.mesh().topology().dim())
        
        cell_to_dof = [U.dofmap().cell_dofs(i)[0] for i in range(U.mesh().num_cells())]


        for cell in df.cells(U.mesh()):
            cell_index = cell.index()
            subdomain_id = cell_to_subdomain[cell_index]
            np.random.seed(subdomain_id)
            if 1 <= subdomain_id < 2000: # and np.random.uniform(0, 1) <= (1.0 - self.fraction_sarcomeres_disabled):
                scaling_value = np.random.normal(loc=1.0, scale=0.1)
            else:
                scaling_value = 0.0
            #scaling_value = 1.0

            # Assign to DG0 function
            dof = cell_map[cell_index]
            sarcomere_scaling_values[dof] = scaling_value

        sarcomere_scaling.vector().set_local(sarcomere_scaling_values)
        sarcomere_scaling.vector().apply("insert")

        self.sarcomere_scaling = sarcomere_scaling


    def _define_active_fn(self):
        """
        Defines an active strain/stress function for active contraction.
        """

        self.active_fn = df.Function(self.U, name="Active tension")
        self.active_fn.vector().zero()


    def update_active_fn(self, value_map):
        """
        Updates the active strain/stress function by scaling the stored sarcomere field.

        Args:
            value (float): Scalar multiplier for sarcomere activity.
        """
        
        #self.active_fn = df.Constant(0)

        self.active_fn.vector().zero()
        self.active_fn.vector().axpy(value_map, self.sarcomere_scaling.vector())
        self.active_fn.vector().apply("insert")

    def _define_projections(self):
        """

        Defines projection objects which tracks different variables of
        interest as CG functions, defined as scalars, vectors, or tensors.

        If project is set to true in the solve call, these will be updated,
        and (for efficiency) not otherwise.

        """

        mesh = self.mesh

        # define function spaces

        U_DG = df.FunctionSpace(mesh, "DG", 2)
        V_DG = df.VectorFunctionSpace(mesh, "DG", 2)
        T_DG = df.TensorFunctionSpace(mesh, "DG", 2)

        p_DG = df.Function(U_DG, name="Hydrostatic pressure (kPa))")
        Ta_DG = df.Function(U_DG, name="Active tension (kPa)")
        u_DG = df.Function(V_DG, name="Displacement (µm)")
        E_DG = df.Function(T_DG, name="Strain")
        sigma_DG = df.Function(T_DG, name="Cauchy stress (kPa)")
        P_DG = df.Function(T_DG, name="Piola-Kirchhoff stress (kPa)")
        
        lambda_F_DG = df.Function(U_DG, name="Lambda F (-)")
        lambda_S_DG = df.Function(U_DG, name="Lambda S (-)")
        lambda_FS_DG = df.Function(U_DG, name="Lambda FS (-)")

        p_proj = ProjectionFunction(self.p, p_DG)
        Ta_proj = ProjectionFunction(self.active_fn, Ta_DG)
        u_proj = ProjectionFunction(self.u, u_DG)
        E_proj = ProjectionFunction(self.E, E_DG)
        sigma_proj = ProjectionFunction(self.sigma, sigma_DG)
        P_proj = ProjectionFunction(self.P, P_DG)

        lambda_F_proj = ProjectionFunction(self.fiber_shortening, lambda_F_DG)
        lambda_S_proj = ProjectionFunction(self.sheet_shortening, lambda_S_DG)
        lambda_FS_proj = ProjectionFunction(self.shear_angle_fs, lambda_FS_DG)

        self.u_DG = u_DG
        self.p_DG = p_DG
        self.Ta_DG = Ta_DG
        self.E_DG = E_DG
        self.sigma_DG = sigma_DG
        self.PiolaKirchhoff_DG = P_DG


        self.tracked_variables = [u_DG, p_DG, Ta_DG, E_DG, sigma_DG, P_DG, lambda_F_DG, lambda_S_DG, lambda_FS_DG]
        self.projections = [u_proj, p_proj, Ta_proj, E_proj, sigma_proj, P_proj, lambda_F_proj, lambda_S_proj, lambda_FS_proj]


