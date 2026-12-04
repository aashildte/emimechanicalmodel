"""

Åshild Telle / University of Washington / 2024

"""

import dolfin as df
from mpi4py import MPI
import numpy as np

from emimechanicalmodel.cardiac_model import CardiacModel
from emimechanicalmodel.sarcomerematerial import EMIHolzapfelMaterial_with_substructures as MaterialModel
from emimechanicalmodel.sarcomerematerial import assign_discrete_values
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
        mat_model = MaterialModel(U, subdomain_map, self.subdomains, self.sarcomere_scaling, **material_parameters)
        #mat_model = EMIHolzapfelMaterial(U, subdomain_map)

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

        use_spatially_varying_fibers = (self.sarcomere_angles is not None)

        if not use_spatially_varying_fibers:
            if self.dim==2:
                self.fiber_dir = df.as_vector([1., 0.])
                self.sheet_dir = df.as_vector([0., 1.])
            else:
                self.fiber_dir = df.as_vector([1., 0., 0.])
                self.sheet_dir = df.as_vector([0., 1., 0.])
            return

        angle_fn = self._compute_sarcomere_angles()

        V = df.VectorFunctionSpace(self.mesh, "DG", 0)
        fiber_dir = df.Function(V, name="Fiber direction")
        sheet_dir = df.Function(V, name="Sheet direction")

        dofmap_V = V.dofmap()
        angle_array = angle_fn.vector().get_local()

        fiber_vec = fiber_dir.vector()
        sheet_vec = sheet_dir.vector()

        fiber_array = fiber_vec.get_local()
        sheet_array = sheet_vec.get_local()

        for cell in df.cells(self.mesh):
            cell_idx = cell.index()
            cell_dofs = dofmap_V.cell_dofs(cell_idx)

            theta = angle_array[cell_idx]
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            R = np.array([[cos_t, -sin_t],
                          [sin_t,  cos_t]])

            v_fib = R @ np.array([1.0, 0.0])
            v_sheet = R @ np.array([0.0, 1.0])

            fiber_array[cell_dofs[0]] = v_fib[0]
            fiber_array[cell_dofs[1]] = v_fib[1]

            sheet_array[cell_dofs[0]] = v_sheet[0]
            sheet_array[cell_dofs[1]] = v_sheet[1]

        fiber_vec.set_local(fiber_array)
        sheet_vec.set_local(sheet_array)
        fiber_vec.apply("insert")
        sheet_vec.apply("insert")

        self.fiber_dir = fiber_dir
        self.sheet_dir = sheet_dir
        print("fiber direction set")

        with df.XDMFFile(self.mesh.mpi_comm(), "fiber_direction2.xdmf") as xdmf_fiber:
            xdmf_fiber.write(fiber_dir)

        with df.XDMFFile(self.mesh.mpi_comm(), "sheet_direction2.xdmf") as xdmf_sheet:
            xdmf_sheet.write(sheet_dir)

    def _sarcomere_weight(self):
        """DG0 function: 1 in sarcomere cells, 0 elsewhere."""
        Q = df.FunctionSpace(self.mesh, "DG", 0)
        weight = df.Function(Q)
        dofmap = Q.dofmap()
        values = weight.vector().get_local()
        for cell in df.cells(self.mesh):
            idx = cell.index()
            if 1 <= self.volumes[idx] < 2000:
                values[dofmap.cell_dofs(idx)[0]] = 1.0
        weight.vector().set_local(values)
        weight.vector().apply("insert")
        return weight


    def _set_direction_vectors_new(self, smoothing_length=None):
        use_spatially_varying_fibers = (self.sarcomere_angles is not None)

        if not use_spatially_varying_fibers:
            if self.dim == 2:
                self.fiber_dir = df.as_vector([1., 0.])
                self.sheet_dir = df.as_vector([0., 1.])
            else:
                self.fiber_dir = df.as_vector([1., 0., 0.])
                self.sheet_dir = df.as_vector([0., 1., 0.])
            return

        ell = smoothing_length or 5.0 * self.mesh.hmax()    # mesh units (um), placeholder default
        DG0 = df.FunctionSpace(self.mesh, "DG", 0)
        CG1 = df.FunctionSpace(self.mesh, "CG", 1)

        def fn(space, values):
            f = df.Function(space)
            f.vector().set_local(values)
            f.vector().apply("insert")
            return f

        def smooth(values):
            u, v = df.TrialFunction(CG1), df.TestFunction(CG1)
            a = (u * v + ell**2 * df.dot(df.grad(u), df.grad(v))) * df.dx
            sol = df.Function(CG1)
            df.solve(a == fn(DG0, values) * v * df.dx, sol)
            return sol.vector().get_local()

        theta = self._compute_sarcomere_angles().vector().get_local()
        w = self._sarcomere_weight().vector().get_local()

        # sarcomere orientation tensor e(x)e, averaged over sarcomere cells only
        den = np.maximum(smooth(w), 1e-12)
        qxx = smooth(w * np.cos(theta)**2) / den
        qxy = smooth(w * np.cos(theta) * np.sin(theta)) / den
        qyy = smooth(w * np.sin(theta)**2) / den
        th = 0.5 * np.arctan2(2 * qxy, qxx - qyy)

        V = df.VectorFunctionSpace(self.mesh, "CG", 1)
        assign = df.FunctionAssigner(V, [CG1, CG1]).assign
        fiber_dir = df.Function(V, name="Fiber direction")
        sheet_dir = df.Function(V, name="Sheet direction")
        assign(fiber_dir, [fn(CG1, np.cos(th)), fn(CG1, np.sin(th))])
        assign(sheet_dir, [fn(CG1, -np.sin(th)), fn(CG1, np.cos(th))])   # 90 degrees from the fiber

        self.fiber_dir = fiber_dir
        self.sheet_dir = sheet_dir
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


