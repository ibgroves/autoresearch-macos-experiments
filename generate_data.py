import os
import time
import numpy as np
import matplotlib.pyplot as plt
from dolfin import *

class TuringPattern(NonlinearProblem):
    def __init__(self, a, L):
        NonlinearProblem.__init__(self)
        self.L = L
        self.a = a
    def F(self,b, x):
        assemble(self.L, tensor=b)
    def J(self, A, x):
        assemble(self.a, tensor=A)

def f(u1, u2, a, b, gamma, d):
    return Constant(gamma)*(Constant(a) - u1 + u1*u1*u2)

def g(u1, u2, a, b, gamma, d):
    return Constant(gamma)*(Constant(b) - u1*u1*u2)

def simulate_schnackenberg_system(T, dt, tol, a, b, gamma, d):
    # Finite element mesh
    mesh = UnitIntervalMesh(100)

    # Finite element function space
    P1 = FiniteElement('P', interval, 1)
    element = MixedElement([P1, P1])
    V = FunctionSpace(mesh, element)

    # Define trial and test functions
    du = TrialFunction(V)
    (v1, v2) = TestFunctions(V)

    # Define functions
    u = Function(V)
    u_old = Function(V)

    # Split mixed functions
    (u1, u2) = split(u)
    (u1_old, u2_old) = split(u_old)

    # Initial conditions
    class IC(UserExpression):
        def eval(self, values, x):
            values[0] = 0.5*(a + b)*np.random.random() + 0.1
            values[1] = 0.5*(b/((a+b)**2))*np.random.random() + 0.1
        def value_shape(self):
            return(2,)

    u_init = IC(element = V.ufl_element())
    u.interpolate(u_init)
    u_old.interpolate(u_init)

    L0 = (u1 - u1_old)*v1*dx + dt*inner(grad(u1), grad(v1))*dx - dt*f(u1, u2,a, b, gamma, d)*v1*dx
    L1 = (u2 - u2_old)*v2*dx + dt*Constant(d)*inner(grad(u2), grad(v2))*dx - dt*g(u1, u2, a, b, gamma, d)*v2*dx
    L = L0 + L1
    a_form = derivative(L, u, du)

    # Create nonlinear problem and Newton solver
    problem = TuringPattern(a_form, L)
    solver = NewtonSolver()

    # Set Newton solver parameters for better convergence
    solver.parameters["maximum_iterations"] = 50
    solver.parameters["relative_tolerance"] = 1e-6
    solver.parameters["absolute_tolerance"] = 1e-7
    solver.parameters["relaxation_parameter"] = 0.8

    # Time-stepping with adaptive timestep
    t = 0
    current_dt = dt/10  # Start with smaller timestep
    max_dt = dt  # Maximum allowed timestep

    while t < T + DOLFIN_EPS:
        try:
            u_old.vector()[:] = u.vector()
            solver.solve(problem, u.vector())

            # Check if the solution has reached a steady state
            change = sqrt(assemble((u_old - u)**2*dx))
            if change < tol:
                print("Solution reached steady state at time", t)
                break

            # Gradually increase timestep if successful
            current_dt = min(1.1*current_dt, max_dt)
            t += current_dt

        except RuntimeError:
            # If solver fails, reduce timestep and try again
            print(f"Solver failed at t={t}, reducing timestep")
            current_dt *= 0.5
            u.vector()[:] = u_old.vector()
            if current_dt < dt/100:
                raise RuntimeError("Timestep became too small")

    # Return solutions instead of saving right away
    x_coords = mesh.coordinates()
    u1_nodal_values = u.split(True)[0].vector().get_local()
    u2_nodal_values = u.split(True)[1].vector().get_local()

    return x_coords, u1_nodal_values, u2_nodal_values

def is_turing_pattern(u1, u2, var_threshold=1e-4):
    """Check if the solution is spatially non-uniform."""
    var_u1 = np.var(u1)
    var_u2 = np.var(u2)
    return var_u1 > var_threshold and var_u2 > var_threshold

if __name__ == "__main__":
    t0 = time.time()
    
    # Base parameters that produced the 0.09 target baseline
    T_base = 100
    dt_base = 0.01
    tol_base = 1e-3
    
    # We want 150 valid Turing patterns
    target_count = 150
    valid_patterns = []
    
    os.makedirs('data', exist_ok=True)
    print(f"Hunting for {target_count} spatially non-uniform Schnakenberg solutions...")
    
    attempts = 0
    while len(valid_patterns) < target_count:
        attempts += 1
        
        # Randomize parameters (keeping them constrained to a reasonable neighborhood of knowing working values)
        # a is typically around 0.1-0.3, b around 0.8-1.5, gamma 500-1500, d 20-60
        a = np.random.uniform(0.1, 0.3)
        b = np.random.uniform(0.8, 1.5)
        gamma = np.random.uniform(500, 1500)
        d = np.random.uniform(20, 60)
        
        print(f"\nAttempt {attempts} | Found {len(valid_patterns)}/{target_count} | Try: a={a:.3f}, b={b:.3f}, gamma={gamma:.1f}, d={d:.1f}")
        
        try:
            x, u1, u2 = simulate_schnackenberg_system(T_base, dt_base, tol_base, a, b, gamma, d)
            
            if is_turing_pattern(u1, u2):
                print(f"SUCCESS: Pattern is spatially non-uniform (var_u1={np.var(u1):.5f})")
                
                # Bundle the result
                valid_patterns.append({
                    'x': x,
                    'u1': u1,
                    'u2': u2,
                    'params': {'a': a, 'b': b, 'gamma': gamma, 'd': d}
                })
            else:
                print(f"REJECTED: Spatially uniform (var_u1={np.var(u1):.5f})")
                
        except RuntimeError as e:
            print(f"REJECTED: Solver failed to converge ({e})")
            
    # Save the bundle
    np.savez('data/schnakenberg_turing_dataset.npz', 
             dataset=valid_patterns)
             
    print(f"\nFinished! Generated {target_count} patterns in {attempts} attempts.")
    print(f"Total time: {int(time.time() - t0)} seconds.")
    print(f"Saved bundle to data/schnakenberg_turing_dataset.npz")
