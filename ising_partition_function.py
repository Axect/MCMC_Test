import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pytensor.graph import Op, Apply
import matplotlib.pyplot as plt
from scipy import integrate


class IsingModel2D:
    """2D Ising model implementation"""

    def __init__(self, size=4, J=1.0, h=0.0):
        """
        Parameters:
        -----------
        size : int
            Lattice size (size x size)
        J : float
            Interaction energy (J > 0: ferromagnetic)
        h : float
            External magnetic field
        """
        self.size = size
        self.N = size * size
        self.J = J
        self.h = h

    def energy(self, spins):
        """
        Calculate system energy
        E = -J * Σ_{<i,j>} s_i * s_j - h * Σ_i s_i
        """
        spins = spins.reshape(self.size, self.size)
        energy = 0.0

        # Nearest-neighbor interaction (periodic boundary conditions)
        for i in range(self.size):
            for j in range(self.size):
                energy -= self.J * spins[i, j] * spins[i, (j+1) % self.size]
                energy -= self.J * spins[i, j] * spins[(i+1) % self.size, j]

        # External magnetic field
        energy -= self.h * np.sum(spins)

        return energy

    def magnetization(self, spins):
        """Calculate magnetization"""
        return np.sum(spins)


class IsingEnergyOp(Op):
    """PyTensor Op for Ising model energy calculation"""

    def __init__(self, ising_model):
        self.ising_model = ising_model

    def make_node(self, spins):
        spins = pt.as_tensor_variable(spins)
        return Apply(self, [spins], [pt.dscalar().type()])

    def perform(self, node, inputs, outputs):
        spins = inputs[0]
        energy = self.ising_model.energy(spins)
        outputs[0][0] = np.array(energy, dtype='float64')


def sample_ising_with_pymc(size=4, J=1.0, beta=0.5, n_samples=5000, n_tune=1000):
    """
    Sample from Boltzmann distribution of Ising model using PyMC

    Parameters:
    -----------
    size : int
        Lattice size
    J : float
        Interaction strength
    beta : float
        Inverse temperature (1/kT)
    n_samples : int
        Number of samples
    n_tune : int
        Number of tuning steps
    """
    ising_model = IsingModel2D(size=size, J=J)
    N = size * size

    print(f"\nPyMC Ising model sampling")
    print(f"Lattice size: {size}x{size}, β = {beta:.4f}, T = {1/beta:.4f}")

    with pm.Model() as model:
        # Initialize each spin as Bernoulli(0.5) then transform to {-1, 1}
        spins_binary = pm.Bernoulli('spins_binary', p=0.5, shape=N)
        spins = pm.Deterministic('spins', 2 * spins_binary - 1)

        # Ising energy calculation
        energy_op = IsingEnergyOp(ising_model)
        energy = energy_op(spins)

        # Store energy in trace to avoid recomputation
        pm.Deterministic('energy', energy)

        # Boltzmann distribution log probability
        potential = pm.Potential('boltzmann', -beta * energy)

        # Use Metropolis sampler
        step = pm.Metropolis()

        # MCMC sampling (single chain with progressbar)
        trace = pm.sample(
            draws=n_samples,
            tune=n_tune,
            step=step,
            chains=1,
            cores=1,
            return_inferencedata=True,
            progressbar=True,
            random_seed=42
        )

    return trace, ising_model


def estimate_partition_function(
    size=4, J=1.0, beta_values=None, n_samples=3000, n_tune=1000
):
    """
    Estimate partition function using thermodynamic integration

    ln(Z(β)) = ln(Z(0)) - ∫_0^β <E(β')> dβ'
    """
    if beta_values is None:
        beta_values = np.linspace(0.0, 1.0, 15)

    N = size * size
    log_Z_0 = N * np.log(2)  # Z = 2^N at β=0

    print("=" * 60)
    print("Partition function calculation using PyMC")
    print("=" * 60)
    print(f"Number of temperatures: {len(beta_values)}")
    print("=" * 60)

    mean_energies = []
    energy_stds = []

    for beta in beta_values:
        # At β=0, spins are random and <E> = 0 for h=0 Ising model
        if beta < 1e-6:
            mean_E = 0.0
            std_E = 0.0
            print(f"β = {beta:.4f}, <E> = {mean_E:.2f} (exact at β=0)")
        else:
            trace, ising_model = sample_ising_with_pymc(
                size=size, J=J, beta=beta,
                n_samples=n_samples, n_tune=n_tune
            )

            # Get energy from trace (no recomputation needed)
            energies = trace.posterior['energy'].values.flatten()

            mean_E = np.mean(energies)
            std_E = np.std(energies)

            print(f"β = {beta:.4f}, <E> = {mean_E:.2f} ± {std_E:.2f}")

        mean_energies.append(mean_E)
        energy_stds.append(std_E)

    # Numerical integration (trapezoidal rule)
    log_Z = log_Z_0 - integrate.trapezoid(mean_energies, beta_values)

    return beta_values, mean_energies, energy_stds, log_Z


def calculate_thermodynamic_properties(
    size=4, J=1.0, temperatures=None, n_samples=3000, n_tune=1000
):
    """
    Calculate thermodynamic properties at various temperatures using PyMC
    """
    if temperatures is None:
        temperatures = np.linspace(1.5, 3.5, 20)

    N = size * size
    ising_model = IsingModel2D(size=size, J=J)

    results = {
        'temperatures': temperatures,
        'mean_energies': [],
        'mean_magnetizations': [],
        'heat_capacities': [],
        'susceptibilities': [],
        'energy_stds': [],
        'magnetization_stds': []
    }

    print("\n" + "=" * 60)
    print("Thermodynamic properties calculation using PyMC")
    print("=" * 60)
    print(f"Number of temperatures: {len(temperatures)}")
    print("=" * 60)

    for T in temperatures:
        beta = 1.0 / T

        trace, _ = sample_ising_with_pymc(
            size=size, J=J, beta=beta,
            n_samples=n_samples, n_tune=n_tune
        )

        # Get energy from trace (no recomputation needed)
        energies = trace.posterior['energy'].values.flatten()

        # Compute magnetization from spins
        spins_samples = trace.posterior['spins'].values.reshape(-1, N)
        magnetizations = np.array([ising_model.magnetization(s) for s in spins_samples])

        mean_E = np.mean(energies)
        mean_M = np.mean(np.abs(magnetizations))
        std_E = np.std(energies)
        std_M = np.std(magnetizations)

        # Heat capacity: C = β² * Var(E) / N
        heat_capacity = beta**2 * np.var(energies) / N

        # Susceptibility: χ = β * Var(M) / N
        susceptibility = beta * np.var(magnetizations) / N

        results['mean_energies'].append(mean_E / N)
        results['mean_magnetizations'].append(mean_M / N)
        results['heat_capacities'].append(heat_capacity)
        results['susceptibilities'].append(susceptibility)
        results['energy_stds'].append(std_E / N)
        results['magnetization_stds'].append(std_M / N)

        print(f"T = {T:.3f}, <E>/N = {mean_E/N:.4f} ± {std_E/N:.4f}, "
              f"<|M|>/N = {mean_M/N:.4f} ± {std_M/N:.4f}")

    return results


def plot_results(results, betas=None, mean_energies_vs_beta=None, energy_stds=None):
    """Visualize results"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    temperatures = results['temperatures']

    # Energy
    axes[0, 0].errorbar(temperatures, results['mean_energies'],
                       yerr=results['energy_stds'],
                       fmt='o-', linewidth=2, capsize=3, label='PyMC samples')
    axes[0, 0].set_xlabel('Temperature (T)', fontsize=12)
    axes[0, 0].set_ylabel('Energy per spin <E>/N', fontsize=12)
    axes[0, 0].set_title('Average Energy (PyMC)', fontsize=14)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # Magnetization
    axes[0, 1].errorbar(temperatures, results['mean_magnetizations'],
                       yerr=results['magnetization_stds'],
                       fmt='o-', linewidth=2, color='red', capsize=3, label='PyMC samples')
    axes[0, 1].set_xlabel('Temperature (T)', fontsize=12)
    axes[0, 1].set_ylabel('Magnetization per spin <|M|>/N', fontsize=12)
    axes[0, 1].set_title('Average Magnetization (PyMC)', fontsize=14)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Heat capacity
    axes[1, 0].plot(temperatures, results['heat_capacities'], 'o-',
                    linewidth=2, color='green', label='PyMC samples')
    axes[1, 0].set_xlabel('Temperature (T)', fontsize=12)
    axes[1, 0].set_ylabel('Heat Capacity C', fontsize=12)
    axes[1, 0].set_title('Heat Capacity (PyMC)', fontsize=14)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # Susceptibility
    axes[1, 1].plot(temperatures, results['susceptibilities'], 'o-',
                    linewidth=2, color='purple', label='PyMC samples')
    axes[1, 1].set_xlabel('Temperature (T)', fontsize=12)
    axes[1, 1].set_ylabel('Susceptibility χ', fontsize=12)
    axes[1, 1].set_title('Magnetic Susceptibility (PyMC)', fontsize=14)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    # Mark critical temperature
    T_c = 2.0 / np.log(1 + np.sqrt(2))
    for ax in axes.flat:
        ax.axvline(T_c, color='black', linestyle='--', alpha=0.5,
                   label=f'T_c ≈ {T_c:.3f}')
        ax.legend()

    plt.tight_layout()
    plt.savefig('ising_thermodynamics_pymc.png', dpi=150)
    print("\nPlot saved: ising_thermodynamics_pymc.png")

    # Partition function related plot
    if betas is not None and mean_energies_vs_beta is not None:
        fig2, ax = plt.subplots(figsize=(8, 6))
        if energy_stds is not None:
            ax.errorbar(betas, mean_energies_vs_beta, yerr=energy_stds,
                       fmt='o-', linewidth=2, capsize=3, label='PyMC samples')
        else:
            ax.plot(betas, mean_energies_vs_beta, 'o-', linewidth=2, label='PyMC samples')
        ax.set_xlabel('Inverse Temperature β', fontsize=12)
        ax.set_ylabel('Average Energy <E>', fontsize=12)
        ax.set_title('Energy vs β (PyMC Sampling)', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('partition_function_pymc.png', dpi=150)
        print("Plot saved: partition_function_pymc.png")


if __name__ == "__main__":
    np.random.seed(42)
    size = 8  # 8x8 lattice
    J = 1.0
    samples = 1500

    print("=" * 60)
    print("2D Ising Model - Partition Function Calculation with PyMC")
    print("=" * 60)
    print(f"Lattice size: {size}x{size}")
    print(f"Total spins: {size*size}")
    print(f"PyMC single chain (sequential temperature calculation)")
    print("=" * 60)

    # 1. Estimate partition function with PyMC
    betas, mean_energies, energy_stds, log_Z = estimate_partition_function(
        size=size, J=J,
        beta_values=np.linspace(0.0, 0.8, 9),
        n_samples=samples,
        n_tune=1000
    )

    print("\n" + "=" * 60)
    print("Partition Function Estimation Results (PyMC):")
    print(f"ln(Z) ≈ {log_Z:.2f}")
    print(f"Z ≈ exp({log_Z:.2f})")
    print("=" * 60)

    # 2. Calculate thermodynamic properties with PyMC
    temperatures = np.linspace(1.8, 3.0, 12)
    results = calculate_thermodynamic_properties(
        size=size, J=J,
        temperatures=temperatures,
        n_samples=samples,
        n_tune=1000
    )

    # 3. Visualize results
    plot_results(results, betas, mean_energies, energy_stds)

    print("\n" + "=" * 60)
    print("Calculation complete! (PyMC)")
    print("=" * 60)

    # Critical temperature info
    T_c_exact = 2.0 / np.log(1 + np.sqrt(2))
    print(f"\nExact critical temperature of 2D Ising model: T_c = {T_c_exact:.4f}")
    print(f"(Onsager's exact solution)")
