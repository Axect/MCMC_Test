import numpy as np
import pymc as pm
import matplotlib.pyplot as plt
import arviz as az

class IsingModelPyMC:
    """
    Bayesian inference for Ising model using PyMC
    Estimate temperature (β) from observed spin configuration
    """

    def __init__(self, size=16):
        self.size = size
        self.N = size * size

    def energy(self, spins, J=1.0, h=0.0):
        """Calculate energy (periodic boundary conditions)"""
        energy = 0.0
        for i in range(self.size):
            for j in range(self.size):
                energy -= J * spins[i, j] * spins[i, (j+1) % self.size]
                energy -= J * spins[i, j] * spins[(i+1) % self.size, j]
        energy -= h * np.sum(spins)
        return energy

    def generate_sample_at_temperature(self, T, J=1.0, n_steps=5000):
        """
        Generate equilibrium spin configuration at specific temperature
        """
        beta = 1.0 / T
        spins = np.random.choice([-1, 1], size=(self.size, self.size))

        # Metropolis algorithm
        for _ in range(n_steps):
            i = np.random.randint(0, self.size)
            j = np.random.randint(0, self.size)

            spin = spins[i, j]
            neighbors = (
                spins[(i+1) % self.size, j] +
                spins[(i-1) % self.size, j] +
                spins[i, (j+1) % self.size] +
                spins[i, (j-1) % self.size]
            )

            dE = 2 * J * spin * neighbors

            if dE < 0 or np.random.random() < np.exp(-beta * dE):
                spins[i, j] = -spin

        return spins

    def infer_temperature(self, observed_spins, J=1.0):
        """
        Estimate temperature from observed spin configuration (Bayesian inference)
        """
        observed_energy = self.energy(observed_spins, J=J)

        print(f"Observed energy: {observed_energy:.2f}")
        print("Starting Bayesian inference with PyMC...\n")

        with pm.Model() as model:
            # Prior distribution: T ~ Uniform(0.5, 5.0)
            T = pm.Uniform('T', lower=0.5, upper=5.0)

            # β = 1/T
            beta = pm.Deterministic('beta', 1.0 / T)

            # Approximate energy expectation and variance
            # In reality this is more complex, but we use simplified likelihood here
            # E ~ Normal(μ(T), σ(T))
            # At low T: energy is low, at high T: energy is high

            # Approximate energy expectation model
            # Low T: E ≈ -2*J*N (perfectly ordered)
            # High T: E ≈ 0 (disordered)
            E_low = -2 * J * self.N
            expected_E = E_low * pm.math.tanh(beta)

            # Assume standard deviation is proportional to temperature
            sigma = pm.HalfNormal('sigma', sigma=self.N * 0.5)

            # Likelihood
            obs = pm.Normal('obs', mu=expected_E, sigma=sigma, observed=observed_energy)

            # MCMC sampling
            trace = pm.sample(2000, tune=1000, return_inferencedata=True,
                            random_seed=42, progressbar=True)

        return trace


def demonstrate_partition_function_concept():
    """
    Demonstrate partition function concept
    Direct calculation example with small system (4x4)
    """
    print("=" * 60)
    print("Direct partition function calculation for small system (4x4)")
    print("=" * 60)

    size = 4
    N = size * size
    J = 1.0
    T = 2.0
    beta = 1.0 / T

    model = IsingModelPyMC(size=size)

    # All possible states (2^16 = 65536 states)
    n_states = 2**N
    Z = 0.0

    print(f"Total number of states: {n_states:,}")
    print(f"Temperature T = {T:.2f}, β = {beta:.4f}\n")

    # Estimate partition function by sampling
    n_samples = 10000
    energies = []

    for _ in range(n_samples):
        # Random spin configuration
        spins = np.random.choice([-1, 1], size=(size, size))
        E = model.energy(spins, J=J)
        energies.append(E)

    energies = np.array(energies)

    # Partition function estimate: Z ≈ Σ exp(-βE) / (probability)
    # Using importance sampling concept
    boltzmann_weights = np.exp(-beta * energies)
    Z_estimate = n_states * np.mean(boltzmann_weights)

    print(f"Partition function estimate: Z ≈ {Z_estimate:.2e}")
    print(f"ln(Z) ≈ {np.log(Z_estimate):.2f}\n")

    # Calculate thermodynamic quantities
    mean_energy = np.sum(energies * boltzmann_weights) / np.sum(boltzmann_weights)
    print(f"Average energy: <E> ≈ {mean_energy:.2f}")

    # Helmholtz free energy: F = -kT ln(Z)
    F = -T * np.log(Z_estimate)
    print(f"Free energy: F ≈ {F:.2f}")


def main():
    np.random.seed(42)

    # 1. Demonstrate partition function concept with small system
    demonstrate_partition_function_concept()

    # 2. Bayesian inference using PyMC
    print("\n" + "=" * 60)
    print("PyMC Bayesian Inference: Estimate temperature from observed spins")
    print("=" * 60 + "\n")

    size = 16
    true_temperature = 2.5
    J = 1.0

    model = IsingModelPyMC(size=size)

    # Generate sample at true temperature
    print(f"Generating spin configuration at true temperature T = {true_temperature:.2f}...")
    observed_spins = model.generate_sample_at_temperature(
        true_temperature, J=J, n_steps=10000
    )

    # Visualize spin configuration
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Observed spins
    im = axes[0].imshow(observed_spins, cmap='RdBu', vmin=-1, vmax=1)
    axes[0].set_title(f'Observed Spin Configuration\n(True T = {true_temperature:.2f})',
                     fontsize=14)
    axes[0].axis('off')
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Estimate temperature
    trace = model.infer_temperature(observed_spins, J=J)

    # Posterior distribution plot
    axes[1].hist(trace.posterior['T'].values.flatten(), bins=50,
                density=True, alpha=0.7, edgecolor='black')
    axes[1].axvline(true_temperature, color='red', linestyle='--',
                   linewidth=2, label=f'True T = {true_temperature:.2f}')

    estimated_T = trace.posterior['T'].mean().values
    axes[1].axvline(estimated_T, color='green', linestyle='--',
                   linewidth=2, label=f'Estimated T = {estimated_T:.2f}')

    axes[1].set_xlabel('Temperature T', fontsize=12)
    axes[1].set_ylabel('Posterior Density', fontsize=12)
    axes[1].set_title('Temperature Posterior Distribution', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/xteca/tbin/MC_Test/pymc_inference_results.png', dpi=150)
    print("\nPlot saved: pymc_inference_results.png")

    # Print estimation results
    print("\n" + "=" * 60)
    print("Estimation Results:")
    print("=" * 60)
    print(f"True temperature: T = {true_temperature:.2f}")
    print(f"Estimated temperature: T = {estimated_T:.2f} ± {trace.posterior['T'].std().values:.2f}")
    print("=" * 60)

    # Detailed analysis with ArviZ
    print("\nPosterior Summary:")
    print(az.summary(trace, var_names=['T', 'beta']))


if __name__ == "__main__":
    main()
