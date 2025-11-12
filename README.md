# 2D Ising Model Partition Function Calculation

Partition function calculation and thermodynamic property analysis of 4x4 2D Ising model using PyMC and Monte Carlo methods

## Overview

### What is the Ising Model?
- A canonical model in statistical mechanics describing interacting spins on a lattice
- The simplest model explaining ferromagnetic phase transitions

### Partition Function
```
Z = Σ exp(-βE_i)
```
- β = 1/(kT): Inverse temperature
- E_i: Energy of state i
- A fundamental function from which all thermodynamic properties can be calculated

### The Challenge
- 4x4 lattice → 2^16 = 65,536 possible states
- Still computationally intensive for direct calculation → Use Monte Carlo methods

## File Structure

### 1. `ising_partition_function.py`
**Key Features:**
- Boltzmann distribution sampling using PyMC
- Single chain MCMC with Metropolis algorithm
- PyMC's built-in progress bar for monitoring
- Partition function estimation via thermodynamic integration
- Temperature-dependent thermodynamic property calculations:
  - Energy
  - Magnetization
  - Heat capacity
  - Susceptibility

**Partition Function Calculation Method:**
```
ln Z(β) = ln Z(0) - ∫_0^β <E(β')> dβ'
```
Where Z(0) = 2^N (all states are equally probable)

### 2. `ising_pymc_inference.py`
**Key Features:**
- Bayesian inference using PyMC
- Temperature estimation from observed spin configurations
- Direct partition function calculation demonstration with small system (4x4)

**Bayesian Inference:**
Observed spin configuration → Calculate likelihood → Estimate posterior distribution of temperature

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Partition Function and Thermodynamic Properties Calculation
```bash
uv run ising_partition_function.py
```

**PyMC Sampling:**
- Sequential computation at different temperatures
- Single chain MCMC with Metropolis algorithm
- Built-in PyMC progress bar shows sampling progress
- Simple and straightforward implementation

**Features:**
- **Progress tracking**: PyMC's progress bar shows tuning and sampling progress
- **Single chain**: chains=1, cores=1 for simplicity
- **Sequential execution**: Each temperature calculated one after another
- **Small system**: 4x4 lattice (16 spins) runs quickly

**Output:**
- Lattice size and total spins
- Log of partition function: ln(Z)
- Temperature-dependent average energy and magnetization
- Heat capacity and susceptibility
- Plots: `ising_thermodynamics_pymc.png`, `partition_function_pymc.png`

### 2. PyMC Bayesian Inference
```bash
uv run ising_pymc_inference.py
```

**Output:**
- Partition function estimate for 4x4 system
- Temperature estimation results for 16x16 system
- Plot: `pymc_inference_results.png`

## Theoretical Background

### Ising Model Hamiltonian
```
H = -J Σ_{<i,j>} s_i s_j - h Σ_i s_i
```
- J: Interaction strength (J > 0: ferromagnetic)
- h: External magnetic field
- s_i ∈ {-1, +1}: Spins

### Boltzmann Distribution
```
P(state) = exp(-βE) / Z
```

### Critical Temperature of 2D Ising Model (Onsager Solution)
```
T_c = 2J / ln(1 + √2) ≈ 2.269
```

### Metropolis Algorithm
1. Randomly select a spin
2. Calculate energy change ΔE
3. Acceptance probability: min(1, exp(-βΔE))
4. Iterate until equilibrium

## Results Interpretation

### Phase Transition Observation
- **Low temperature (T < T_c):**
  - High magnetization (spins aligned)
  - Low energy

- **High temperature (T > T_c):**
  - Low magnetization (disordered)
  - High energy

- **Critical point (T ≈ T_c):**
  - Maximum heat capacity and susceptibility
  - Phase transition occurs

### Graph Analysis
- **Energy:** E increases with T
- **Magnetization:** M decreases with T
- **Heat capacity:** Peaks at T_c (characteristic of 2nd order phase transition)
- **Susceptibility:** Peaks at T_c

## Important Notes

1. **Computation Time:**
   - 4x4 system: very fast, seconds per temperature
   - Total run time: approximately 2-3 minutes for all temperatures
   - Sequential execution is acceptable due to small system size

2. **Convergence:**
   - Sufficient tuning (burn-in) steps: 1000 steps
   - Sampling steps: 1500 steps
   - Single chain is sufficient for this simple system

3. **Finite Size Effects:**
   - 4x4 is a small system (16 spins)
   - Good for demonstration and learning
   - Critical phenomena may not be as sharp as larger systems
   - For research purposes, larger systems (16x16, 32x32) recommended

## Extensions

1. **Larger systems:** 8x8, 16x16, 32x32 (may need parallelization)
2. **Different boundary conditions:** Free boundaries, fixed boundaries
3. **External magnetic field:** h ≠ 0
4. **Different lattice structures:** Triangular lattice, honeycomb lattice
5. **Alternative algorithms:** Wolff algorithm, Wang-Landau algorithm
6. **Parallelization:** Add Ray or multiprocessing for larger systems

## Implementation Details

### Sequential Temperature Calculation
The code uses simple sequential computation for different temperatures:
- Each temperature is calculated one after another
- Single PyMC chain (chains=1, cores=1) per temperature
- PyMC's built-in Metropolis sampler
- Progress bar shows tuning and sampling progress for each temperature

**How it works:**
1. Loop through all temperature values sequentially
2. For each temperature, run PyMC MCMC sampling
3. Extract samples and compute thermodynamic properties
4. Move to next temperature

**Advantages:**
- **Simple and straightforward**: Easy to understand and debug
- **No complex dependencies**: Only PyMC and standard libraries
- **Small system (4x4)**: Runs quickly even with sequential execution
- **Full progress visibility**: See PyMC's detailed progress bar for each temperature

**Example Code Structure:**
```python
for T in temperatures:
    beta = 1.0 / T

    # PyMC sampling with progress bar
    trace = pm.sample(
        draws=n_samples,
        tune=n_tune,
        step=pm.Metropolis(),
        chains=1,
        progressbar=True  # Shows progress
    )

    # Calculate properties from samples
    energies = [compute_energy(s) for s in samples]
    ...
```

## References

1. Onsager, L. (1944). Crystal statistics. I. A two-dimensional model with an order-disorder transition.
2. Newman, M. E., & Barkema, G. T. (1999). Monte Carlo methods in statistical physics.
3. Landau, D. P., & Binder, K. (2014). A guide to Monte Carlo simulations in statistical physics.

## License

MIT License
