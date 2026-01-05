# SIGMA: Symmetry-Informed Graph Multi-Agent Learning

**S**ymmetry-**I**nformed **G**raph **M**ulti-**A**gent Learning

A reinforcement learning framework that leverages equivariant neural networks to exploit symmetries in cooperative multi-agent systems, enabling more sample-efficient learning and better generalization.

## Overview

Traditional neural network policies in multi-agent reinforcement learning fail to exploit fundamental symmetries present in cooperative tasks. This project addresses this limitation by incorporating equivariant architectures that respect:

- **Permutation Symmetry**: Agents are often interchangeable, meaning the optimal policy should be invariant to agent ordering
- **Geometric Symmetry**: Optimal strategies typically depend on relative positions rather than absolute coordinates

By building these symmetries into the neural network architecture, our approach achieves better sample efficiency and generalization compared to standard multi-layer perceptrons.

## Environment

This implementation uses the **Multi-Agent Particle Environment (MPE)** from PettingZoo, specifically the **Cooperative Navigation** task:

- **Objective**: N agents must simultaneously cover N landmarks
- **Constraints**: Agents must avoid collisions with each other
- **Reward Structure**: Encourages landmark coverage while penalizing inter-agent collisions

## Installation

### Prerequisites

- Python 3.10.5 (recommended)
- pip package manager

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   
   On Linux/macOS:
   ```bash
   source .venv/bin/activate
   ```
   
   On Windows:
   ```bash
   .venv\Scripts\activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

The training script is executed as a Python module with configurable parameters.

### Configuration

Modify `config.py` to adjust training hyperparameters such as:
- Learning rates
- Network architectures
- Training episodes
- Batch sizes
- Other experiment settings

### Running Experiments

The main entry point is `main.py`, which supports multiple actor and critic architectures:

**Available Actor Types:**
- `mlp`: Standard multi-layer perceptron
- `emlp`: Equivariant multi-layer perceptron
- `egnn`: Equivariant graph neural network

**Available Critic Types:**
- `mlp`: Standard multi-layer perceptron
- `gcn_max`: Graph convolutional network with max pooling

### Basic Command

```bash
python main.py --actor_type <actor_type> --critic_type <critic_type>
```

### Examples

Train with EGNN actor and GCN critic:
```bash
python main.py --actor_type egnn --critic_type gcn_max
```

Train with EMLP actor and MLP critic:
```bash
python main.py --actor_type emlp --critic_type mlp
```

Train baseline with standard MLPs:
```bash
python main.py --actor_type mlp --critic_type mlp
```

### Additional Arguments

Run the following to see all available command-line arguments:
```bash
python main.py --help
```
## Key Features

- **Equivariant Architectures**: Neural networks that respect symmetries in the problem structure
- **Graph Neural Networks**: Leverage relational structure between agents
- **Flexible Configuration**: Easy switching between different actor-critic combinations
- **Multi-Agent Coordination**: Designed specifically for cooperative tasks

## Acknowledgments

- Built on PettingZoo's Multi-Agent Particle Environments
- Inspired by recent work in equivariant neural networks and multi-agent reinforcement learning