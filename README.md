# Markov Generative Jump Generators for Molecular Conformational Sampling

Welcome to the repository of **Markov Generative Jump Generators for Molecular Conformational Sampling**.


## Project

The primary objective of this project is to investigate alternative Markov jump mechanisms for generative modeling of molecular conformational distributions. We introduce three approaches—**Collective Jump Generator, Multiscale Jump Generator, and Low-Rank Jump Generator**—which explore different ways of parameterizing and organizing transitions during the generative process.

In the accompanying paper, we compare the proposed approaches with the baseline **Generator Matching (GM)** model. The implementation of the baseline model, along with the analysis code used in the study, is available in our previous project repository:

**Previous project:** [Generative Jump Theory](https://github.com/nagesh123-geek/Generative_Jump_theory)

The present project is a natural extension of this earlier work, building upon the original Generator Matching framework to investigate alternative and more structured jump mechanisms for molecular conformational sampling.

This repository provides a unified implementation framework for training and sampling with the three proposed generators, enabling systematic comparison of their generative dynamics and sampling performance against the baseline Generator Matching model.




This repository implements three Markov generative jump mechanisms:

1. **Collective Jump Generator**
2. **Multiscale Jump Generator**
3. **Low-Rank Jump Generator**

The repository provides model architectures, training scripts, and sampling scripts for each generator. The common implementation of all three models, along with the training and sampling functions, is contained in the `model/engine.py` file.




## Repository Structure

```text
.
├── model/
│   └── engine.py
│
├── Collective/
│   ├── model.py
│   ├── train.py
│   └── sample.py
│
├── Multiscale/
│   ├── model.py
│   ├── train.py
│   └── sample.py
│
├── LowRank/
│   ├── model.py
│   ├── train.py
│   └── sample.py
│
├── run_all_generators.sh
├── sample_all.sh
└── README.md
```

## Model Descriptions

### 1. Collective Jump Generator

The collective jump generator constructs a model in which transitions across dimensions are handled collectively.

- `model.py`: Builds the collective jump generator using the common implementation in `model/engine.py`.
- `train.py`: Executes the training procedure for the collective jump generator.
- `sample.py`: Generates molecular conformational samples using a trained collective jump generator.

### 2. Multiscale Jump Generator

The multiscale jump generator incorporates multiple transition scales to model the generative dynamics.

- `model.py`: Builds the multiscale jump generator using the common implementation in `model/engine.py`.
- `train.py`: Executes the training procedure for the multiscale jump generator.
- `sample.py`: Generates molecular conformational samples using a trained multiscale jump generator.

### 3. Low-Rank Jump Generator

The low-rank jump generator uses a low-rank representation to parameterize the transition mechanism.

- `model.py`: Builds the low-rank jump generator using the common implementation in `model/engine.py`.
- `train.py`: Executes the training procedure for the low-rank jump generator.
- `sample.py`: Generates molecular conformational samples using a trained low-rank jump generator.

## Common Implementation

### `model/engine.py`

This file contains the core implementation shared by all three generator models. It includes:

- Collective, multiscale, and low-rank generator architectures.
- Common training functions.
- Sampling functions.

The individual `model.py` files in the respective model directories instantiate the corresponding generator using this shared implementation.

## Running the Models

### Training All Generators

To train all three generator models, execute:

```bash
bash run_all_generators.sh
```

This script runs the training procedures for:

- Collective Jump Generator
- Multiscale Jump Generator
- Low-Rank Jump Generator

### Sampling from All Generators

After training, generate samples from all saved models using:

```bash
bash sample_all.sh
```

This script executes the sampling procedures for all three generators using their respective saved checkpoints.

## Individual Model Execution

Each generator can also be trained and sampled independently.

For example, to train and sample using the collective jump generator:

```bash
cd Collective

python train.py
python sample.py
```

Similarly, use the corresponding directories for the multiscale and low-rank generators.
