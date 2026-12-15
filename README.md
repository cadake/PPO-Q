# PPO-Q: Proximal Policy Optimization with Parametrized Quantum Policies or Values

## Setup

```bash
# Ensure that the Python version is 3.10
pip install --editable ./third_party/torchquantum
pip install quarkstudio==7.0.5
pip install gymnasium[box2d]==0.29.1
```

## Usage

We offer a user-friendly Python script and accompanying configuration files to facilitate training hybrid quantum-classical models in diverse reinforcement learning environments.

```bash
python main.py <config_file_name>
```

- Replace `<config_file_name>` with the desired environment from the `./config` directory or create a custom configuration of your own.

### Single-node distributed PPO

Run from the project root. The ordinary Python command still trains on one
device. For data parallelism use one torchrun worker per accelerator. Pick
available physical cards before launching. The workers split that list and
each may report logical device `cuda:0`.

```bash
# Single accelerator
CUDA_VISIBLE_DEVICES=0 python main.py CartPole

# Two accelerators, one shared policy
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 main.py CartPole
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 main.py 'LunarLander(C)'

# Two complete CartPole rollouts for a quick integration check
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 main.py CartPole \
    --max-train-steps 512 --seed 42 --output-dir bench_results/smoke
```

Use `python -m torch.distributed.run` in place of `torchrun` to select the
current Python environment. CUDA and PCCL-compatible PPU use the NCCL interface.
`PPOQ_DEVICE=cpu` selects Gloo. The default remains CUDA when available,
otherwise CPU. For the PPU fusion comparison set `TQ_COMPLEX_BACKEND=triton`,
`TQ_TRITON_TIER2=1`, `TQ_TRITON_FUSION=1` and `TQ_MEMORY_MODE=none` for
both runs. Fusion is optional and off by default.

All YAML sizes are global except `n_steps`, which counts steps per environment.
Only complete rollouts fit in the interaction budget. Each mini-batch updates
both networks once, including a shorter final mini-batch when present.

| Preset | Global environments | Global rollout | Global mini-batch | Epochs | Environments / worker at 2 ranks | Updates / rollout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | 8 | 256 | 256 | 20 | 4 | 20 |
| LunarLander(C) | 16 | 16384 | 64 | 4 | 8 | 1024 |

- Both `num_envs` and `mini_batch_size` must divide evenly among workers. Each
  global mini-batch needs at least two samples for its sample standard deviation.
- DDP supports presets with observation and reward normalization disabled.
  Presets using running normalization still run in single-process mode.
- Workers own independent environments and compute GAE locally. Full-rollout
  updates share only advantages for normalization. For multiple mini-batches,
  workers gather the detached rollout fields once, apply the same global
  permutation per epoch, then train on disjoint slices of each mini-batch.
  This replicates the compact rollout data. Each sample's quantum state stays
  on one device. DDP averages gradients before clipping and Adam.
- Rank zero writes TensorBoard events, `PPO_actor.pt`, `PPO_critic.pt` and
  `training.json`. The last file includes global steps, updates, throughput,
  peak allocated memory per worker and the final replica difference. Existing
  `eval_gif.py` accepts the saved weights. Different worker counts change
  sampling streams, so training curves can differ for a fixed base seed.

#### Correctness and timing

```bash
python test_distributed.py --cpu-pair
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 test_distributed.py
CUDA_VISIBLE_DEVICES=0 python bench_distributed.py CartPole --warmup 1 --iterations 5
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 bench_distributed.py CartPole --warmup 1 --iterations 5
```

The CPU pair test uses two local Gloo processes and requires no GPUs.
The benchmark records synchronized phase timings in `bench_results/`. PPO
update time includes forward, backward and optimizer work. Backward includes
DDP. The standalone all-reduce probe measures a separate gradient-sized buffer.
For end-to-end comparisons use `main.py`, whose training loop avoids the
benchmark's per-phase synchronization. The timer excludes process startup,
environment creation and checkpoint I/O.

#### Description of Configuration Parameters

| Parameter         | Description                                                  | Example Value    |
| ----------------- | ------------------------------------------------------------ | ---------------- |
| `env_name`        | Name of the reinforcement learning environment.              | `LunarLander-v2` |
| `n_steps`         | Number of steps per environment per update.                  | 1024             |
| `mini_batch_size` | Size of the mini-batch.                                      | 64               |
| `max_train_steps` | Maximum number of training steps.                            | 1,750,000        |
| `lr_a`            | Learning rate for the actor network.                         | 0.003            |
| `lr_c`            | Learning rate for the critic network.                        | 0.0003           |
| `gamma`           | Discount factor.                                             | 0.999            |
| `lamda`           | GAE parameter.                                               | 0.98             |
| `epsilon`         | PPO clip parameter.                                          | 0.2              |
| `K_epochs`        | Number of PPO epochs.                                        | 4                |
| `entropy_coef`    | Entropy coefficient.                                         | 0.01             |
| `num_envs`        | Number of environments to run in parallel.                   | 16               |
| `n_blocks`        | Number of blocks in the quantum reinforcement learning network. | 1                |
| `n_wires`         | Number of qubits in the quantum circuit.                     | 4                |
| `use_quafu`       | Specify whether to use Quafu quantum hardware                | True             |
| `key`             | Token required for accessing Quafu cloud quantum hardware    | ' '              |

Training results can be visualized using TensorBoard:

```bash
tensorboard --logdir=./runs
```

## Results

Benchmark reinforcement learning environments have been successfully solved using PPO-Q, as illustrated in the following table and figures.

|    Environment     | State Space Dimension | Action Space Dimension |
| :----------------: | :-------------------: | :--------------------: |
|    **CartPole**    |           4           |           2            |
|  **MountainCar**   |           2           |           3            |
|    **Acrobot**     |           6           |           3            |
|  **LunarLander**   |           8           |           4            |
| **MountainCar(C)** |           2           |           1            |
|    **Pendulum**    |           3           |           1            |
| **LunarLander(C)** |           8           |           2            |
| **BipedalWalker**  |          24           |           4            |

|            **CartPole**            |           **Acrobot**            |           **LunarLander**            |
|:----------------------------------:|:--------------------------------:|:------------------------------------:|
| <img src="./img/CartPole-v1.gif" width="250"/> | <img src="./img/gym_AB_PPO.gif" width="250"/> | <img src="./img/LunarLander-v2.gif" width="250"/> |

| **MountainCarC**       |          **Pendulum**           | **BipedalWalker**      |
|:----------------------:|:-------------------------------:|:----------------------:|
| <img src="./img/gym_MC_PPO.gif" width="250"/> | <img src="./img/Pendulum-v1.gif" width="250"/>  | <img src="./img/bipedal.gif" width="250"/> |

## Citation

```
arxiv is coming soon!
```


