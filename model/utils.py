import argparse
from dataclasses import dataclass

import numpy as np
import yaml

if not hasattr(np, "float_"):
    np.float_ = np.float64
import gymnasium as gym


# Keep Gym's spawned worker processes lightweight: only model initialization
# needs PyTorch. Importing it at module level loads the runtime in every worker.
def orthogonal_init(layer, gain=np.sqrt(2), bias_const=0.0):
    import torch
    torch.nn.init.orthogonal_(layer.weight, gain)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def xavier_init(layer):
    import torch
    torch.nn.init.xavier_uniform_(layer.weight)
    torch.nn.init.constant_(layer.bias, 0.0)
    return layer

def ones_init(layer):
    import torch
    torch.nn.init.ones_(layer.weight)
    torch.nn.init.constant_(layer.bias, 0.0)
    return layer

INIT_METHOD = {
    'O': orthogonal_init,
    'X': xavier_init,
    'I': ones_init,
}

def calculate_all_Z_expectations(counts):
    num_qubits = len(next(iter(counts)))
    total_counts = sum(counts.values())
    zero_nums = np.zeros(num_qubits)
    one_nums = np.zeros(num_qubits)
    for bitstring, count in counts.items():
        for bit_index, bit in enumerate(bitstring):
            if '0' == bit:
                zero_nums[bit_index] += count
            else:
                one_nums[bit_index] += count
    P0 = zero_nums / total_counts
    P1 = one_nums / total_counts
    return P0 - P1

def gen_task(circuit, device):
    task = {
        'chip': device,
        'name': 'MyJob',
        'circuit': circuit,
        'compile': True,
        'correct': False
    }
    return task

def height(xs):
    return np.sin(3 * xs) * 0.45 + 0.55


def _patch_box2d_numpy2():
    """Work around Gymnasium 0.29 + NumPy 2.x (NEP 50) passing np.float32 to Box2D SWIG."""
    try:
        import Box2D
        if not getattr(Box2D.b2Body, "_ppoq_np2_patched", False):
            orig_impulse = Box2D.b2Body.ApplyLinearImpulse

            def _safe_apply_linear_impulse(self, impulse, point, wake):
                if isinstance(impulse, (tuple, list)):
                    impulse = (float(impulse[0]), float(impulse[1]))
                if isinstance(point, (tuple, list)):
                    point = (float(point[0]), float(point[1]))
                return orig_impulse(self, impulse, point, wake)

            Box2D.b2Body.ApplyLinearImpulse = _safe_apply_linear_impulse
            Box2D.b2Body._ppoq_np2_patched = True

        from gymnasium.envs.box2d import lunar_lander as _ll
        if not getattr(_ll.LunarLander, "_ppoq_np2_patched", False):
            orig_create = _ll.LunarLander._create_particle

            def _safe_create_particle(self, mass, x, y, ttl):
                return orig_create(self, float(mass), float(x), float(y), float(ttl))

            _ll.LunarLander._create_particle = _safe_create_particle
            _ll.LunarLander._ppoq_np2_patched = True
    except Exception:
        pass


def make_env(args, seed, is_continuous=False):
    if is_continuous:
        def thunk():
            if args.env_name == "LunarLander-v2":
                _patch_box2d_numpy2()
                env = gym.make("LunarLander-v2", continuous=True)
            else:
                env = gym.make(args.env_name)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            env.action_space.seed(seed)
            return env
    else:

        def thunk():
            env = gym.make(args.env_name)
            if args.env_name == 'MountainCar-v0':
                env = gym.wrappers.TransformReward(env, lambda r: r + height(env.unwrapped.state[0]))
            env = gym.wrappers.RecordEpisodeStatistics(env)
            env.action_space.seed(seed)
            return env

    return thunk


@dataclass(frozen=True)
class TrainingLayout:
    """YAML sizes stay global. Only these derived sizes are rank-local."""
    num_envs: int
    batch_size: int
    mini_batch_size: int
    iterations: int

    @classmethod
    def from_args(cls, args, world_size):
        if min(world_size, args.num_envs, args.n_steps, args.mini_batch_size, args.K_epochs) < 1:
            raise ValueError("World size, environment count, steps, mini-batch and epochs must be positive")
        if args.batch_size != args.num_envs * args.n_steps:
            raise ValueError("batch_size must equal num_envs * n_steps")
        if args.num_envs % world_size or args.mini_batch_size % world_size:
            raise ValueError("num_envs and mini_batch_size must be divisible by WORLD_SIZE")
        if world_size > 1 and (args.normalize_state or args.normalize_reward):
            raise ValueError("Distributed state/reward normalization is unsupported. "
                             "Use a single process for this preset.")
        if args.max_train_steps < args.batch_size:
            raise ValueError("max_train_steps must cover at least one full global rollout")
        if args.mini_batch_size == 1 or args.batch_size % args.mini_batch_size == 1:
            raise ValueError("Each global mini-batch needs at least two samples for advantage normalization")
        return cls(args.num_envs // world_size, args.batch_size // world_size,
                   args.mini_batch_size // world_size, args.max_train_steps // args.batch_size)


def gen_seeds(args, rank=0, world_size=1):
    if not 0 <= rank < world_size or args.num_envs % world_size:
        raise ValueError("Invalid rank or uneven environment split")
    count = args.num_envs // world_size
    start = args.seed + rank * count
    return list(range(start, start + count))


def load_config_from_yaml(yaml_file):
    with open(yaml_file, 'r') as file:
        config = yaml.safe_load(file)
    return config

def setup_training(config_file_path):
    config = load_config_from_yaml(config_file_path)

    env_name = config['env_name']
    n_steps = config['n_steps']
    mini_batch_size = config['mini_batch_size']
    max_train_steps = config['max_train_steps']
    lr_a = config['lr_a']
    lr_c = config['lr_c']
    gamma = config['gamma']
    lamda = config['lamda']
    epsilon = config['epsilon']
    K_epochs = config['K_epochs']
    entropy_coef = config['entropy_coef']
    num_envs = config['num_envs']
    normalize_state = config['normalize_state']
    normalize_reward = config['normalize_reward']
    clip_decay = config['clip_decay']
    lr_decay = config['lr_decay']
    ini_method_index = config['ini_method']
    seed = config['seed']
    n_blocks = config['n_blocks']
    n_wires = config['n_wires']

    batch_size = n_steps * num_envs

    ini_method_list = [['NOT', 'I'], ['NOT', 'O'], ['NOT', 'X'],
                       ['I', 'I'], ['I', 'O'], ['I', 'X'],
                       ['O', 'I'], ['O', 'O'], ['O', 'X'],
                       ['X', 'I'], ['X', 'O'], ['X', 'X']]
    ini_method = ini_method_list[ini_method_index]

    is_continuous = config['is_continuous']

    args = {
        'env_name': env_name,
        'n_steps': n_steps,
        'mini_batch_size': mini_batch_size,
        'max_train_steps': max_train_steps,
        'lr_a': lr_a,
        'lr_c': lr_c,
        'gamma': gamma,
        'lamda': lamda,
        'epsilon': epsilon,
        'K_epochs': K_epochs,
        'entropy_coef': entropy_coef,
        'num_envs': num_envs,
        'normalize_state': normalize_state,
        'normalize_reward': normalize_reward,
        'clip_decay': clip_decay,
        'lr_decay': lr_decay,
        'ini_method': ini_method,
        'seed': seed,
        'n_blocks': n_blocks,
        'n_wires': n_wires,
        'batch_size': batch_size,
        'is_continuous': is_continuous,
    }

    args = argparse.Namespace(**args)

    return args

def get_config_path(file_name: str) -> str:
    return f"config/{file_name}.yaml"

