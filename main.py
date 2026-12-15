"""PPO-Q entry point. Keep torch imports out of spawned Gym workers."""
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train a PPO-Q policy locally or with torchrun.")
    parser.add_argument("config", nargs="?", default="CartPole", help="Preset name from config/")
    parser.add_argument("--seed", type=int, help="Override the preset's base seed")
    parser.add_argument("--max-train-steps", type=int, help="Global interaction budget, rounded down to full rollouts")
    parser.add_argument("--output-dir", default=".", help="Parent directory for runs/ and weights/")
    cli = parser.parse_args()

    from model.distributed import training_runtime
    from model.utils import get_config_path, setup_training

    try:
        args = setup_training(get_config_path(cli.config))
    except FileNotFoundError as error:
        parser.error(str(error))
    if cli.seed is not None:
        args.seed = cli.seed
    if cli.max_train_steps is not None:
        args.max_train_steps = cli.max_train_steps

    with training_runtime() as runtime:
        from model.trainer import trainer

        trainer(args, runtime, output_dir=cli.output_dir)


if __name__ == "__main__":
    main()
