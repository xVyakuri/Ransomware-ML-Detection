# Script for held-out families test.
from src.configuration import CONFIG
from src.evaluate import run as evaluate
from src.exp import summaries
from src.train import run as train


def run(seed=None):
    seed = CONFIG['training']['seed'] if seed is None else seed
    train(seed=seed, names=CONFIG['training']['models'])
    evaluate()
    return summaries.generalization(seed)


if __name__ == '__main__':
    run()
