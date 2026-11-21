# Script for the removed one feature family at a time test.
from src.configuration import CONFIG
from src.evaluate import run as evaluate
from src.exp import summaries
from src.exp.run_all import main
from src.train import run as train


def run():
    seed = CONFIG['training']['seed']
    train(seed=seed, names=(CONFIG['experiments']['ablation_model'],))  # reference; reused if complete
    main('ablation')
    evaluate()
    return summaries.ablation(seed)


if __name__ == '__main__':
    run()
