# Script for pinning Random Forest Class-weights against none.
from src.configuration import CONFIG
from src.evaluate import run as evaluate
from src.exp import summaries
from src.exp.run_all import main
from src.train import run as train


def run():
    seed = CONFIG['training']['seed']
    train(seed=seed, names=('rf',))  # weighted reference; reused if complete
    main('class_weight')
    evaluate()
    return summaries.class_weight(seed)


if __name__ == '__main__':
    run()
