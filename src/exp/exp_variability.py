# Script for 5 different seeds test resampling whole groups.
from src.evaluate import run as evaluate
from src.exp import summaries
from src.exp.run_all import main


def run():
    main('variability')
    evaluate()
    return summaries.variability()


if __name__ == '__main__':
    run()
