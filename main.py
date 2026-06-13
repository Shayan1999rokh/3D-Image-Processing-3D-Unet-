import argparse
import os
import tensorflow as tf

from model import Model
from configure import conf


"""
===========================================================
MAIN ENTRY SCRIPT (TRAIN / PREDICT CONTROLLER)
===========================================================

This script is the entry point of the project.

It:
1. Parses command-line arguments
2. Loads configuration (hyperparameters)
3. Initializes the Model class
4. Runs either training or prediction

It acts as a simple CLI controller for the full pipeline.
===========================================================
"""


def main(_):
    """
    Main function executed by tf.app.run()

    This function:
    - Reads user input (train or predict)
    - Creates model instance
    - Calls the selected mode dynamically
    """

    # ------------------------------------------------------
    # COMMAND LINE ARGUMENT PARSER
    # ------------------------------------------------------
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--option',
        dest='option',
        type=str,
        default='train',
        help='Choose execution mode: train or predict'
    )

    args = parser.parse_args()

    # ------------------------------------------------------
    # VALIDATE USER INPUT
    # ------------------------------------------------------
    if args.option not in ['train', 'predict']:

        print('Invalid option:', args.option)
        print("Please choose either: train or predict")

    else:
        # --------------------------------------------------
        # INITIALIZE MODEL
        # --------------------------------------------------
        model = Model(conf)

        # Dynamically call either:
        # model.train() or model.predict()
        getattr(model, args.option)()


# =========================================================
# PROGRAM ENTRY POINT
# =========================================================
if __name__ == '__main__':

    # ------------------------------------------------------
    # GPU CONFIGURATION
    # ------------------------------------------------------
    # This selects which GPU will be used.
    # '5' means only GPU index 5 is visible to TensorFlow.
    os.environ['CUDA_VISIBLE_DEVICES'] = '5'

    # ------------------------------------------------------
    # LOGGING LEVEL
    # ------------------------------------------------------
    # Set TensorFlow logging verbosity to INFO level
    tf.logging.set_verbosity(tf.logging.INFO)

    # ------------------------------------------------------
    # START EXECUTION
    # ------------------------------------------------------
    # tf.app.run() automatically calls main()
    tf.app.run()

# Ref: https://github.com/zhengyang-wang/3D-Unet--Tensorflow 