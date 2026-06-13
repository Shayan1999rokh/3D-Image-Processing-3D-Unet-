import tensorflow as tf
import os
import sys
import numpy as np

from network import Network
from input_fn import input_function
from generate_tfrecord import cut_edge, prepare_validation, load_subject


"""
===========================================================
FULL TRAINING / EVALUATION / PREDICTION PIPELINE
===========================================================

This script implements a complete deep learning workflow using
TensorFlow Estimator API:

1. Training on 3D image patches
2. Periodic validation
3. Full-volume prediction using patch aggregation

The model is designed for 3D volumetric data (e.g., medical imaging).
===========================================================
"""


class Model(object):

    def __init__(self, conf):
        """
        Store configuration object containing all hyperparameters
        and dataset/model paths.
        """
        self.conf = conf

    # ======================================================
    # CORE ESTIMATOR MODEL FUNCTION
    # ======================================================
    def _model_fn(self, features, labels, mode):
        """
        This function defines the computation graph for:
        - Training
        - Evaluation
        - Prediction

        It is required by tf.estimator API.
        """

        # Build the neural network (3D CNN + Attention model)
        net = Network(self.conf)

        # Forward pass
        logits = net(features, mode == tf.estimator.ModeKeys.TRAIN)

        # ==================================================
        # PREDICTION MODE
        # ==================================================
        predictions = {
            # Predicted class per voxel
            'classes': tf.argmax(logits, axis=-1),

            # Probability distribution over classes
            'probabilities': tf.nn.softmax(logits, name='softmax_tensor')
        }

        if mode == tf.estimator.ModeKeys.PREDICT:
            return tf.estimator.EstimatorSpec(
                mode=mode,
                predictions=predictions
            )

        # ==================================================
        # LOSS FUNCTION (TRAIN + EVAL)
        # ==================================================

        # Sparse cross-entropy loss for segmentation
        cross_entropy = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=labels,
                logits=logits
            )
        )

        # Logging scalar for TensorBoard visualization
        tf.identity(cross_entropy, name='cross_entropy')
        tf.summary.scalar('cross_entropy', cross_entropy)

        # L2 regularization (weight decay) applied to kernel weights
        loss = cross_entropy + self.conf.weight_decay * tf.add_n(
            [
                tf.nn.l2_loss(v)
                for v in tf.trainable_variables()
                if 'kernel' in v.name
            ]
        )

        # ==================================================
        # TRAIN MODE
        # ==================================================
        if mode == tf.estimator.ModeKeys.TRAIN:

            global_step = tf.train.get_or_create_global_step()

            # Adam optimizer for gradient updates
            optimizer = tf.train.AdamOptimizer(
                learning_rate=self.conf.learning_rate
            )

            # Ensure BatchNorm updates are executed properly
            update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)

            with tf.control_dependencies(update_ops):
                train_op = optimizer.minimize(loss, global_step)

        else:
            train_op = None

        # ==================================================
        # EVALUATION METRICS
        # ==================================================

        accuracy = tf.metrics.accuracy(
            labels,
            predictions['classes']
        )

        metrics = {
            'accuracy': accuracy
        }

        # TensorBoard logging
        tf.identity(accuracy[1], name='train_accuracy')
        tf.summary.scalar('train_accuracy', accuracy[1])

        return tf.estimator.EstimatorSpec(
            mode=mode,
            predictions=predictions,
            loss=loss,
            train_op=train_op,
            eval_metric_ops=metrics
        )

    # ======================================================
    # TRAINING PIPELINE
    # ======================================================
    def train(self):

        # Enable Winograd optimization for faster convolution
        os.environ['TF_ENABLE_WINOGRAD_NONFUSED'] = '1'

        # Number of steps between checkpoints
        save_checkpoints_steps = (
            self.conf.epochs_per_eval *
            self.conf.num_training_subs //
            self.conf.batch_size
        )

        run_config = tf.estimator.RunConfig().replace(
            save_checkpoints_steps=save_checkpoints_steps,
            keep_checkpoint_max=0
        )

        # Create TensorFlow Estimator
        classifier = tf.estimator.Estimator(
            model_fn=self._model_fn,
            model_dir=self.conf.model_dir,
            config=run_config
        )

        # ==================================================
        # TRAINING + VALIDATION LOOP
        # ==================================================
        for _ in range(self.conf.train_epochs // self.conf.epochs_per_eval):

            # Define tensors to log during training
            tensors_to_log = {
                'cross_entropy': 'cross_entropy',
                'train_accuracy': 'train_accuracy'
            }

            logging_hook = tf.train.LoggingTensorHook(
                tensors=tensors_to_log,
                every_n_iter=100
            )

            print('Starting a training cycle.')

            # --------------------------------------------------
            # TRAIN INPUT FUNCTION
            # --------------------------------------------------
            def input_fn_train():
                return input_function(
                    data_dir=self.conf.data_dir,
                    mode='train',
                    patch_size=self.conf.patch_size,
                    batch_size=self.conf.batch_size,
                    buffer_size=self.conf.num_training_subs,
                    valid_id=self.conf.validation_id,
                    pred_id=-1,
                    overlap_step=-1,
                    num_epochs=self.conf.epochs_per_eval,
                    num_parallel_calls=self.conf.num_parallel_calls
                )

            classifier.train(
                input_fn=input_fn_train,
                hooks=[logging_hook]
            )

            # --------------------------------------------------
            # VALIDATION PHASE
            # --------------------------------------------------
            if self.conf.validation_id != -1:

                print('Starting evaluation.')

                def input_fn_eval():
                    return input_function(
                        data_dir=self.conf.data_dir,
                        mode='valid',
                        patch_size=self.conf.patch_size,
                        batch_size=self.conf.batch_size,
                        buffer_size=-1,
                        valid_id=self.conf.validation_id,
                        pred_id=-1,
                        overlap_step=self.conf.overlap_step,
                        num_epochs=1,
                        num_parallel_calls=self.conf.num_parallel_calls
                    )

                classifier.evaluate(input_fn=input_fn_eval)

    # ======================================================
    # PREDICTION PIPELINE (FULL 3D VOLUME RECONSTRUCTION)
    # ======================================================
    def predict(self):

        os.environ['TF_ENABLE_WINOGRAD_NONFUSED'] = '1'

        print('Perform prediction for subject-%d:' %
              self.conf.prediction_id)

        # --------------------------------------------------
        # LOAD 3D VOLUME (e.g., MRI / CT scan)
        # --------------------------------------------------
        print('Loading data...')
        [T1, _, _] = load_subject(
            self.conf.raw_data_dir,
            self.conf.prediction_id
        )

        # Remove border artifacts from volume
        (_, cut_size) = cut_edge(T1)

        print('Check cut_size: ', cut_size)

        # Crop volume to valid region
        cutted_T1 = T1[
            cut_size[0]:cut_size[1],
            cut_size[2]:cut_size[3],
            cut_size[4]:cut_size[5],
            :
        ]

        # Generate patch locations for inference
        patch_ids = prepare_validation(
            cutted_T1,
            self.conf.patch_size,
            self.conf.overlap_step
        )

        num_patches = len(patch_ids)
        print('Number of patches:', num_patches)

        # --------------------------------------------------
        # LOAD TRAINED MODEL
        # --------------------------------------------------
        print('Initialize...')
        classifier = tf.estimator.Estimator(
            model_fn=self._model_fn,
            model_dir=self.conf.model_dir
        )

        # Prediction input pipeline
        def input_fn_predict():
            return input_function(
                data_dir=self.conf.data_dir,
                mode='pred',
                patch_size=self.conf.patch_size,
                batch_size=self.conf.batch_size,
                buffer_size=-1,
                valid_id=-1,
                pred_id=self.conf.prediction_id,
                overlap_step=self.conf.overlap_step,
                num_epochs=1,
                num_parallel_calls=self.conf.num_parallel_calls
            )

        # Load specific checkpoint for inference
        checkpoint_file = os.path.join(
            self.conf.model_dir,
            'model.ckpt-' + str(self.conf.checkpoint_num)
        )

        preds = classifier.predict(
            input_fn=input_fn_predict,
            checkpoint_path=checkpoint_file
        )

        print('Starting prediction.')

        # ==================================================
        # PATCH-WISE OUTPUT MERGING
        # ==================================================
        predictions = {}

        for i, pred in enumerate(preds):

            location = patch_ids[i]

            print(
                'Step {:d}/{:d} processing ({:d},{:d},{:d})'.format(
                    i + 1, num_patches,
                    location[0], location[1], location[2]
                ),
                end='\r',
                flush=True
            )

            logits = pred['probabilities']

            # Merge overlapping patch predictions
            for j in range(self.conf.patch_size):
                for k in range(self.conf.patch_size):
                    for l in range(self.conf.patch_size):

                        key = (
                            location[0] + j,
                            location[1] + k,
                            location[2] + l
                        )

                        if key not in predictions:
                            predictions[key] = []

                        predictions[key].append(logits[j, k, l, :])

        print('Averaging results...')

        # Final reconstructed volume
        results = np.zeros(
            (
                T1.shape[0],
                T1.shape[1],
                T1.shape[2],
                self.conf.num_classes
            ),
            dtype=np.float32
        )

        print(results.shape)

        # Average predictions from overlapping patches
        for key in predictions.keys():
            results[
                cut_size[0] + key[0],
                cut_size[2] + key[1],
                cut_size[4] + key[2]
            ] = np.mean(predictions[key], axis=0)

        # Convert probabilities to final segmentation labels
        results = np.argmax(results, axis=-1)

        # Save final output
        print('Saving results...')

        if not os.path.exists(self.conf.save_dir):
            os.makedirs(self.conf.save_dir)

        save_filename = (
            'preds-' + str(self.conf.checkpoint_num) +
            '-sub-' + str(self.conf.prediction_id) +
            '-overlap-' + str(self.conf.overlap_step) +
            '-patch-' + str(self.conf.patch_size) + '.npy'
        )

        save_file = os.path.join(self.conf.save_dir, save_filename)

        np.save(save_file, results)

        print('Done.')

        os._exit(0)

# Ref: https://github.com/zhengyang-wang/3D-Unet--Tensorflow 