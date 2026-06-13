import tensorflow as tf


# Importing custom 3D building blocks and attention module
from utils import (
    Deconv3D,          # 3D transposed convolution (used for upsampling in decoder)
    Conv3D,            # standard 3D convolution wrapper
    BN_ReLU,           # BatchNorm + ReLU activation combined
    Dilated_Conv3D,    # (not used here directly but imported)
    multihead_attention_3d  # 3D multi-head attention module
)


"""
===========================================================
NETWORK OVERVIEW
===========================================================

This model is a 3D encoder-decoder architecture (similar to 3D U-Net)
with the following key components:

1. Encoder (downsampling path)
   - Residual blocks
   - Progressive feature expansion (num_filters * 2^i)
   - Skip connections stored for decoder

2. Bottleneck
   - BatchNorm + ReLU
   - Multi-head attention (captures global context in 3D volume)

3. Decoder (upsampling path)
   - Deconvolution (Deconv3D)
   - Skip connections from encoder
   - Residual refinement blocks

4. Output layer
   - Final Conv3D → logits for segmentation/classification

===========================================================
"""


class Network(object):

    def __init__(self, conf):
        """
        Initialize network configuration.

        Args:
            conf: configuration object containing:
                - num_classes: number of output classes
                - num_filters: base number of convolution filters
                - network_depth: number of encoder/decoder levels
        """

        self.num_classes = conf.num_classes
        self.num_filters = conf.num_filters

        # Each level has only 1 residual block (can be modified)
        self.block_sizes = [1] * conf.network_depth

        # Stride configuration:
        # First encoder level = stride 1 (no downsampling)
        # Other levels = stride 2 (downsampling)
        self.block_strides = [1] + [2] * (conf.network_depth - 1)

    def __call__(self, inputs, training):
        """
        Makes the class callable like a function.

        Args:
            inputs: input tensor [B, D, H, W, C]
            training: bool (training or inference mode)

        Returns:
            logits tensor [B, D, H, W, num_classes]
        """

        return self._build_network(inputs, training)

    # ======================================================
    # MAIN NETWORK CONSTRUCTION
    # ======================================================
    def _build_network(self, inputs, training):
        """
        Builds full encoder-bottleneck-decoder architecture.
        """

        # -------------------------------
        # Initial convolution layer
        # -------------------------------
        inputs = Conv3D(
            inputs=inputs,
            filters=self.num_filters,
            kernel_size=3,
            strides=1
        )

        # Naming tensor for debugging/graph visualization
        inputs = tf.identity(inputs, 'initial_conv')

        # Store encoder outputs for skip connections
        skip_inputs = []

        # ==================================================
        # ENCODER PATH (DOWNSAMPLING)
        # ==================================================
        for i, num_blocks in enumerate(self.block_sizes):

            # Increase number of filters as depth increases
            num_filters = self.num_filters * (2 ** i)

            # Build one encoding stage
            inputs = self._encoding_block_layer(
                inputs=inputs,
                filters=num_filters,
                block_fn=self._residual_block,
                blocks=num_blocks,
                strides=self.block_strides[i],
                training=training,
                name='encode_block_layer{}'.format(i + 1)
            )

            # Save feature maps for skip connections
            skip_inputs.append(inputs)

        # ==================================================
        # BOTTLENECK (GLOBAL CONTEXT + ATTENTION)
        # ==================================================

        inputs = BN_ReLU(inputs, training)

        # Maximum number of filters at deepest level
        num_filters = self.num_filters * (2 ** (len(self.block_sizes) - 1))

        # Apply 3D multi-head attention to capture global dependencies
        inputs = multihead_attention_3d(
            inputs,
            num_filters,
            num_filters,
            num_filters,
            2,
            training,
            layer_type='SAME'
        )

        # Residual connection with deepest encoder feature
        inputs += skip_inputs[-1]

        # ==================================================
        # DECODER PATH (UPSAMPLING)
        # ==================================================

        # Reverse iterate encoder levels (skip last one already used)
        for i, num_blocks in reversed(list(enumerate(self.block_sizes[1:]))):

            num_filters = self.num_filters * (2 ** i)

            # Special case for first decoder layer (attention-based upsampling)
            if i == len(self.block_sizes) - 2:
                inputs = self._att_decoding_block_layer(
                    inputs=inputs,
                    skip_inputs=skip_inputs[i],
                    filters=num_filters,
                    block_fn=self._residual_block,
                    blocks=1,
                    strides=self.block_strides[i + 1],
                    training=training,
                    name='decode_block_layer{}'.format(len(self.block_sizes) - i - 1)
                )
            else:
                # Normal decoder block
                inputs = self._decoding_block_layer(
                    inputs=inputs,
                    skip_inputs=skip_inputs[i],
                    filters=num_filters,
                    block_fn=self._residual_block,
                    blocks=1,
                    strides=self.block_strides[i + 1],
                    training=training,
                    name='decode_block_layer{}'.format(len(self.block_sizes) - i - 1)
                )

        # Final output layer (logits)
        inputs = self._output_block_layer(inputs=inputs, training=training)

        return inputs

    # ======================================================
    # OUTPUT LAYER
    # ======================================================
    def _output_block_layer(self, inputs, training):
        """
        Final prediction layer:
        BN + dropout + 1x1 conv → logits
        """

        inputs = BN_ReLU(inputs, training)

        # Dropout for regularization
        inputs = tf.layers.dropout(inputs, rate=0.5, training=training)

        # Final classification layer
        inputs = Conv3D(
            inputs=inputs,
            filters=self.num_classes,
            kernel_size=1,
            strides=1,
            use_bias=True
        )

        return tf.identity(inputs, 'output')

    # ======================================================
    # ENCODER BLOCK
    # ======================================================
    def _encoding_block_layer(self, inputs, filters, block_fn,
                              blocks, strides, training, name):
        """
        One encoder stage:
        - downsampling (optional)
        - residual blocks
        """

        def projection_shortcut(inputs):
            """
            Used when dimensions change (downsampling or channel expansion).
            Uses 1x1 Conv3D.
            """
            return Conv3D(
                inputs=inputs,
                filters=filters,
                kernel_size=1,
                strides=strides
            )

        # First block may downsample and adjust channels
        inputs = block_fn(
            inputs, filters, training, projection_shortcut, strides
        )

        # Remaining residual blocks (no downsampling)
        for _ in range(1, blocks):
            inputs = block_fn(
                inputs, filters, training, None, 1
            )

        return tf.identity(inputs, name)

    # ======================================================
    # DECODER BLOCK (STANDARD UPSAMPLING)
    # ======================================================
    def _decoding_block_layer(self, inputs, skip_inputs, filters,
                              block_fn, blocks, strides, training, name):
        """
        Decoder block:
        - Deconvolution upsampling
        - Skip connection addition
        - Residual refinement
        """

        # Upsample using transposed convolution
        inputs = Deconv3D(
            inputs=inputs,
            filters=filters,
            kernel_size=3,
            strides=strides
        )

        # Skip connection from encoder
        inputs = inputs + skip_inputs

        # Refinement residual blocks
        for _ in range(blocks):
            inputs = block_fn(inputs, filters, training, None, 1)

        return tf.identity(inputs, name)

    # ======================================================
    # DECODER BLOCK (ATTENTION-BASED UPSAMPLING)
    # ======================================================
    def _att_decoding_block_layer(self, inputs, skip_inputs, filters,
                                  block_fn, blocks, strides, training, name):
        """
        Decoder block with attention-guided upsampling.
        """

        def projection_shortcut(inputs):
            return Deconv3D(
                inputs=inputs,
                filters=filters,
                kernel_size=3,
                strides=strides
            )

        # Attention-based upsampling instead of plain deconv
        inputs = self._attention_block(
            inputs, filters, training, projection_shortcut, strides
        )

        # Skip connection
        inputs = inputs + skip_inputs

        # Residual refinement
        for _ in range(blocks):
            inputs = block_fn(inputs, filters, training, None, 1)

        return tf.identity(inputs, name)

    # ======================================================
    # RESIDUAL BLOCK
    # ======================================================
    def _residual_block(self, inputs, filters, training,
                        projection_shortcut, strides):
        """
        Standard ResNet-style residual block:

        Structure:
        BN → ReLU → Conv3D → BN → ReLU → Conv3D → Add(skip)
        """

        shortcut = inputs

        # Pre-activation
        inputs = BN_ReLU(inputs, training)

        # Adjust shortcut if needed
        if projection_shortcut is not None:
            shortcut = projection_shortcut(inputs)

        # Main convolution path
        inputs = Conv3D(
            inputs=inputs,
            filters=filters,
            kernel_size=3,
            strides=strides
        )

        inputs = BN_ReLU(inputs, training)

        inputs = Conv3D(
            inputs=inputs,
            filters=filters,
            kernel_size=3,
            strides=1
        )

        # Residual addition
        return inputs + shortcut

    # ======================================================
    # ATTENTION BLOCK
    # ======================================================
    def _attention_block(self, inputs, filters, training,
                         projection_shortcut, strides):
        """
        Residual block with multi-head attention instead of conv.

        Used to capture long-range spatial relationships in 3D volumes.
        """

        shortcut = inputs

        inputs = BN_ReLU(inputs, training)

        if projection_shortcut is not None:
            shortcut = projection_shortcut(inputs)

        # Decide attention type based on resolution
        layer_type = 'UP' if strides != 1 else 'SAME'

        # Apply 3D multi-head attention
        inputs = multihead_attention_3d(
            inputs,
            filters,
            filters,
            filters,
            1,
            training,
            layer_type
        )

        return inputs + shortcut

# Ref: https://github.com/zhengyang-wang/3D-Unet--Tensorflow