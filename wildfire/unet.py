"""U-Net architecture for pixel-level burn scar segmentation.

Described in Section V-A of the IEEE paper:
'Extending to U-Net: Pixel-Level Burn Scar Segmentation'.
"""
import tensorflow as tf
import numpy as np


def dice_coef(y_true, y_pred, smooth=1.0):
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, 'float32'))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, 'float32'))
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def build_unet(input_shape=(64, 64, 13)):
    """Builds a symmetric Encoder-Decoder U-Net with skip connections.
    
    Inputs:
        input_shape: (H, W, C), defaults to (64, 64, 13) for 10 Sentinel-2 bands + 3 fire indices.
    Returns:
        Compiled tf.keras.Model producing a (H, W, 1) probability mask.
    """
    inputs = tf.keras.Input(shape=input_shape, name='multispectral_input')

    # Encoder Stage 1
    c1 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    c1 = tf.keras.layers.BatchNormalization()(c1)
    c1 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c1)
    c1 = tf.keras.layers.BatchNormalization()(c1)
    p1 = tf.keras.layers.MaxPooling2D((2, 2))(c1)

    # Encoder Stage 2
    c2 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p1)
    c2 = tf.keras.layers.BatchNormalization()(c2)
    c2 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c2)
    c2 = tf.keras.layers.BatchNormalization()(c2)
    p2 = tf.keras.layers.MaxPooling2D((2, 2))(c2)

    # Bottleneck
    b = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p2)
    b = tf.keras.layers.BatchNormalization()(b)
    b = tf.keras.layers.Dropout(0.3)(b)
    b = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(b)
    b = tf.keras.layers.BatchNormalization()(b)

    # Decoder Stage 1 (Expansive + Skip Connection from Stage 2)
    u1 = tf.keras.layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(b)
    u1 = tf.keras.layers.concatenate([u1, c2])
    d1 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u1)
    d1 = tf.keras.layers.BatchNormalization()(d1)
    d1 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(d1)
    d1 = tf.keras.layers.BatchNormalization()(d1)

    # Decoder Stage 2 (Expansive + Skip Connection from Stage 1)
    u2 = tf.keras.layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(d1)
    u2 = tf.keras.layers.concatenate([u2, c1])
    d2 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u2)
    d2 = tf.keras.layers.BatchNormalization()(d2)
    d2 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(d2)
    d2 = tf.keras.layers.BatchNormalization()(d2)

    outputs = tf.keras.layers.Conv2D(1, (1, 1), activation='sigmoid', name='burn_scar_mask')(d2)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name='uttarakhand_wildfire_unet')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=bce_dice_loss,
        metrics=['accuracy', dice_coef]
    )
    return model
