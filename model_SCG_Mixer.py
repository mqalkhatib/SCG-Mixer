
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv3D, Conv2D, DepthwiseConv2D,
    Dense, Dropout, Reshape, LayerNormalization,
    GlobalAveragePooling2D, GlobalAveragePooling3D,
    Concatenate, Add, Multiply, Activation,
    Lambda
)
from tensorflow.keras.models import Model


# ============================================================
# 1. 3D Convolutional Feature Extraction
# ============================================================

def conv3d_block(x, filters, kernel, residual=False):

    shortcut = x

    x = Conv3D(filters, kernel, padding="same", activation="relu")(x)

    x = Conv3D(2*filters, kernel, padding="same", activation="relu")(x)

    if residual:
        if shortcut.shape[-1] != 2*filters:
            shortcut = Conv3D(2*filters, (1, 1, 1), padding="same")(shortcut)

        x = Add()([x, shortcut])

    return x


# ============================================================
# 2. Spectral-Spatial Feature Extraction
# ============================================================

def MS_FE(x, num_filters=4, residual=False, mix_dim=32):

    # Input: (B, H, W, Bands)
    x = Lambda(lambda t: tf.expand_dims(t, axis=-1))(x)

    # Spectral feature extraction
    x_spe = conv3d_block(x, num_filters, (1, 1, 3), residual)

    # Spatial feature extraction
    x_spa = conv3d_block(x, num_filters, (3, 3, 1), residual)

    # Joint spectral-spatial feature extraction
    x_ss = conv3d_block(x, num_filters, (3, 3, 3), residual)

    # Spectral conditioning descriptor
    # (B, num_filters)
    spectral_context = GlobalAveragePooling3D()(x_spe)

    # Concatenate the three feature branches
    x = Concatenate(axis=-1)([x_spe, x_spa, x_ss])

    # (B, H, W, Bands, 3*num_filters)
    # -> (B, H, W, Bands*3*num_filters)
    H, W, Bands, F = x.shape[1:]

    x = Reshape((int(H), int(W), int(Bands * F)))(x)

    # Channel compression before directional mixing
    x = Conv2D(mix_dim, (1, 1), padding="same", activation="gelu", name="feature_projection")(x)

    return x, spectral_context


# ============================================================
# 3. Cross-Directional Gated Mixing
# ============================================================

def CrossDirectionalGatedMixing(x, spectral_context, expand_factor=2, kernel_size=3):

    shortcut = x

    C = int(x.shape[-1])
    E = expand_factor * C

    # --------------------------------------------------------
    # Normalization and projection
    # --------------------------------------------------------

    x_norm = LayerNormalization(epsilon=1e-6)(x)

    # Separate content and gate representations
    content = Conv2D(E, (1, 1), padding="same")(x_norm)

    gate = Conv2D(E, (1, 1), padding="same")(x_norm)

    # --------------------------------------------------------
    # Horizontal and vertical feature extraction (Content Branch)
    # --------------------------------------------------------

    # Horizontal contextual features
    F_h = DepthwiseConv2D((1, kernel_size), padding="same")(content)

    F_h = Activation("gelu")(F_h)

    # Vertical contextual features
    F_v = DepthwiseConv2D((kernel_size, 1), padding="same")(content)

    F_v = Activation("gelu")(F_v)

    # --------------------------------------------------------
    # Cross-directional spatial gates
    # --------------------------------------------------------

    # Vertical context controls horizontal features
    G_h = DepthwiseConv2D((kernel_size, 1), padding="same")(gate)

    # Horizontal context controls vertical features
    G_v = DepthwiseConv2D((1, kernel_size), padding="same")(gate)

    # --------------------------------------------------------
    # Spectral-conditioned gate modulation
    # --------------------------------------------------------

    # Learn spectral channel weights
    S_h = Dense(E, activation="sigmoid")(spectral_context)

    S_v = Dense(E, activation="sigmoid")(spectral_context)

    # (B,E) -> (B,1,1,E)
    S_h = Reshape((1, 1, E))(S_h)
    S_v = Reshape((1, 1, E))(S_v)

    # Spectral context modulates the gate logits
    G_h = Multiply()([G_h, S_h])
    G_v = Multiply()([G_v, S_v])

    G_h = Activation("sigmoid")(G_h)
    G_v = Activation("sigmoid")(G_v)

    # --------------------------------------------------------
    # Cross-directional gated feature interaction
    # --------------------------------------------------------

    Y_h = Multiply()([F_h, G_h])
    Y_v = Multiply()([F_v, G_v])

    # Fuse directions
    Y = Add()([Y_h, Y_v])

    # Restore original channel dimension
    Y = Conv2D(C, (1, 1), padding="same")(Y)

    # Residual learning
    output = Add()([shortcut, Y])

    return output


# ============================================================
# 4. Complete MS-GateMix Model
# ============================================================

def SCG_Mixer(img_list, num_class=15, residual=True, num_filters=8, mix_dim=64, 
               expand_factor=2, conv_kernel_size=3):

    inputs = Input(shape=img_list.shape[1:])

    # Spectral-spatial feature extraction
    x, spectral_context = MS_FE(inputs, num_filters=num_filters, residual=residual, mix_dim=mix_dim)

    # Spectral-aware cross-directional mixing
    

    x = CrossDirectionalGatedMixing(x, spectral_context, expand_factor=expand_factor, 
                                        kernel_size=conv_kernel_size)

    # Classification
    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.3)(x)

    x = Dense(64, activation="gelu")(x)

    outputs = Dense(num_class, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="SCG_Mixer")

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
