import numpy as np
from pickle import dump
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, LearningRateScheduler,EarlyStopping,TensorBoard,ReduceLROnPlateau
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Dense, Conv1D, Input, Reshape, Permute, Add, Flatten, BatchNormalization, Activation, Conv2D, Concatenate, Layer, Dropout, GlobalMaxPooling1D, GlobalAveragePooling1D, Lambda, Multiply, MultiHeadAttention, LayerNormalization
from tensorflow.keras import backend as K
from tensorflow.keras.regularizers import l2
from tensorflow import keras
import keras_tuner as kt
import sha256_run_0605 as kc
from time import time
import matplotlib.pyplot as plt
from numba import cuda
from sklearn.metrics import confusion_matrix
from tensorflow.keras.utils import Sequence
import optuna
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow_addons.optimizers import CyclicalLearningRate
# 然后就可以使用 tfa.optimizers.CyclicalLearningRate
bs = 10000
b = 1600
import optuna


wdir = './freshly_trained_nets/'
# 方法1：设置字体为系统支持的中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def cyclic_lr(num_epochs, high_lr, low_lr):
  res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr);
  return(res);

def get_step_size(batch_size, total_samples, cycle_epochs=10):
    """计算 CyclicalLearningRate 所需的 step_size"""
    steps_per_epoch = total_samples // batch_size
    return steps_per_epoch * cycle_epochs

def make_checkpoint(datei):
  res = ModelCheckpoint(datei, monitor='val_loss', save_best_only = True);
  return(res);


class MultiHeadSelfAttention(Layer):
    """多头自注意力层"""

    def __init__(self, num_filters, num_heads=8, dropout_rate=0.1):
        super(MultiHeadSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.num_filters = num_filters
        self.head_dim = num_filters // num_heads
        self.dropout_rate = dropout_rate

        self.wq = Dense(num_filters, use_bias=False)
        self.wk = Dense(num_filters, use_bias=False)
        self.wv = Dense(num_filters, use_bias=False)
        self.dense = Dense(num_filters, use_bias=False)
        self.dropout = Dropout(dropout_rate)

    def call(self, x, training=None):
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]

        # 投影
        q = self.wq(x)  # [batch, seq_len, num_filters]
        k = self.wk(x)
        v = self.wv(x)

        # 重塑为多头格式
        q = tf.reshape(q, [batch_size, seq_len, self.num_heads, self.head_dim])
        q = tf.transpose(q, [0, 2, 1, 3])  # [batch, num_heads, seq_len, head_dim]

        k = tf.reshape(k, [batch_size, seq_len, self.num_heads, self.head_dim])
        k = tf.transpose(k, [0, 2, 3, 1])  # [batch, num_heads, head_dim, seq_len]

        v = tf.reshape(v, [batch_size, seq_len, self.num_heads, self.head_dim])
        v = tf.transpose(v, [0, 2, 1, 3])  # [batch, num_heads, seq_len, head_dim]

        # 计算注意力分数
        attn_scores = tf.matmul(q, k) / tf.math.sqrt(tf.cast(self.head_dim, tf.float32))
        attn_weights = tf.nn.softmax(attn_scores, axis=-1)
        attn_weights = self.dropout(attn_weights, training=training)

        # 应用注意力
        attn_output = tf.matmul(attn_weights, v)
        attn_output = tf.transpose(attn_output, [0, 2, 1, 3])
        attn_output = tf.reshape(attn_output, [batch_size, seq_len, self.num_filters])

        # 最终投影
        output = self.dense(attn_output)

        return output




def make_resnet_with_attention(num_blocks=25, num_filters=32, num_outputs=25,
                               d1=64, d2=64, word_size=64, ks=3, depth=1,
                               reg_param=0.0001, final_activation='sigmoid',
                               use_attention=True, num_heads=4):
    # Input and preprocessing layers
    inp = Input(shape=(num_blocks * word_size * 2,))
    rs = Reshape((2 * num_blocks, word_size))(inp)
    perm = Permute((2, 1))(rs)

    # Initial conv
    conv0 = Conv1D(num_filters, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm)
    conv0 = BatchNormalization()(conv0)
    conv0 = Activation('relu')(conv0)

    # Residual blocks
    shortcut = conv0
    for i in range(depth):
        conv1 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut)
        conv1 = BatchNormalization()(conv1)
        conv1 = Activation('relu')(conv1)
        conv2 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(conv1)
        conv2 = BatchNormalization()(conv2)
        conv2 = Activation('relu')(conv2)
        shortcut = Add()([shortcut, conv2])

    # ========== 自注意力机制 ==========
    if use_attention:
        # 位置1：残差块后加注意力
        attention = MultiHeadAttention(num_heads=num_heads, key_dim=num_filters)(shortcut, shortcut)
        attention = Add()([shortcut, attention])  # 残差连接
        attention = LayerNormalization()(attention)  # 稳定训练
        feature_map = attention
    else:
        feature_map = shortcut
    # =================================

    # Prediction head
    flat1 = Flatten()(feature_map)
    dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(flat1)
    dense1 = BatchNormalization()(dense1)
    dense1 = Activation('relu')(dense1)
    dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Activation('relu')(dense2)
    out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense2)

    model = Model(inputs=inp, outputs=out)
    return model


class ChannelAttention1D(layers.Layer):
    """通道注意力模块（1D版本）"""
    def __init__(self, reduction_ratio=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        channels = input_shape[-1]
        self.shared_mlp = keras.Sequential([
            layers.Dense(channels // self.reduction_ratio, activation='relu'),
            layers.Dense(channels)
        ])

    def call(self, inputs):
        # 对于1D输入 [B, L, C]，池化在 L 维度上
        avg_pool = tf.reduce_mean(inputs, axis=1)  # [B, C]
        max_pool = tf.reduce_max(inputs, axis=1)   # [B, C]

        avg_out = self.shared_mlp(avg_pool)
        max_out = self.shared_mlp(max_pool)

        attention = tf.nn.sigmoid(avg_out + max_out)
        attention = tf.reshape(attention, [-1, 1, attention.shape[-1]])  # [B, 1, C]
        return inputs * attention

class SpatialAttention1D(layers.Layer):
    """空间注意力模块（1D版本）"""
    def __init__(self, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size

    def build(self, input_shape):
        # 1D卷积，输出通道为1
        self.conv = layers.Conv1D(1, self.kernel_size, padding='same', activation='sigmoid')

    def call(self, inputs):
        # 在通道维度上求平均和最大，得到 [B, L, 1]
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)

        concat = tf.concat([avg_pool, max_pool], axis=-1)  # [B, L, 2]
        attention = self.conv(concat)                     # [B, L, 1]
        return inputs * attention

class CBAM1D(layers.Layer):
    """CBAM模块（1D版本）"""
    def __init__(self, reduction_ratio=16, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.channel_attention = ChannelAttention1D(reduction_ratio)
        self.spatial_attention = SpatialAttention1D(kernel_size)

    def call(self, inputs):
        x = self.channel_attention(inputs)
        x = self.spatial_attention(x)
        return x


def make_resnet_with_cbam(num_blocks=25, num_filters=64, num_outputs=1, d1=64, d2=64,
                          word_size=64, ks=3, depth=1, reg_param=0.0001, final_activation='sigmoid'):
    """带CBAM注意力机制的ResNet"""

    inp = Input(shape=(num_blocks * word_size * 2,))
    rs = Reshape((2 * num_blocks, word_size))(inp)
    perm = Permute((2, 1))(rs)

    # Initial convolution
    conv0 = Conv1D(num_filters, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm)
    conv0 = BatchNormalization()(conv0)
    conv0 = Activation('swish')(conv0)

    # Residual blocks with CBAM
    shortcut = conv0
    for i in range(depth):
        conv1 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut)
        conv1 = BatchNormalization()(conv1)
        conv1 = Activation('swish')(conv1)

        conv2 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(conv1)
        conv2 = BatchNormalization()(conv2)

        # Apply CBAM attention
        #conv2 = cbam_block(conv2, reduction=8)
        x = CBAM1D(reduction_ratio=16, kernel_size=7)(conv2)
        shortcut = Add()([shortcut, conv2])
        shortcut = Activation('swish')(shortcut)

    # Prediction head
    flat1 = Flatten()(shortcut)
    dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(flat1)
    dense1 = BatchNormalization()(dense1)
    dense1 = Activation('swish')(dense1)

    dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Activation('swish')(dense2)

    out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense2)

    model = Model(inputs=inp, outputs=out)
    return model


def self_attention_1d(x, num_filters, head_dim, reg_param):
    """
    1D 自注意力模块

    Args:
        x: 输入张量 (batch, steps, filters)
        num_filters: 通道数
        head_dim: 注意力头维度（通常设为 num_filters // 4）
        reg_param: 正则化参数
    """
    # Q, K, V 变换
    query = Dense(head_dim, kernel_regularizer=l2(reg_param))(x)
    key = Dense(head_dim, kernel_regularizer=l2(reg_param))(x)
    value = Dense(num_filters, kernel_regularizer=l2(reg_param))(x)

    # 计算注意力分数
    scores = tf.matmul(query, key, transpose_b=True)
    scores = scores / tf.sqrt(tf.cast(head_dim, tf.float32))
    weights = tf.nn.softmax(scores, axis=-1)

    # 加权聚合
    attended = tf.matmul(weights, value)

    # 输出投影
    output = Dense(num_filters, kernel_regularizer=l2(reg_param))(attended)

    return output

def residual_block_with_attention(x, num_filters, ks, reg_param, attn_head_dim):
    shortcut = x

    # 卷积路径
    conv1 = Conv1D(num_filters, kernel_size=ks, padding='same',
                   kernel_regularizer=l2(reg_param))(x)
    conv1 = BatchNormalization()(conv1)
    conv1 = Activation('relu')(conv1)

    conv2 = Conv1D(num_filters, kernel_size=ks, padding='same',
                   kernel_regularizer=l2(reg_param))(conv1)
    conv2 = BatchNormalization()(conv2)

    # 自注意力路径：基于 conv2，但使用独立的分支
    attn = self_attention_1d(conv2, num_filters, attn_head_dim, reg_param)

    # 可选：添加 LayerNorm 稳定训练
    attn = LayerNormalization()(attn)

    # 融合：先融合 conv2 和 attn，再加 shortcut
    combined = Add()([conv2, attn])
    combined = Activation('relu')(combined)
    # 最后残差连接
    out = Add()([shortcut, combined])
    return out


def make_resnet_with_block_attention(num_blocks=25, num_filters=64, num_outputs=1,
                                     d1=64, d2=64, word_size=64, ks=3, depth=1,
                                     reg_param=0.0001, final_activation='sigmoid',
                                     attn_head_dim=2):
    # Input and preprocessing
    inp = Input(shape=(num_blocks * word_size * 2,))
    rs = Reshape((2 * num_blocks, word_size))(inp)
    perm = Permute((2, 1))(rs)

    # 初始卷积
    conv0 = Conv1D(num_filters, kernel_size=1, padding='same',
                   kernel_regularizer=l2(reg_param))(perm)
    conv0 = BatchNormalization()(conv0)
    conv0 = Activation('relu')(conv0)

    # 带注意力的残差块堆叠
    x = conv0
    for i in range(depth):
        x = residual_block_with_attention(x, num_filters, ks, reg_param, attn_head_dim)

    # 预测头
    flat1 = Flatten()(x)
    dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(flat1)
    dense1 = BatchNormalization()(dense1)
    dense1 = Activation('relu')(dense1)

    dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Activation('relu')(dense2)

    out = Dense(num_outputs, activation=final_activation,
                kernel_regularizer=l2(reg_param))(dense2)

    model = Model(inputs=inp, outputs=out)
    return model

def make_resnet(num_blocks=25, num_filters=64, num_outputs=1, d1=64, d2=64, word_size=64, ks=3, depth=1, reg_param=0.0001, final_activation='sigmoid'):
  # Input and preprocessing layers
  inp = Input(shape=(num_blocks * word_size*2,))
  rs = Reshape((2*num_blocks, word_size))(inp)
  perm = Permute((2, 1))(rs)
  # add a single residual layer that will expand the data to num_filters channels
  # this is a bit-sliced layer
  conv0 = Conv1D(num_filters, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm)
  conv0 = BatchNormalization()(conv0)
  conv0 = Activation('relu')(conv0)
  # add residual blocks
  shortcut = conv0
  for i in range(depth):
    conv1 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut)
    conv1 = BatchNormalization()(conv1)
    conv1 = Activation('relu')(conv1)
    conv2 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(conv1)
    conv2 = BatchNormalization()(conv2)
    conv2 = Activation('relu')(conv2)
    shortcut = Add()([shortcut, conv2])
  # add prediction head
  flat1 = Flatten()(shortcut)
  dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(flat1)
  dense1 = BatchNormalization()(dense1)
  dense1 = Activation('relu')(dense1)
  dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
  dense2 = BatchNormalization()(dense2)
  dense2 = Activation('relu')(dense2)
  out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense2)
  model = Model(inputs=inp, outputs=out)
  return(model)

def make_mlp(num_blocks=25, word_size=64,reg_param=10**-5):
  # Input and preprocessing layers

  model = keras.Sequential()
  model.add(Input(shape=(num_blocks * word_size * 2,)))
  model.add(Dense(3200, input_dim=3200, activation='relu', kernel_regularizer=l2(10 ** -5)))
  model.add(Dense(3200, activation='relu', kernel_regularizer=l2(10 ** -5)))
  model.add(Dense(3200, activation='relu', kernel_regularizer=l2(10 ** -5)))
  model.add(Dense(1, activation='sigmoid', kernel_regularizer=l2(10 ** -5)))
  return(model)
class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.dense_dim = dense_dim
        self.num_heads = num_heads
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim)
        self.dense_proj = keras.Sequential(
            [layers.Dense(dense_dim, activation="relu"),
             layers.Dense(embed_dim), ]
        )
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()

    def call(self, inputs, mask=None):
        if mask is not None:
            mask = mask[:, tf.newaxis, :]
        attention_output = self.attention(
            inputs, inputs, attention_mask=mask)
        proj_input = self.layernorm_1(inputs + attention_output)
        proj_output = self.dense_proj(proj_input)
        return self.layernorm_2(proj_input + proj_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "dense_dim": self.dense_dim,
        })
        return config

class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, input_dim, output_dim, **kwargs):
        super(PositionalEmbedding, self).__init__(**kwargs)
        self.token_embeddings = layers.Embedding(
            input_dim=input_dim, output_dim=output_dim)
        self.position_embeddings = layers.Embedding(
            input_dim=sequence_length, output_dim=output_dim)
        self.sequence_length = sequence_length
        self.input_dim = input_dim
        self.output_dim = output_dim

    def call(self, inputs):
        length = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_tokens = self.token_embeddings(inputs)
        embedded_positions = self.position_embeddings(positions)
        return embedded_tokens + embedded_positions

    def compute_mask(self, inputs, mask=None):
        return tf.math.not_equal(inputs, 0)

    def get_config(self):
        config = super(PositionalEmbedding, self).get_config()
        config.update({
            "output_dim": self.output_dim,
            "sequence_length": self.sequence_length,
            "input_dim": self.input_dim,
        })
        return config

def make_transformer(vocab_size = 2,sequence_length = 3200, embed_dim = 64,num_heads = 2,dense_dim = 256):
    inputs = keras.Input(shape=(None,), dtype="int64")
    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(inputs)
    x = TransformerEncoder(embed_dim, dense_dim, num_heads)(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.summary()
    return(model)


def SE_Block_1D(filters, reduction=16):
    """
    Squeeze-and-Excitation 通道注意力模块
    - filters: 输入特征图的通道数
    - reduction: 压缩比例，控制参数量
    """

    def se_block(x):
        # Squeeze: 全局平均池化，将每个通道压缩为一个标量
        se = GlobalAveragePooling1D()(x)  # shape: (batch, filters)

        # Excitation: 学习通道重要性权重
        se = Dense(filters // reduction, activation='relu')(se)
        se = Dense(filters, activation='sigmoid')(se)  # shape: (batch, filters)

        # 重塑为与x匹配的形状以便广播
        se = Reshape((1, filters))(se)  # shape: (batch, 1, filters)

        # Reweight: 对原特征图进行通道加权
        x = Multiply()([x, se])
        return x

    return se_block


def make_resnet_with_se(
        num_blocks=25, num_filters=64, num_outputs=25,
        d1=64, d2=64, word_size=64, ks=3, depth=1,
        reduction=16, se_position='after_block',  # 'after_block' 或 'inside_block'
        reg_param=0.0001, final_activation='sigmoid'
):
    """
    带SE通道注意力的残差网络
    - se_position: 'after_block' 在所有残差块后加SE，'inside_block' 在每个残差块内加SE
    """

    # ==================== 输入和预处理 ====================
    inp = Input(shape=(num_blocks * word_size * 2,))
    rs = Reshape((2 * num_blocks, word_size))(inp)
    perm = Permute((2, 1))(rs)  # shape: (batch, word_size, 2*num_blocks)

    # ==================== 初始卷积（扩展通道） ====================
    conv0 = Conv1D(num_filters, kernel_size=1, padding='same',
                   kernel_regularizer=l2(reg_param))(perm)
    conv0 = BatchNormalization()(conv0)
    conv0 = Activation('relu')(conv0)

    # ==================== 残差块 ====================
    shortcut = conv0

    if se_position == 'inside_block':
        # 方案：每个残差块内部都加SE模块
        for i in range(depth):
            conv1 = Conv1D(num_filters, kernel_size=ks, padding='same',
                           kernel_regularizer=l2(reg_param))(shortcut)
            conv1 = BatchNormalization()(conv1)
            conv1 = Activation('relu')(conv1)

            conv2 = Conv1D(num_filters, kernel_size=ks, padding='same',
                           kernel_regularizer=l2(reg_param))(conv1)
            conv2 = BatchNormalization()(conv2)

            # ⭐ 在残差块内部添加SE模块
            se = SE_Block_1D(num_filters, reduction)
            conv2 = se(conv2)

            conv2 = Activation('relu')(conv2)
            shortcut = Add()([shortcut, conv2])

    else:  # se_position == 'after_block' (默认)
        # 方案：所有残差块完成后，添加一个SE模块
        for i in range(depth):
            conv1 = Conv1D(num_filters, kernel_size=ks, padding='same',
                           kernel_regularizer=l2(reg_param))(shortcut)
            conv1 = BatchNormalization()(conv1)
            conv1 = Activation('relu')(conv1)

            conv2 = Conv1D(num_filters, kernel_size=ks, padding='same',
                           kernel_regularizer=l2(reg_param))(conv1)
            conv2 = BatchNormalization()(conv2)
            conv2 = Activation('relu')(conv2)
            shortcut = Add()([shortcut, conv2])

        # ⭐ 所有残差块完成后添加SE模块
        se = SE_Block_1D(num_filters, reduction)
        shortcut = se(shortcut)

    # ==================== 预测头 ====================
    flat1 = Flatten()(shortcut)

    dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(flat1)
    dense1 = BatchNormalization()(dense1)
    dense1 = Activation('relu')(dense1)

    dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Activation('relu')(dense2)

    out = Dense(num_outputs, activation=final_activation,
                kernel_regularizer=l2(reg_param))(dense2)

    model = Model(inputs=inp, outputs=out)
    return model


class ChunkedDataGenerator(Sequence):
    """
    分块数据生成器，适用于无法一次性加载到内存的超大数据集
    """

    def __init__(self, total_samples, batch_size, num_rounds, chunk_indices=None, fixed=False):
        self.total_samples = total_samples  # 总样本数，例如 10000000
        self.batch_size = batch_size  # 批次大小
        self.num_rounds = num_rounds # 特征维度
        self.fixed = fixed
        # chunk_indices 可以存储每个 batch 需要读取的文件路径或索引范围
        if self.fixed:
            # 固定模式：预先生成所有数据
            self.X_fixed, self.Y_fixed = kc.make_dataset(n=total_samples, Nr=num_rounds)
            self.indices = np.arange(total_samples)
        self.chunk_indices = chunk_indices if chunk_indices is not None else range(total_samples)

    def __len__(self):
        # 返回每个 epoch 的批次数量
        return int(np.ceil(self.total_samples / self.batch_size))

    def __getitem__(self, idx):
        """
        生成第 idx 个批次的数据
        """
        if self.fixed:
            # 从固定数据中取
            batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
            # 确保不越界
            batch_indices = batch_indices[batch_indices < len(self.X_fixed)]
            return self.X_fixed[batch_indices], self.Y_fixed[batch_indices]
        else:
            # 动态生成
            return kc.make_dataset(n=self.batch_size, Nr=self.num_rounds)
        '''
        #batch_indices = self.indices[idx * self.batch_size: (idx + 1) * self.batch_size]

        X_batch, Y_batch = kc.make_dataset(n=self.batch_size, Nr=self.num_rounds)
        return X_batch, Y_batch
        '''
    def on_epoch_end(self):
        """
        每个 epoch 结束后打乱数据顺序，防止模型过拟合
        """
        if self.fixed:
            np.random.shuffle(self.indices)


def train_ac_distinguisher(type, num_epochs, num_rounds, depth=1):
    # generate training and validation data
    '''
    X, Y = kc.make_dataset(n=10 ** 7, Nr=num_rounds)
    X_eval, Y_eval = kc.make_dataset(n=10 ** 6, Nr=num_rounds)
    X_test, Y_test = kc.make_dataset(n=1 * (10 ** 6), Nr=num_rounds)
    '''

    train_generator = ChunkedDataGenerator(total_samples=10 ** 6,batch_size=bs,num_rounds=num_rounds, fixed=False)
    val_generator = ChunkedDataGenerator(total_samples=10 ** 5,batch_size=bs,num_rounds=num_rounds, fixed=True)
    X_val, Y_val = kc.make_dataset(n=(10 ** 5), Nr=num_rounds)
    X_test, Y_test = kc.make_dataset(n=(10 ** 5), Nr=num_rounds)


    # 如果类别均衡但任务简单，不应全是0.5
    #create the network
    t0=time()
    if type == 'cbam':
        net = make_resnet_with_cbam(num_blocks=6, num_filters=64, num_outputs=1, d1=(b//25), d2=(b//25), word_size=(b//25), ks=5, depth=1, reg_param=0.0001, final_activation='sigmoid')
    elif type == 'se':
        net = make_resnet_with_se(
            num_blocks=25,
            num_filters=128,
            num_outputs=1,  # 二分类：真实Keccak vs 随机
            d1=(b//25),
            d2=(b//25),
            word_size=(b//25),
            ks=3,
            depth=25,  # depth可以设小一点配合SE
            reduction=16,  # SE压缩比例
            se_position='inside_block',  # 块后加SE
            reg_param=0.0001,
            final_activation='sigmoid'
        )
    elif type == 'self_attention':
        net = make_resnet_with_block_attention(num_blocks=25, num_filters=128, num_outputs=1, d1=(b//25), d2=(b//25), word_size=(b//25),
                                               ks=3, depth=25, reg_param=0.0001, final_activation='sigmoid',
                                               attn_head_dim=16)
    elif type == 'resnet':
        net = make_resnet(num_blocks=25, num_filters=128, num_outputs=1, d1=(b//25), d2=(b//25), word_size=(b//25), ks=3, depth=1,
                          reg_param=0.0001, final_activation='sigmoid')

    #net = make_resnet_with_attention(num_blocks=25, num_filters=64, num_outputs=1, d1=64, d2=64, word_size=64, ks=3, depth=1, reg_param=0.0001, final_activation='sigmoid', use_attention=True, num_heads=4)
    #net = make_transformer(vocab_size=64, sequence_length=50, embed_dim=64, num_heads=2, dense_dim=64)
    '''
    initial_learning_rate = 0.001
    decay_steps = 1000  # 每 decay_steps 步衰减
    decay_rate = 0.96

    optimizer = Adam(
        learning_rate=initial_learning_rate,
        decay=decay_rate / decay_steps,  # 旧版本的权重衰减方式
        clipnorm=1.0,  # 梯度裁剪
        clipvalue=0.5  # 梯度值裁剪
    )
    '''
    net.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    #set up model checkpoint

    earlypasuse = EarlyStopping(monitor="val_accuracy", patience=7, min_delta=0.0001, mode='max',
                                restore_best_weights=True, verbose=1)
    check = make_checkpoint(wdir +str(type)+ 'best' + str(num_rounds) + 'depth' + str(depth) + '.h5');
    # create learnrate schedule
    lr = LearningRateScheduler(cyclic_lr(50, 0.002, 0.0001));
    # lr = ReduceLROnPlateau(monitor='val_acc',factor=0.1,patience=4,min_lr=0.0001)
    tensorboard = TensorBoard(log_dir=wdir)
    callbacks_list = [earlypasuse, check, lr, tensorboard]
    # train and evaluate
    #h = net.fit(X, Y, epochs=num_epochs, batch_size=bs, shuffle=True,
    #            validation_data=(X_eval, Y_eval), callbacks=callbacks_list);
    h = net.fit(train_generator, validation_data=(X_val, Y_val), steps_per_epoch = len(train_generator), epochs=num_epochs, callbacks=callbacks_list);
    net.summary()

    t1 = time()

    bestval = np.max(h.history['val_accuracy'])
    t = (t1 - t0)
    print("Best validation accuracy: ", np.max(h.history['val_accuracy']));
    # model = keras.models.load_model(wdir+'best'+str(num_rounds)+'depth'+str(depth)+'.h5',custom_objects={'PositionalEmbedding':PositionalEmbedding})
    custom_objects = {'PositionalEmbedding': PositionalEmbedding, 'TransformerEncoder': TransformerEncoder}

    #model = tf.keras.models.load_model(wdir + str(type)+ 'best' + str(num_rounds) + 'depth' + str(depth) + '.h5', custom_objects=custom_objects)
    Y_prep = net.predict(X_test)
    print(Y_prep)
    y_pred = np.apply_along_axis(lambda x: 1 if x > 0.5 else 0, 1, Y_prep)
    print(y_pred)
    y_true = Y_test.reshape((1 * (10 ** 5),))
    print(y_true.shape)
    print(y_pred.shape)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    TPR = tp / (tp + fn)
    TNR = tn / (tn + fp)
    FPR = fp / (tn + fp)
    FNR = fn / (fn + tp)
    test_score = net.evaluate(X_test, Y_test)

    actual_epochs = len(h.history['loss'])
    f = open(r"keccak_result.txt", "a")
    f.write("num_round=" + str(num_rounds) + ":" + "\n")
    f.write("confusion_matrix: " + str(cm) + "\n")
    f.write("Best validation accuracy: " + str(bestval) + "\n")
    f.write("真阳率TPR=" + str(TPR) + "\n")
    f.write("真阴率TNR=" + str(TNR) + "\n")
    f.write("假阳率FPR=" + str(FPR) + "\n")
    f.write("假阴率FNR=" + str(FNR) + "\n")
    f.write("epoch: " + str(actual_epochs) + "\n")
    f.write("wall time per attack(in minutes):" + str(t) + "s" + "\n")
    f.close()
    # 打印出来
    history_dict = h.history
    fig = plt.figure()
    loss_values = history_dict["loss"]
    val_loss_values = history_dict["val_loss"]
    acc = history_dict["accuracy"]
    val_acc = history_dict["val_accuracy"]
    epochs = range(1, actual_epochs + 1)
    ax1 = fig.add_subplot(2, 1, 2)
    ax1.plot(epochs, loss_values, "r.-", label="训练损失")
    ax1.plot(epochs, val_loss_values, "b.-", label="验证损失")
    # ax1.set_title("Training and validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("loss")
    ax1.legend()
    ax2 = fig.add_subplot(2, 1, 1)
    ax2.plot(epochs, acc, "r.-", label="训练准确率")
    ax2.plot(epochs, val_acc, "b.-", label="验证准确率")
    # ax2.set_title("Training and validation accuracy")
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(wdir +str(type)+ 'best' + str(num_rounds) + '.pdf', dpi=300, transparent=True, bbox_inches="tight",
                pad_inches=0.0)
    plt.savefig(wdir +str(type)+ 'best' + str(num_rounds) + '.png', dpi=300)
    # plt.show()
    # save model
    return (net, h)




train_generator = ChunkedDataGenerator(total_samples=10 ** 6,batch_size=bs,num_rounds=3, fixed=False)
val_generator = ChunkedDataGenerator(total_samples=10 ** 5,batch_size=bs,num_rounds=3, fixed=True)
X_val, Y_val = kc.make_dataset(n=(10 ** 5), Nr=3)
X_test, Y_test = kc.make_dataset(n=(10 ** 5), Nr=3)
step_size = get_step_size(bs, 10**6, 10)
# ------------------------------
# 2. 定义目标函数 (封装模型构建、训练和评估)
# ------------------------------
def objective(trial):
    # --- 建议超参数 ---
    # 卷积核尺寸 (在残差块中使用)
    kernel_size = trial.suggest_categorical('kernel_size', [1, 3, 5, 7])
    # 周期学习率的上下界
    base_lr = trial.suggest_float('base_lr', 1e-5, 5e-4, log=True)  # 下限
    max_lr = trial.suggest_float('max_lr', 1e-3, 5e-3, log=True)  # 上限

    # L2正则化系数 (对数尺度)
    l2_reg = trial.suggest_float('l2_reg', 1e-6, 1e-3, log=True)

    # --- 构建模型 ---
    t0 = time()
    lr_schedule = CyclicalLearningRate(
        initial_learning_rate=base_lr,  # 下限
        maximal_learning_rate=max_lr,  # 上限
        step_size=step_size,  # 完整周期步数
        scale_fn=lambda x: 1.0,  # 标准三角波
        scale_mode='cycle'
    )
    net = make_resnet_with_cbam(num_blocks=6, num_filters=64, num_outputs=1, d1=(b // 25), d2=(b // 25),
                                    word_size=(b // 25), ks=kernel_size, depth=1, reg_param=l2_reg, final_activation='sigmoid')

    # 编译模型
    net.compile(optimizer=keras.optimizers.Adam(learning_rate=lr_schedule), loss='binary_crossentropy', metrics=['accuracy'])

    # --- 训练模型 (使用较少的epoch进行快速搜索) ---
    history = net.fit(train_generator, batch_size=bs, validation_data=(X_val, Y_val), steps_per_epoch=len(train_generator), epochs=10, verbose=0)


    # 返回验证集准确率作为优化目标 (最大化)
    val_accuracy = history.history['val_accuracy'][-1]
    return val_accuracy


# ====================== 4. 执行超参数优化 ======================
if __name__ == "__main__":
    # 创建Optuna研究
    study = optuna.create_study(
        direction='maximize',  # 最大化验证准确率
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,  # 前5次试验不剪枝
            n_warmup_steps=3,  # 前3个epoch不剪枝
            interval_steps=1  # 每个epoch检查一次
        )
    )

    # 运行优化，尝试20组参数
    study.optimize(objective, n_trials=20, timeout=None)

    # 输出结果
    print("\n" + "=" * 50)
    print("Optuna优化完成！")
    print("=" * 50)
    print(f"最佳验证准确率: {study.best_value:.4f}")
    print("\n最佳超参数组合:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # 可选：打印所有试验结果
    print("\n所有试验结果:")
    df = study.trials_dataframe()
    print(df[['number', 'value', 'params_base_lr', 'params_max_lr',
              'params_kernel_size', 'params_l2_reg']].head(10))
