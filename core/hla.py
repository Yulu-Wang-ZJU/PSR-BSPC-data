"""Retained HLA construction methods; historical I/O, training and plotting omitted."""
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import MultiHeadAttention
from .tfkan.layers import DenseKAN

class KANCNNContinuousPrediction:
    def __init__(self, csv_path, time_steps=50):
        """
        初始化连续预测模型

        参数:
        - csv_path: 数据文件路径
        - time_steps: 时间窗口大小
        """
        self.csv_path = csv_path
        self.time_steps = time_steps
        self.data = None
        self.X = None
        self.y = None
        self.scaler_X = None
        self.scaler_y = None
        self.model = None
        self.ae_model = None
        self.split_index = None
        self.points_known = 100
        self.X_scaled = None
        self.y_scaled = None

    def build_kan_cnn_model(self, input_dim):
        """
        构建KAN-CNN模型

        参数:
        - input_dim: 输入特征维度
        """

        class KAN_CNN(models.Model):
            def __init__(self, input_dim, filters=64, kernel_size=3, layer_units=64, num_heads=4):
                super(KAN_CNN, self).__init__()
                self.conv1 = layers.Conv1D(
                    filters, kernel_size, padding='same',
                    kernel_regularizer=regularizers.l2(0.00001)
                )
                self.conv2 = layers.Conv1D(
                    filters, kernel_size, padding='same',
                    kernel_regularizer=regularizers.l2(0.00001)
                )
                self.residual_conv = layers.Conv1D(filters, 1, padding='same')
                # self.pool = layers.GlobalAveragePooling1D()
                # LSTM，保留序列输出
                self.lstm = layers.LSTM(
                    layer_units,
                    return_sequences=True  # 保留时间维度输出
                )
                # 注意力层：多头自注意力
                self.attention = MultiHeadAttention(
                    num_heads=num_heads,
                    key_dim=layer_units,
                    dropout=0.1
                )
                # 全局平均池化，得到 (batch_size, units)
                self.global_pool = layers.GlobalAveragePooling1D()
                self.dense_kan1 = DenseKAN(layer_units)
                self.dense_kan2 = DenseKAN(1)

            def call(self, inputs):
                residual = self.residual_conv(inputs)
                x = self.conv1(inputs)
                x = self.conv2(x)
                x += residual
                # x = self.pool(x)
                # 先经过 LSTM 处理序列信息
                x = self.lstm(x)
                # 3) 自注意力，用于捕捉序列各时间步之间的全局依赖
                #   query, key, value 都是同一个 x，即自注意力
                x = self.attention(query=x, key=x, value=x)
                # 然后使用全局平均池化压缩时间维度
                x = self.global_pool(x)
                x = self.dense_kan1(x)
                return self.dense_kan2(x)

        # 创建模型
        self.model = KAN_CNN(input_dim)

        # 构建模型
        self.model.build(input_shape=(None, self.time_steps, input_dim))

        # 编译模型
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mean_squared_error'
        )

        # 打印模型摘要
        # Model summary is available to callers through self.model.summary().
