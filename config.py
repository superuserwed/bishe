# -*- coding: utf-8 -*-
"""
项目全局配置：路径、超参数、可视化风格。
"""
import matplotlib

# ── 路径配置 ──
SAVE_DIR = "data"
MODEL_DIR = "models"
REAL_DATA_DIR = (
    r"C:\Users\ROG\Desktop\毕业设计"
    r"\StarDCR_ultra\StarDCR_ultra\AddBpRp2ReduceFile_2\single_file"
)

# ── 训练超参数 ──
BATCH_SIZE = 512
MAX_EPOCHS = 300
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIMS = [128, 64, 32]
DROPOUT_RATE = 0.2
ES_PATIENCE = 30
ES_MIN_DELTA = 1e-7
SCHEDULER_PATIENCE = 10
SCHEDULER_FACTOR = 0.5

# ── 数据划分 ──
VAL_SIZE = 0.15
TEST_SIZE = 0.15
RANDOM_SEED = 42

# ── 学术论文风格全局设置 ──
matplotlib.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})
