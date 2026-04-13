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

# ── 数据筛选: 只保留 2.4m 望远镜数据 ──
# 去除 1m (M23)、GDC 望远镜数据、重复的 apophis_130204_I
DATA_FOLDER_FILTER_MAP = {
    "apophis_130218_302": "N",       # Apophis 2013/02-03, 宽波段 (无滤光片)
    "apophis_130204_all": "mixed",   # Apophis 2013/02/04, B+I 按文件编号分配
    "s9_140426_15":       "R",       # 土卫九 Phoebe 2014/04, R 波段
}
# apophis_130204_all 内按 FITS 编号区分滤光片 (与指导教师确认)
# YFwb030357 ~ YFwb030389: I 滤光片;  YFwb030390 ~ YFwb030430: B 滤光片
APOPHIS_204_FILTER_RANGES = {
    "I": (30357, 30389),
    "B": (30390, 30430),
}
FILTER_TYPES = ["N", "B", "I", "R"]  # 所有滤光片类别 (One-Hot 编码用)

# ── 训练超参数 ──
BATCH_SIZE = 128
MAX_EPOCHS = 500
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIMS = [256, 128, 64, 32]
DROPOUT_RATE = 0.1
ES_PATIENCE = 50
ES_MIN_DELTA = 1e-7
SCHEDULER_PATIENCE = 20
SCHEDULER_FACTOR = 0.5

# ── Ensemble 配置 ──
# 多种子集成: 降低单模型方差 (Breiman, 1996; Dietterich, 2000)
ENSEMBLE_SEEDS = [42, 123, 456, 789, 1024]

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
