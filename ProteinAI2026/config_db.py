import torch

# ===========================
# 路径配置
# ===========================
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
SUBMIT_TEMPLATE = "data/submit_template_v1.csv"

MODEL_PATH = "outputs/best_model.pt"
SUBMISSION_PATH = "outputs/submission.csv"

# ===========================
# 模型配置（DB优化版专用）
# ===========================
# 650M 基座，RTX 4060 8G 可跑
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
MAX_LENGTH = 384
NUM_LABELS = 500

# ===========================
# 基础训练参数
# 注：五折训练的 batch、epoch 等在 v3_train_5fold_db.py 里单独定义
# ===========================
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 1e-4
VALID_RATIO = 0.2
RANDOM_SEED = 42

# ===========================
# GPU
# ===========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"