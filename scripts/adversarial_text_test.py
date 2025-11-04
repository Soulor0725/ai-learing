# 对抗/扰动测试脚本（文本分类 starter 项目）
#
# 功能：
# - 加载已有模型（默认 models/text_clf.joblib）
# - 对输入文本应用若干扰动策略：
#   - 同义词替换（基于 NLTK WordNet）
#   - 随机字符级扰动（插入/删除/替换/交换）
#   - 随机词删除
# - 评估原始文本与扰动文本在模型上的预测一致性与准确率下降
# - 打印按扰动强度的性能曲线以便观察模型鲁棒性
#
# 使用说明（在项目根目录运行）：
# 1. 安装额外依赖（如果尚未安装）：
#    pip install nltk textdistance
#    python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
#
# 2. 确保已训练并保存模型到 models/text_clf.joblib（与 starter 项目一致）。
#    若没有模型，可先运行： python -m src.train
#
# 3. 运行脚本：
#    python scripts/adversarial_text_test.py --n-samples 200 --seed 42
#
# 脚本会在终端输出每种扰动与不同强度下的原始准确率 / 扰动后准确率 / 预测一致率。
#
# 可扩展点：
# - 增加基于语义嵌入的替换（保持语义但改变表面形式）
# - 增加文本局部替换（句子级）或语言模型生成扰动
# - 将结果保存为 CSV 或可视化图表

import os
import argparse
import random
import copy
from typing import List, Callable, Tuple

import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
import textdistance

# 可选：需要 nltk 的 WordNet
try:
    from nltk.corpus import wordnet as wn
except Exception:
    wn = None


MODEL_PATH = os.environ.get("MODEL_PATH", "models/text_clf.joblib")

def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}. Run training first.")
    return joblib.load(path)

def synonym_replacement(text: str, n_replace: int = 1) -> str:
    """
    用同义词替换 n_replace 个随机词（尽量保留词性）
    需要 nltk.wordnet，可通过 nltk.download(...) 获取
    """
    if wn is None:
        return text
    words = text.split()
    if not words:
        return text
    indices = list(range(len(words)))
    random.shuffle(indices)
    replaced = 0
    for i in indices:
        word = words[i]
        # 忽略短词或包含非字母字符
        if len(word) <= 2 or not word.isalpha():
            continue
        synsets = wn.synsets(word)
        if not synsets:
            continue
        # 选第一个同义词集合并尝试找到不同的 lemma
        lemmas = synsets[0].lemmas()
        candidates = [l.name().replace('_', ' ') for l in lemmas if l.name().lower() != word.lower()]
        if not candidates:
            continue
        words[i] = random.choice(candidates)
        replaced += 1
        if replaced >= n_replace:
            break
    return " ".join(words)

def char_level_noise(text: str, prob: float = 0.05) -> str:
    """
    以每字符 prob 的概率进行随机字符扰动（删除/插入/替换/交换）
    """
    if not text:
        return text
    res = list(text)
    i = 0
    while i < len(res):
        if random.random() < prob:
            op = random.choice(["delete", "insert", "replace", "swap"])
            if op == "delete":
                res.pop(i)
                # don't increment i
                continue
            elif op == "insert":
                # 插入一个随机字符（简单英文小写或空格）
                res.insert(i, random.choice("abcdefghijklmnopqrstuvwxyz "))
                i += 1
            elif op == "replace":
                res[i] = random.choice("abcdefghijklmnopqrstuvwxyz ")
                i += 1
            elif op == "swap" and i + 1 < len(res):
                res[i], res[i + 1] = res[i + 1], res[i]
                i += 2
            else:
                i += 1
        else:
            i += 1
    return "".join(res)

def random_word_deletion(text: str, del_prob: float = 0.1) -> str:
    words = text.split()
    if not words:
        return text
    new_words = [w for w in words if random.random() > del_prob]
    # 保证至少保留一个词
    if not new_words:
        new_words = [random.choice(words)]
    return " ".join(new_words)

def apply_perturbation(texts: List[str], strategy: str, strength: float) -> List[str]:
    """
    strategy: 'syn', 'char', 'del', 'mixed'
    strength: 0..1 控制扰动强度
    """
    out = []
    for t in texts:
        if strategy == "syn":
            # 将 strength 映射为替换词数（最多替换 min(3, len_words//2)）
            n_words = max(1, len(t.split()))
            max_rep = min(3, max(1, n_words // 2))
            n_replace = max(1, int(round(max_rep * strength)))
            out.append(synonym_replacement(t, n_replace=n_replace))
        elif strategy == "char":
            # 将 strength 映射为每字符扰动概率（上限 0.3）
            prob = min(0.3, strength * 0.3)
            out.append(char_level_noise(t, prob=prob))
        elif strategy == "del":
            # 将 strength 映射为词删除概率（上限 0.5）
            p = min(0.5, strength * 0.5)
            out.append(random_word_deletion(t, del_prob=p))
        elif strategy == "mixed":
            # 混合：先同义词再字符扰动
            tmp = synonym_replacement(t, n_replace=max(1, int(round(2 * strength))))
            tmp = char_level_noise(tmp, prob=min(0.25, 0.2 * strength))
            tmp = random_word_deletion(tmp, del_prob=min(0.4, 0.3 * strength))
            out.append(tmp)
        else:
            out.append(t)
    return out

def sample_dataset(n_samples: int = 200, categories: List[str] = None, seed: int = 42):
    """
    从 20newsgroups（starter 项目使用）中抽样
    如果没有网络或数据，这里可改成读取本地 CSV
    """
    from src.data.loader import load_dataset
    df = load_dataset(subset="test", categories=categories)
    # 如果样本不足则用全部
    if n_samples >= len(df):
        return df
    return df.sample(n=n_samples, random_state=seed).reset_index(drop=True)

def evaluate_model_on_perturbations(model, texts: List[str], labels: List[int], strategies: List[str], strengths: List[float]) -> pd.DataFrame:
    rows = []
    orig_preds = model.predict(texts)
    orig_acc = accuracy_score(labels, orig_preds)
    for strat in strategies:
        for s in strengths:
            pert_texts = apply_perturbation(texts, strat, s)
            try:
                pert_preds = model.predict(pert_texts)
            except Exception as e:
                # 若模型因输入异常失败（例如非文本），记录并继续
                print(f"Prediction failed for strategy={strat}, strength={s}: {e}")
                pert_preds = [None] * len(pert_texts)
            # 过滤 None
            valid_mask = [p is not None for p in pert_preds]
            if any(valid_mask):
                acc = accuracy_score([labels[i] for i, v in enumerate(valid_mask) if v],
                                     [pert_preds[i] for i, v in enumerate(valid_mask) if v])
                # 预测一致率（与原始预测比较）
                agree = np.mean([1 if (orig_preds[i] == pert_preds[i]) else 0 for i in range(len(orig_preds)) if pert_preds[i] is not None])
            else:
                acc = float("nan")
                agree = float("nan")
            # 语义距离度量示例：平均 Levenshtein 相似度（字符级）
            lev_sim = np.mean([textdistance.levenshtein.normalized_similarity(t, pt) for t, pt in zip(texts, pert_texts)])
            rows.append({
                "strategy": strat,
                "strength": s,
                "orig_acc": orig_acc,
                "pert_acc": acc,
                "acc_drop": orig_acc - acc if not np.isnan(acc) else None,
                "agree_rate": agree,
                "avg_char_similarity": lev_sim,
                "n_samples": len(texts)
            })
    return pd.DataFrame(rows)

def pretty_print_df(df: pd.DataFrame):
    print(df.sort_values(["strategy", "strength"]).to_string(index=False, float_format=lambda x: f"{x:.3f}" if isinstance(x, float) and not np.isnan(x) else str(x)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=200, help="抽样测试样本数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--categories", type=str, default="", help="逗号分隔的类别（与 starter 项目一致），为空则使用默认全部")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.categories:
        categories = [c.strip() for c in args.categories.split(",")]
    else:
        categories = ["alt.atheism", "sci.space", "comp.graphics"]

    print("Loading model from:", args.model_path)
    model = load_model(args.model_path)

    print("Sampling dataset...")
    df = sample_dataset(n_samples=args.n_samples, categories=categories, seed=args.seed)
    texts = df["text"].fillna(""").tolist()
    labels = df["target"].tolist()

    strategies = ["syn", "char", "del", "mixed"]
    strengths = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]

    print(f"Evaluating on {len(texts)} samples, strategies={strategies}, strengths={strengths}")
    results = evaluate_model_on_perturbations(model, texts, labels, strategies, strengths)
    pretty_print_df(results)

    # 将结果保存为 CSV 方便后续分析
    out_path = "artifacts/adversarial_results.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results.to_csv(out_path, index=False)
    print("Saved results to", out_path)


if __name__ == "__main__":
    main()