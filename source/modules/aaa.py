from itertools import combinations

import pandas as pd
from IPython.display import display

df = pd.read_csv("../result/ablation_raw_results_final.csv")

df = df.groupby(
    ["model", "relu", "maxpool", "full", "dense"]
).agg(
    parameters=("parameters", "first"),
    runs=("seed", "count"),
    val_loss_mean=("best_val_loss", "mean"),
    val_loss_std=("best_val_loss", "std"),
    val_acc_mean=("best_val_accuracy", "mean"),
    val_acc_std=("best_val_accuracy", "std"),
    epochs_mean=("total_epochs", "mean"),
    training_time_mean=("training_time", "mean"),
    training_time_std=("training_time", "std"),
    time_per_epoch_mean=("time_per_epoch", "mean"),
    time_per_epoch_std=("time_per_epoch", "std")
).reset_index()

factors = ["relu", "maxpool", "full", "dense"]
loss = "best_val_loss"

# 1. 모델별 순위와 학습 효율성
ranking = df.groupby("model").agg(
    loss_mean=(loss, "mean"),
    loss_std=(loss, "std"),
    val_accuracy_pct=("best_val_accuracy", lambda x: x.mean() * 100),
    training_time_sec=("training_time", "mean"),
    time_per_epoch_sec=("time_per_epoch", "mean"),
    best_epoch_mean=("best_epoch", "mean"),
).sort_values("loss_mean")

winner = ranking.index[0]
print("1. 모델 순위")
display(ranking.round(6))

# 2. 주효과: 같은 시드 안에서 1의 평균 손실 - 0의 평균 손실
main_effects = []
for factor in factors:
    means = df.groupby(["seed", factor])[loss].mean().unstack(factor)
    delta = means[1] - means[0]
    main_effects.append({
        "factor": factor,
        "loss_change": delta.mean(),
        "seed_std": delta.std(),
    })

print("2. 주효과")
display(pd.DataFrame(main_effects).round(6))

# 3. 상호작용: B가 1일 때의 A 효과 - B가 0일 때의 A 효과
interactions = []
for a, b in combinations(factors, 2):
    means = df.groupby(["seed", a, b])[loss].mean().unstack([a, b])
    effect_b0 = means[(1, 0)] - means[(0, 0)]
    effect_b1 = means[(1, 1)] - means[(0, 1)]
    delta = effect_b1 - effect_b0
    interactions.append({
        "A": a,
        "B": b,
        "A_effect_when_B_0": effect_b0.mean(),
        "A_effect_when_B_1": effect_b1.mean(),
        "interaction": delta.mean(),
        "seed_std": delta.std(),
    })

print("3. 두 요인 간 상호작용")
display(pd.DataFrame(interactions).round(6))

# 4. 1위 모델의 비트를 하나씩 뒤집고 같은 시드끼리 비교
loss_by_seed = df.pivot(index="seed", columns="model", values=loss)
winner_bits = winner.removeprefix("lenet_")
neighbors = []

for i, factor in enumerate(factors):
    flipped = str(1 - int(winner_bits[i]))
    other = f"lenet_{winner_bits[:i]}{flipped}{winner_bits[i + 1:]}"
    delta = loss_by_seed[other] - loss_by_seed[winner]
    neighbors.append({
        "changed_factor": factor,
        "model": other,
        "loss_increase": delta.mean(),
        "seeds_with_higher_loss": int((delta > 0).sum()),
    })

print(f"4. {winner}에서 요인 하나씩 변경")
display(pd.DataFrame(neighbors).sort_values("loss_increase", ascending=False).round(6))