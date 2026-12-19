"""猫の投稿1件で、いいね数を予測し、重みを1回更新する。

実行例　python examples/one_post.py
実験では1,562列、隠れ層32ユニット、AdamWを使った。
ここでは計算を手で追えるように、2列、隠れ層2ユニット、SGDを使う。
"""

import math

import torch
from torch import nn

# 実験の学習用507件から求めた log(1 + いいね数) の平均と標準偏差
MU = 3.3536119267113462
SIGMA = 1.986178815364822


def show_values(name, hidden, output):
    print(name)
    print(f"  隠れ層1個目 ({hidden[0, 0]:.6f}, {hidden[0, 1]:.6f})")
    print(f"  隠れ層2個目 ({hidden[1, 0]:.6f}, {hidden[1, 1]:.6f})")
    print(f"  出力層      ({output[0, 0]:.6f}, {output[0, 1]:.6f})")


def predict(model, x, target):
    h = model[:2](x)  # 線形変換してから、ReLUで負の値を0にする
    prediction = model[2](h).squeeze()
    loss = nn.functional.mse_loss(prediction, target)

    # 件数への変換は表示用。損失は標準化した尺度で計算する。
    z_hat = MU + SIGMA * prediction.item()
    likes = math.expm1(z_hat)  # exp(z_hat) − 1
    print(f"  隠れ層の出力 ({h[0].item():.6f}, {h[1].item():.6f})")
    print(f"  出力 {prediction.item():.6f}  二乗誤差 {loss.item():.6f}")
    print(f"  対数予測値 {z_hat:.6f}  予測いいね数 {likes:.6f} → {max(0, round(likes))}件")
    return loss


def main():
    # 架空の投稿「猫にベッドを買った。猫は箱で寝た。」の仮の採点と実測値
    x = torch.tensor([3.0, 1.0], dtype=torch.float64)  # オチ3、共感1
    z = math.log1p(80)
    target = torch.tensor((z - MU) / SIGMA, dtype=x.dtype)
    print(f"実測80件 → 対数 {z:.6f} → 標準化した正解 {target.item():.6f}")

    model = nn.Sequential(
        nn.Linear(2, 2, bias=False), nn.ReLU(), nn.Linear(2, 1, bias=False)
    ).double()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=x.dtype))
        model[2].weight.copy_(torch.tensor([[0.6, 0.2]], dtype=x.dtype))

    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    show_values("① 更新前の重み", model[0].weight, model[2].weight)
    optimizer.zero_grad()
    loss = predict(model, x, target)
    loss.backward()  # 各重みについて、損失を偏微分する
    show_values("② 勾配（各重みについての偏微分）", model[0].weight.grad, model[2].weight.grad)
    optimizer.step()  # 新しい重み = 今の重み − 0.05 × 勾配

    with torch.no_grad():
        show_values("③ 1回更新した後の重み", model[0].weight, model[2].weight)
        predict(model, x, target)
    print("同じ1件での変化です。未知の投稿での精度は別に確かめます。")


if __name__ == "__main__":
    main()
