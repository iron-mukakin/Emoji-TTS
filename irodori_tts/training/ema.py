"""フォーク拡張 (v2.80): モデルパラメータの指数移動平均 (EMA)。

レガシー train.py の EMAModel を v5 学習パイプラインへ移植したもの。学習中は
trainable なパラメータの平滑化コピー (shadow) を保持し、チェックポイント保存時に
bias correction を適用した推論用重みを ``<name>_ema.pt`` へ書き出す。本体の
チェックポイントには resume 用の状態 (:meth:`EMAModel.state_dict`) を併記する。

DDP ではメインプロセスのみが EMA を持つ（保存はメインプロセスだけが行うため、
他 rank の更新は不要で、追加の通信も発生しない）。
"""

from __future__ import annotations

import torch


class EMAModel:
    """モデルパラメータの指数移動平均を管理するクラス。
    推論品質向上のため、学習中の重みの平滑化コピーを保持する。"""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.step_count: int = 0  # bias correction 用ステップカウンタ
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().float()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step_count += 1
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    param.data.float(), alpha=1.0 - self.decay
                )

    def apply_shadow(self, model: torch.nn.Module) -> None:
        """EMAの重みをモデルに適用（チェックポイント保存用）。

        step_count > 0 の場合は bias correction を適用し、
        初期値への引きずりを除去した正確な EMA 値を書き込む。
        bias correction: corrected = shadow / (1 - decay^step_count)
        """
        if self.step_count > 0:
            correction = 1.0 - self.decay ** self.step_count
        else:
            correction = None  # update 未実施: shadowは初期値そのもの
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                if correction is not None:
                    corrected = self.shadow[name] / correction
                else:
                    corrected = self.shadow[name]
                param.data.copy_(corrected.to(param.dtype))

    def restore(self, model: torch.nn.Module) -> None:
        """学習用の元の重みに戻す"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow, "step_count": self.step_count}

    def load_state_dict(self, state: dict) -> None:
        self.decay = state["decay"]
        self.shadow = state["shadow"]
        # step_count は旧チェックポイントに存在しない場合がある（後方互換）
        self.step_count = int(state.get("step_count", 0))
