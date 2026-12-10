"""フォーク拡張 (v2.80): valid loss を監視して学習を止める早期停止。

レガシー train.py の EarlyStopping を v5 学習パイプラインへ移植したもの。
判定だけを持ち、停止の適用（ループの打ち切り）は loop.Trainer が行う。validation の
loss は rank 間で共通（run_validation が reduce 済み）なので、各 rank が同じ入力から
同じ判定に至る。追加の通信は不要。
"""

from __future__ import annotations


class EarlyStopping:
    """valid lossを監視し、改善が見られない場合に学習を停止するクラス。

    Parameters
    ----------
    patience  : 悪化を何回連続で許容するか（1回 = valid_every step分の猶予）
    min_delta : この値以上悪化した場合のみ「悪化」とカウントする（微小な揺れを無視）
    mode      : 'min'(lossが小さいほど良い) / 'max'(accuracyなど大きいほど良い場合)
    """

    def __init__(self, patience: int = 3, min_delta: float = 0.0, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score: float | None = None
        self.best_step: int = 0
        self.should_stop = False

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < self.best_score - self.min_delta
        else:
            return score > self.best_score + self.min_delta

    def step(self, score: float, current_step: int) -> bool:
        """
        スコアを評価して早期停止すべきか判定する。
        Returns True if training should stop.
        """
        if self._is_improvement(score):
            self.best_score = score
            self.best_step = current_step
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return self.should_stop

    def status(self) -> str:
        return (
            f"EarlyStopping: best={self.best_score:.6f} at step={self.best_step} "
            f"patience={self.counter}/{self.patience}"
        )
