# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Causal RoboCasa belief state used by both offline replay and online eval.

The contract is intentionally narrow: online tokens may use task text, current
or past observations/proprio, and actions that have already been executed. They
must not use the current target action chunk, future observations, success
labels, or per-demo horizon oracle labels.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


TASK_MAX_STEPS = {
    "PnPCounterToCab": 500,
    "PnPCabToCounter": 500,
    "PnPCounterToSink": 700,
    "PnPSinkToCounter": 500,
    "PnPCounterToMicrowave": 600,
    "PnPMicrowaveToCounter": 500,
    "PnPCounterToStove": 500,
    "PnPStoveToCounter": 500,
    "OpenSingleDoor": 500,
    "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000,
    "CloseDoubleDoor": 700,
    "OpenDrawer": 500,
    "CloseDrawer": 500,
    "TurnOnStove": 500,
    "TurnOffStove": 500,
    "TurnOnSinkFaucet": 500,
    "TurnOffSinkFaucet": 500,
    "TurnSinkSpout": 500,
    "CoffeeSetupMug": 600,
    "CoffeeServeMug": 600,
    "CoffeePressButton": 300,
    "TurnOnMicrowave": 500,
    "TurnOffMicrowave": 500,
}


HARD_TASKS = {
    "OpenDoubleDoor",
    "CloseDoubleDoor",
    "PnPCounterToSink",
    "PnPCounterToMicrowave",
    "CoffeeSetupMug",
    "CoffeeServeMug",
}


@dataclass
class BeliefDebugState:
    time_prior: float
    phase_posterior: list[float]
    stale_score: float
    gripper_switch_recent: bool
    action_energy: float
    proprio_motion: float
    utility_weight: float


def is_v3_builder(builder_version: str | None) -> bool:
    version = (builder_version or "v1").lower()
    return version.startswith("v3") or "intervention" in version


def stable_unit_hash(text: str, salt: str = "") -> float:
    digest = hashlib.sha1(f"{salt}:{text}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:4], "little")
    return (value / float(2**32 - 1)) * 2.0 - 1.0


def clip_unit(values: np.ndarray, scale: float = 1.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if scale <= 0:
        scale = 1.0
    return np.clip(arr / float(scale), -1.0, 1.0).astype(np.float32, copy=False)


def _safe_array(value: Any, size: int | None = None) -> np.ndarray:
    if value is None:
        arr = np.zeros(0, dtype=np.float32)
    else:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if size is None:
        return arr
    out = np.zeros(size, dtype=np.float32)
    n = min(size, arr.size)
    if n:
        out[:n] = arr[:n]
    return out


def _extract_proprio(observation: dict[str, Any] | None, proprio: Any = None) -> np.ndarray:
    if proprio is not None:
        return _safe_array(proprio)
    if isinstance(observation, dict):
        if "proprio" in observation:
            return _safe_array(observation["proprio"])
        for key in ("robot_states", "robot0_robot_state", "state"):
            if key in observation:
                return _safe_array(observation[key])
    return np.zeros(0, dtype=np.float32)


def _task_name_from_text(command: str) -> str:
    text = command.lower()
    if "coffee" in text and "serve" in text:
        return "CoffeeServeMug"
    if "coffee" in text and "under" in text:
        return "CoffeeSetupMug"
    if "coffee" in text or "button on the coffee" in text:
        return "CoffeePressButton"
    if "microwave" in text and "start" in text:
        return "TurnOnMicrowave"
    if "microwave" in text and "stop" in text:
        return "TurnOffMicrowave"
    if "microwave door" in text and "close" in text:
        return "CloseSingleDoor"
    if "cabinet doors" in text and "open" in text:
        return "OpenDoubleDoor"
    if "cabinet doors" in text and "close" in text:
        return "CloseDoubleDoor"
    if "cabinet door" in text and "open" in text:
        return "OpenSingleDoor"
    if "drawer" in text and "open" in text:
        return "OpenDrawer"
    if "drawer" in text and "close" in text:
        return "CloseDrawer"
    if "sink" in text and "turn on" in text:
        return "TurnOnSinkFaucet"
    if "sink" in text and "turn off" in text:
        return "TurnOffSinkFaucet"
    if "spout" in text:
        return "TurnSinkSpout"
    if "stove" in text and "turn on" in text:
        return "TurnOnStove"
    if "stove" in text and "turn off" in text:
        return "TurnOffStove"
    return ""


def make_wrong_belief_tokens(
    tokens: np.ndarray,
    token_mask: np.ndarray | None = None,
    builder_version: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic causal negative belief from already-built tokens."""
    wrong = np.asarray(tokens, dtype=np.float32).copy()
    mask = (
        np.asarray(token_mask, dtype=np.float32).reshape(-1).copy()
        if token_mask is not None
        else (np.linalg.norm(wrong, axis=1) > 0).astype(np.float32)
    )
    if wrong.ndim != 2 or wrong.shape[0] == 0:
        return wrong, mask
    if is_v3_builder(builder_version):
        if wrong.shape[0] > 0:
            wrong[0, :6] = np.roll(wrong[0, :6], 2)
            wrong[0, 12:18] = 1.0 - np.clip(wrong[0, 12:18], 0.0, 1.0)
        if wrong.shape[0] > 3:
            wrong[3, :8] = 1.0 - np.clip(wrong[3, :8], 0.0, 1.0)
        if wrong.shape[0] > 4:
            wrong[4, :8] = np.roll(wrong[4, :8], 3)
        if wrong.shape[0] > 5:
            wrong[5, :12] = -wrong[5, :12]
        if wrong.shape[0] > 6:
            wrong[6] = np.roll(wrong[6], 11)
        return wrong, mask

    if wrong.shape[0] > 1:
        wrong[1] = np.roll(wrong[1], 7)
    if wrong.shape[0] > 5:
        wrong[5, 0:4] = -wrong[5, 0:4]
    return wrong, mask


class RoboCasaBeliefState:
    """Deterministic causal belief builder for RoboCasa.

    This v1 builder is deliberately small and auditable. It creates typed tokens
    from event posteriors, proprio/contact proxies, and already executed action
    history. Future action chunks are not accepted by the public update path.
    """

    def __init__(
        self,
        task_description: str = "",
        task_name: str | None = None,
        max_steps: int | None = None,
        stats: dict[str, Any] | None = None,
        mode: str = "online",
        builder_version: str = "v1",
        max_tokens: int = 8,
        feature_dim: int = 64,
        history: int = 16,
    ) -> None:
        self.task_description = task_description or ""
        self.task_name = task_name or _task_name_from_text(self.task_description)
        self.max_steps = int(max_steps or TASK_MAX_STEPS.get(self.task_name, 500))
        self.stats = stats or {}
        self.mode = mode
        self.builder_version = builder_version or "v1"
        self.max_tokens = int(max_tokens)
        self.feature_dim = int(feature_dim)
        self.history = int(history)
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.current_proprio = np.zeros(0, dtype=np.float32)
        self.prev_proprio = None
        self.proprio_history: deque[np.ndarray] = deque(maxlen=self.history)
        self.action_history: deque[np.ndarray] = deque(maxlen=self.history)
        self.gripper_history: deque[float] = deque(maxlen=self.history)
        self.last_gripper_action: float | None = None
        self.gripper_switch_count = 0
        self.grasp_events = 0
        self.release_events = 0
        self.operation_events = 0
        self.high_motion_steps = 0
        self.last_event_step = 0
        self.debug_state = BeliefDebugState(
            time_prior=0.0,
            phase_posterior=[1.0, 0.0, 0.0, 0.0, 0.0],
            stale_score=0.0,
            gripper_switch_recent=False,
            action_energy=0.0,
            proprio_motion=0.0,
            utility_weight=1.0,
        )

    def observe(self, observation: dict[str, Any] | None = None, proprio: Any = None) -> None:
        prop = _extract_proprio(observation, proprio)
        if prop.size:
            self.prev_proprio = self.current_proprio.copy() if self.current_proprio.size else None
            self.current_proprio = prop.astype(np.float32, copy=True)
            self.proprio_history.append(self.current_proprio.copy())
            if self.current_proprio.size:
                self.gripper_history.append(float(self.current_proprio[0]))

    def update_executed_action(self, action: Any) -> None:
        arr = _safe_array(action)
        if arr.size:
            # RoboCasa policy actions use the first 7 manipulation dimensions.
            action7 = arr[:7].astype(np.float32, copy=True)
            self.action_history.append(action7)
            motion_norm = float(np.linalg.norm(action7[:6])) if action7.size >= 6 else 0.0
            if motion_norm > 0.18:
                self.high_motion_steps += 1
                self.last_event_step = self.step_count
            if action7.size >= 7:
                gripper = float(action7[6])
                if self.last_gripper_action is not None and abs(gripper - self.last_gripper_action) > 0.15:
                    self.gripper_switch_count += 1
                    self.last_event_step = self.step_count
                    if self.last_gripper_action > 0.05 and gripper < -0.05:
                        self.grasp_events += 1
                    elif self.last_gripper_action < -0.05 and gripper > 0.05:
                        self.release_events += 1
                self.last_gripper_action = gripper
            if (not self._task_flags()["pnp"]) and motion_norm > 0.22:
                self.operation_events += 1
                self.last_event_step = self.step_count
        self.step_count += 1

    def tokens(self, mode: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        mode = (mode or self.mode or "online").lower()
        tokens = self._online_tokens()
        mask = np.zeros(self.max_tokens, dtype=np.float32)
        active_tokens = 8 if is_v3_builder(self.builder_version) else 7
        mask[: min(active_tokens, self.max_tokens)] = 1.0
        if mode in {"none", "zero"}:
            return np.zeros_like(tokens), np.zeros_like(mask)
        if mode in {"task_only", "task_static_only"}:
            task_tokens = np.zeros_like(tokens)
            if is_v3_builder(self.builder_version) and self.max_tokens > 7:
                task_tokens[7] = tokens[7]
                mask[:] = 0.0
                mask[7] = 1.0
            elif self.max_tokens > 6:
                task_tokens[6] = tokens[6]
                mask[:] = 0.0
                mask[6] = 1.0
            return task_tokens, mask
        if is_v3_builder(self.builder_version) and mode in {
            "progress_only",
            "action_history_only",
            "proprio_only",
            "recurrent_only",
        }:
            mode_to_index = {
                "progress_only": 0,
                "action_history_only": 1,
                "proprio_only": 2,
                "recurrent_only": 6,
            }
            idx = mode_to_index[mode]
            ablated_tokens = np.zeros_like(tokens)
            if self.max_tokens > idx:
                ablated_tokens[idx] = tokens[idx]
                mask[:] = 0.0
                mask[idx] = 1.0
            return ablated_tokens, mask
        if mode in {"shuffled", "wrong_phase"}:
            return make_wrong_belief_tokens(tokens, mask, self.builder_version)
        return tokens, mask

    def utility_weight(self) -> float:
        self._refresh_debug_state()
        return float(self.debug_state.utility_weight)

    def debug_dict(self) -> dict[str, Any]:
        self._refresh_debug_state()
        return {
            "builder_version": self.builder_version,
            "time_prior": self.debug_state.time_prior,
            "phase_posterior": self.debug_state.phase_posterior,
            "stale_score": self.debug_state.stale_score,
            "gripper_switch_recent": self.debug_state.gripper_switch_recent,
            "action_energy": self.debug_state.action_energy,
            "proprio_motion": self.debug_state.proprio_motion,
            "utility_weight": self.debug_state.utility_weight,
            "gripper_switch_count": self.gripper_switch_count,
            "grasp_events": self.grasp_events,
            "release_events": self.release_events,
            "operation_events": self.operation_events,
            "high_motion_steps": self.high_motion_steps,
            "last_event_age": self._last_event_age(),
            "subgoal_posterior_v3": self._subgoal_posterior_v3().tolist()
            if is_v3_builder(self.builder_version)
            else None,
        }

    def _online_tokens(self) -> np.ndarray:
        if is_v3_builder(self.builder_version):
            return self._online_tokens_v3()
        return self._online_tokens_v1()

    def _online_tokens_v1(self) -> np.ndarray:
        self._refresh_debug_state()
        tokens = np.zeros((self.max_tokens, self.feature_dim), dtype=np.float32)
        self._write_recurrent_summary(tokens[0])
        if self.max_tokens > 1:
            self._write_phase_posterior(tokens[1])
        if self.max_tokens > 2:
            self._write_action_history(tokens[2])
        if self.max_tokens > 3:
            self._write_proprio_motion(tokens[3])
        if self.max_tokens > 4:
            self._write_stale_recovery(tokens[4])
        if self.max_tokens > 5:
            self._write_uncertainty_gate(tokens[5])
        if self.max_tokens > 6:
            self._write_static_context(tokens[6])
        return tokens

    def _online_tokens_v3(self) -> np.ndarray:
        self._refresh_debug_state()
        tokens = np.zeros((self.max_tokens, self.feature_dim), dtype=np.float32)
        self._write_v3_subgoal_state(tokens[0])
        if self.max_tokens > 1:
            self._write_v3_action_memory(tokens[1])
        if self.max_tokens > 2:
            self._write_v3_proprio_contact(tokens[2])
        if self.max_tokens > 3:
            self._write_v3_completion_latch(tokens[3])
        if self.max_tokens > 4:
            self._write_v3_recovery_state(tokens[4])
        if self.max_tokens > 5:
            self._write_v3_long_horizon_gate(tokens[5])
        if self.max_tokens > 6:
            self._write_v3_recurrent_working_memory(tokens[6])
        if self.max_tokens > 7:
            self._write_v3_route_context(tokens[7])
        return tokens

    def _time_prior(self) -> float:
        return float(np.clip(self.step_count / max(float(self.max_steps), 1.0), 0.0, 1.0))

    def _action_matrix(self) -> np.ndarray:
        if not self.action_history:
            return np.zeros((0, 7), dtype=np.float32)
        return np.stack(list(self.action_history), axis=0).astype(np.float32, copy=False)

    def _recent_action_energy(self) -> float:
        actions = self._action_matrix()
        if actions.size == 0:
            return 0.0
        return float(np.clip(np.linalg.norm(actions[-min(4, len(actions)) :, :6], axis=1).mean() / 2.0, 0.0, 1.0))

    def _gripper_switch_recent(self) -> bool:
        actions = self._action_matrix()
        if len(actions) >= 2 and actions.shape[1] >= 7:
            grip = actions[-min(8, len(actions)) :, 6]
            if np.any(np.abs(np.diff(grip)) > 0.15):
                return True
        if len(self.gripper_history) >= 2:
            grip_state = np.asarray(self.gripper_history, dtype=np.float32)
            return bool(np.any(np.abs(np.diff(grip_state[-min(8, grip_state.size) :])) > 0.01))
        return False

    def _proprio_motion(self) -> float:
        if self.prev_proprio is None or self.current_proprio.size == 0:
            return 0.0
        n = min(7, self.current_proprio.size, self.prev_proprio.size)
        if n == 0:
            return 0.0
        return float(np.clip(np.linalg.norm(self.current_proprio[:n] - self.prev_proprio[:n]) / 1.0, 0.0, 1.0))

    def _stale_score(self) -> float:
        actions = self._action_matrix()
        action_energy = self._recent_action_energy()
        proprio_motion = self._proprio_motion()
        if len(actions) < 4:
            return 0.0
        repeated = 0.0
        recent = actions[-min(6, len(actions)) :, :6]
        if len(recent) >= 2:
            repeated = float(np.exp(-np.linalg.norm(np.diff(recent, axis=0), axis=1).mean()))
        stale = max(0.0, action_energy - proprio_motion) * 0.7 + repeated * 0.3
        return float(np.clip(stale, 0.0, 1.0))

    def _phase_posterior(self) -> np.ndarray:
        time_prior = self._time_prior()
        event_bonus = 0.12 if self._gripper_switch_recent() else 0.0
        motion_bonus = 0.08 * self._recent_action_energy()
        stale_penalty = 0.08 * self._stale_score()
        event_progress = float(np.clip(time_prior + event_bonus + motion_bonus - stale_penalty, 0.0, 1.0))
        centers = np.linspace(0.05, 0.95, 5, dtype=np.float32)
        logits = -((event_progress - centers) ** 2) / (2.0 * 0.16**2)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum() + 1e-8
        return probs.astype(np.float32)

    def _refresh_debug_state(self) -> None:
        phase = self._phase_posterior()
        action_energy = self._recent_action_energy()
        proprio_motion = self._proprio_motion()
        stale = self._stale_score()
        switch_recent = self._gripper_switch_recent()
        weight = 1.0
        if self.task_name in HARD_TASKS or self.task_name.startswith("PnP"):
            weight += 1.0
        if switch_recent:
            weight += 1.0
        if action_energy > 0.25:
            weight += 0.5
        if self._time_prior() > 0.35:
            weight += 0.5
        if stale > 0.45:
            weight += 1.0
        if is_v3_builder(self.builder_version):
            weight += 0.25 if self.step_count > 0 else 0.0
            weight += 0.5 if self._time_prior() > 0.2 else 0.0
            weight += 0.75 * self._unresolved_late_score()
            weight += 0.5 if self._last_event_age() > 0.25 else 0.0
            weight = float(np.clip(weight, 1.0, 5.0))
        else:
            weight = float(np.clip(weight, 1.0, 4.0))
        self.debug_state = BeliefDebugState(
            time_prior=self._time_prior(),
            phase_posterior=phase.tolist(),
            stale_score=stale,
            gripper_switch_recent=switch_recent,
            action_energy=action_energy,
            proprio_motion=proprio_motion,
            utility_weight=weight,
        )

    def _task_flags(self) -> dict[str, bool]:
        text = self.task_description.lower()
        task = self.task_name or _task_name_from_text(text)
        return {
            "pnp": task.startswith("PnP") or bool(re.search(r"\bpick\b|\bplace\b", text)),
            "open": task.startswith("Open") or bool(re.search(r"\bopen\b", text)),
            "close": task.startswith("Close") or bool(re.search(r"\bclose\b", text)),
            "turn_on": task.startswith("TurnOn") or bool(re.search(r"\bturn on\b|\bstart\b", text)),
            "turn_off": task.startswith("TurnOff") or bool(re.search(r"\bturn off\b|\bstop\b", text)),
            "press": task == "CoffeePressButton" or bool(re.search(r"\bpress\b", text)),
            "coffee": "Coffee" in task or "coffee" in text,
            "sink": "Sink" in task or "sink" in text,
            "stove": "Stove" in task or "stove" in text,
            "microwave": "Microwave" in task or "microwave" in text,
            "door": "Door" in task or "door" in text or "cabinet" in text,
            "drawer": "Drawer" in task or "drawer" in text,
            "double": "Double" in task or "doors" in text,
            "hard": task in HARD_TASKS or task.startswith("PnP"),
        }

    def _last_event_age(self) -> float:
        return float(np.clip((self.step_count - self.last_event_step) / max(float(self.max_steps), 1.0), 0.0, 1.0))

    def _completion_latches_v3(self) -> np.ndarray:
        flags = self._task_flags()
        time_prior = self._time_prior()
        last_gripper = 0.0 if self.last_gripper_action is None else self.last_gripper_action
        grasp_proxy = float(np.clip(self.grasp_events + (1.0 if last_gripper < -0.05 else 0.0), 0.0, 1.0))
        release_proxy = float(np.clip(self.release_events + (1.0 if self.release_events > 0 else 0.0), 0.0, 1.0))
        operation_proxy = float(np.clip(self.operation_events / 6.0, 0.0, 1.0))
        approach_proxy = float(np.clip(time_prior * 2.0 + self.high_motion_steps / 24.0, 0.0, 1.0))
        if flags["pnp"]:
            complete = float(np.clip(0.35 * grasp_proxy + 0.45 * release_proxy + 0.2 * (time_prior > 0.65), 0.0, 1.0))
        elif flags["open"] or flags["close"] or flags["turn_on"] or flags["turn_off"] or flags["press"]:
            complete = float(np.clip(0.55 * operation_proxy + 0.25 * (time_prior > 0.55) + 0.2 * approach_proxy, 0.0, 1.0))
        else:
            complete = float(np.clip(0.4 * operation_proxy + 0.4 * time_prior + 0.2 * approach_proxy, 0.0, 1.0))
        return np.asarray(
            [
                approach_proxy,
                grasp_proxy,
                release_proxy,
                operation_proxy,
                complete,
                float(self.gripper_switch_count > 0),
                float(self.high_motion_steps > 4),
                float(self._last_event_age() < 0.12),
            ],
            dtype=np.float32,
        )

    def _unresolved_late_score(self) -> float:
        latches = self._completion_latches_v3()
        time_prior = self._time_prior()
        unresolved = 1.0 - float(latches[4])
        return float(np.clip(unresolved * max(0.0, time_prior - 0.35) / 0.65, 0.0, 1.0))

    def _subgoal_posterior_v3(self) -> np.ndarray:
        flags = self._task_flags()
        time_prior = self._time_prior()
        latches = self._completion_latches_v3()
        stale = self._stale_score()
        centers = np.asarray([0.08, 0.22, 0.42, 0.62, 0.82, 0.65], dtype=np.float32)
        logits = -((time_prior - centers) ** 2) / (2.0 * 0.16**2)
        if flags["pnp"]:
            logits[0] += 0.4 * (1.0 - latches[0])
            logits[1] += 1.0 * (1.0 - latches[1])
            logits[2] += 0.8 * latches[1] * (1.0 - latches[2])
            logits[3] += 1.0 * latches[1] * (1.0 - latches[2])
            logits[4] += 0.7 * latches[2]
        else:
            logits[0] += 0.4 * (1.0 - latches[0])
            logits[1] += 0.5 * (1.0 - latches[3])
            logits[2] -= 0.3
            logits[3] += 1.2 * (1.0 - latches[3])
            logits[4] += 0.7 * latches[3]
        logits[5] += 1.5 * stale + 0.8 * self._unresolved_late_score()
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum() + 1e-8
        return probs.astype(np.float32)

    def _write_v3_subgoal_state(self, out: np.ndarray) -> None:
        posterior = self._subgoal_posterior_v3()
        latches = self._completion_latches_v3()
        flags = self._task_flags()
        out[: posterior.size] = posterior
        out[6] = float(np.argmax(posterior)) / max(float(posterior.size - 1), 1.0)
        out[7] = self.debug_state.time_prior
        out[8] = float(flags["pnp"])
        out[9] = float(flags["open"])
        out[10] = float(flags["close"])
        out[11] = float(flags["turn_on"] or flags["turn_off"] or flags["press"])
        out[12 : 12 + latches.size] = latches
        out[24] = self._unresolved_late_score()
        out[25] = self.debug_state.stale_score
        out[26] = self.debug_state.utility_weight / 5.0

    def _write_v3_action_memory(self, out: np.ndarray) -> None:
        actions = self._action_matrix()
        if actions.size:
            last = actions[-1]
            mean = actions[-min(16, len(actions)) :].mean(axis=0)
            std = actions[-min(16, len(actions)) :].std(axis=0)
            out[0 : min(7, last.size)] = clip_unit(last[:7], scale=2.0)
            out[8 : 8 + min(7, mean.size)] = clip_unit(mean[:7], scale=2.0)
            out[16 : 16 + min(7, std.size)] = clip_unit(std[:7], scale=1.0)
        out[28] = self.debug_state.action_energy
        out[29] = float(np.clip(self.gripper_switch_count / 4.0, 0.0, 1.0))
        out[30] = float(np.clip(self.high_motion_steps / max(float(self.max_steps), 1.0), 0.0, 1.0))
        out[31] = self._last_event_age()
        out[32] = float(self.last_gripper_action or 0.0)
        out[33] = float(len(self.action_history) > 0)

    def _write_v3_proprio_contact(self, out: np.ndarray) -> None:
        if self.current_proprio.size:
            n = min(16, self.current_proprio.size)
            out[:n] = clip_unit(self.current_proprio[:n], scale=3.0)
        if self.prev_proprio is not None and self.current_proprio.size:
            n = min(16, self.current_proprio.size, self.prev_proprio.size)
            out[16 : 16 + n] = clip_unit(self.current_proprio[:n] - self.prev_proprio[:n], scale=1.0)
        out[40] = self.debug_state.proprio_motion
        out[41] = self.debug_state.action_energy
        out[42] = float(self.current_proprio[0]) if self.current_proprio.size else 0.0
        out[43] = float(self.last_gripper_action or 0.0)
        out[44] = float(len(self.proprio_history) > 0)

    def _write_v3_completion_latch(self, out: np.ndarray) -> None:
        latches = self._completion_latches_v3()
        out[: latches.size] = latches
        out[8] = float(np.clip(self.grasp_events / 2.0, 0.0, 1.0))
        out[9] = float(np.clip(self.release_events / 2.0, 0.0, 1.0))
        out[10] = float(np.clip(self.operation_events / 12.0, 0.0, 1.0))
        out[11] = float(np.clip(self.gripper_switch_count / 4.0, 0.0, 1.0))
        out[12] = float(np.clip(self.high_motion_steps / 40.0, 0.0, 1.0))
        out[13] = self._last_event_age()
        out[14] = self.debug_state.time_prior
        out[15] = self._unresolved_late_score()

    def _write_v3_recovery_state(self, out: np.ndarray) -> None:
        actions = self._action_matrix()
        repeated = 0.0
        if len(actions) >= 2:
            recent = actions[-min(8, len(actions)) :, :6]
            repeated = float(np.exp(-np.linalg.norm(np.diff(recent, axis=0), axis=1).mean()))
        energy_motion_gap = max(0.0, self.debug_state.action_energy - self.debug_state.proprio_motion)
        recovery_pressure = float(np.clip(0.45 * self.debug_state.stale_score + 0.35 * energy_motion_gap + 0.2 * self._unresolved_late_score(), 0.0, 1.0))
        out[0] = self.debug_state.stale_score
        out[1] = energy_motion_gap
        out[2] = repeated
        out[3] = self._last_event_age()
        out[4] = recovery_pressure
        out[5] = self.debug_state.time_prior
        out[6] = float(self.debug_state.gripper_switch_recent)
        out[7] = float(self._task_flags()["hard"])

    def _write_v3_long_horizon_gate(self, out: np.ndarray) -> None:
        posterior = self._subgoal_posterior_v3()
        entropy = -float(np.sum(posterior * np.log(posterior + 1e-8))) / math.log(float(posterior.size))
        time_prior = self.debug_state.time_prior
        bins = np.asarray([time_prior < 0.2, 0.2 <= time_prior < 0.4, 0.4 <= time_prior < 0.6, 0.6 <= time_prior < 0.8, time_prior >= 0.8], dtype=np.float32)
        out[: bins.size] = bins
        out[8] = entropy
        out[9] = 1.0 - entropy
        out[10] = self._unresolved_late_score()
        out[11] = self.debug_state.utility_weight / 5.0
        out[12] = float(self.max_steps) / 1000.0
        out[13] = float(len(self.action_history) > 0)
        out[14] = float(self.current_proprio.size > 0)
        out[15] = self.debug_state.stale_score

    def _write_v3_recurrent_working_memory(self, out: np.ndarray) -> None:
        self._write_recurrent_summary(out)
        latches = self._completion_latches_v3()
        posterior = self._subgoal_posterior_v3()
        out[48 : 48 + min(8, latches.size)] = latches[:8]
        out[56 : 56 + min(6, posterior.size)] = posterior[:6]

    def _write_v3_route_context(self, out: np.ndarray) -> None:
        flags = self._task_flags()
        names = [
            "pnp",
            "open",
            "close",
            "turn_on",
            "turn_off",
            "press",
            "coffee",
            "sink",
            "stove",
            "microwave",
            "door",
            "drawer",
            "double",
            "hard",
        ]
        for i, name in enumerate(names):
            out[i] = float(flags[name])
        out[16] = float(self.max_steps) / 1000.0
        out[17] = float(len(self.task_description.split())) / 32.0
        out[18] = float(self.task_name in HARD_TASKS)

    def _write_recurrent_summary(self, out: np.ndarray) -> None:
        out[:8] = np.asarray(
            [
                self.debug_state.time_prior,
                self.debug_state.action_energy,
                self.debug_state.proprio_motion,
                self.debug_state.stale_score,
                1.0 if self.debug_state.gripper_switch_recent else 0.0,
                len(self.action_history) / max(float(self.history), 1.0),
                max(self.debug_state.phase_posterior),
                self.debug_state.utility_weight / 4.0,
            ],
            dtype=np.float32,
        )
        if self.current_proprio.size:
            n = min(16, self.current_proprio.size)
            out[8 : 8 + n] = clip_unit(self.current_proprio[:n], scale=3.0)
        actions = self._action_matrix()
        if actions.size:
            recent_mean = actions[-min(4, len(actions)) :].mean(axis=0)
            out[32 : 32 + min(7, recent_mean.size)] = clip_unit(recent_mean[:7], scale=2.0)

    def _write_phase_posterior(self, out: np.ndarray) -> None:
        phase = np.asarray(self.debug_state.phase_posterior, dtype=np.float32)
        out[: phase.size] = phase
        entropy = -float(np.sum(phase * np.log(phase + 1e-8))) / math.log(float(phase.size))
        out[8] = float(np.clip(entropy, 0.0, 1.0))
        out[9] = self.debug_state.time_prior
        out[10] = 1.0 if self.debug_state.gripper_switch_recent else 0.0
        out[11] = self.debug_state.action_energy
        out[12] = self.debug_state.proprio_motion
        out[13] = self.debug_state.stale_score

    def _write_action_history(self, out: np.ndarray) -> None:
        actions = self._action_matrix()
        if actions.size == 0:
            return
        last = actions[-1]
        mean = actions[-min(8, len(actions)) :].mean(axis=0)
        std = actions[-min(8, len(actions)) :].std(axis=0)
        out[0 : min(7, last.size)] = clip_unit(last[:7], scale=2.0)
        out[8 : 8 + min(7, mean.size)] = clip_unit(mean[:7], scale=2.0)
        out[16 : 16 + min(7, std.size)] = clip_unit(std[:7], scale=1.0)
        out[24] = self.debug_state.action_energy
        out[25] = 1.0 if self.debug_state.gripper_switch_recent else 0.0
        if len(actions) >= 2:
            out[26] = float(np.clip(np.linalg.norm(actions[-1, :6] - actions[-2, :6]) / 2.0, 0.0, 1.0))

    def _write_proprio_motion(self, out: np.ndarray) -> None:
        if self.current_proprio.size:
            n = min(16, self.current_proprio.size)
            out[:n] = clip_unit(self.current_proprio[:n], scale=3.0)
        if self.prev_proprio is not None and self.current_proprio.size:
            n = min(16, self.current_proprio.size, self.prev_proprio.size)
            out[16 : 16 + n] = clip_unit(self.current_proprio[:n] - self.prev_proprio[:n], scale=1.0)
        out[40] = self.debug_state.proprio_motion
        if self.current_proprio.size:
            out[41] = float(np.clip(self.current_proprio[0], -1.0, 1.0))

    def _write_stale_recovery(self, out: np.ndarray) -> None:
        out[0] = self.debug_state.stale_score
        out[1] = self.debug_state.action_energy
        out[2] = self.debug_state.proprio_motion
        out[3] = self.debug_state.time_prior
        out[4] = 1.0 if self.debug_state.gripper_switch_recent else 0.0
        out[5] = 1.0 if self.step_count > int(0.8 * self.max_steps) else 0.0
        out[6] = self.debug_state.utility_weight / 4.0

    def _write_uncertainty_gate(self, out: np.ndarray) -> None:
        phase = np.asarray(self.debug_state.phase_posterior, dtype=np.float32)
        entropy = -float(np.sum(phase * np.log(phase + 1e-8))) / math.log(float(phase.size))
        confidence = 1.0 - float(np.clip(entropy, 0.0, 1.0))
        out[0] = confidence
        out[1] = entropy
        out[2] = self.debug_state.utility_weight / 4.0
        out[3] = 1.0 if self.task_name in HARD_TASKS or self.task_name.startswith("PnP") else 0.0
        out[4] = 1.0 if len(self.action_history) > 0 else 0.0
        out[5] = 1.0 if self.current_proprio.size > 0 else 0.0

    def _write_static_context(self, out: np.ndarray) -> None:
        text = self.task_description.lower()
        task = self.task_name or _task_name_from_text(text)
        verbs = {
            "pick": r"\bpick\b|\bplace\b",
            "open": r"\bopen\b",
            "close": r"\bclose\b",
            "turn_on": r"\bturn on\b|\bstart\b",
            "turn_off": r"\bturn off\b|\bstop\b",
            "press": r"\bpress\b",
            "coffee": r"\bcoffee\b",
            "pnp": r"\bpick\b|\bplace\b",
        }
        for i, (_, pattern) in enumerate(verbs.items()):
            out[i] = 1.0 if re.search(pattern, text) else 0.0
        out[16] = stable_unit_hash(task, "task")
        out[17] = stable_unit_hash(text, "command")
        out[18] = TASK_MAX_STEPS.get(task, 500) / 1000.0
        out[19] = 1.0 if task in HARD_TASKS or task.startswith("PnP") else 0.0


def replay_episode_tokens(
    task_description: str,
    task_name: str | None,
    proprio: np.ndarray,
    actions: np.ndarray,
    max_tokens: int = 8,
    feature_dim: int = 64,
    max_steps: int | None = None,
    builder_version: str = "v1",
) -> list[dict[str, Any]]:
    builder = RoboCasaBeliefState(
        task_description=task_description,
        task_name=task_name,
        max_steps=max_steps,
        max_tokens=max_tokens,
        feature_dim=feature_dim,
        builder_version=builder_version,
    )
    rows = []
    num_steps = int(min(len(proprio), len(actions)))
    for frame_start in range(num_steps):
        builder.observe(proprio=proprio[frame_start])
        tokens, mask = builder.tokens("online")
        wrong_tokens, wrong_mask = builder.tokens("shuffled")
        weight = builder.utility_weight()
        pz_threshold = 1.5 if is_v3_builder(builder_version) else 2.0
        rows.append(
            {
                "frame_start": frame_start,
                "adapter_state_tokens": tokens,
                "adapter_state_token_mask": mask,
                "adapter_state_tokens_negative": wrong_tokens,
                "adapter_state_token_mask_negative": wrong_mask,
                "belief_utility_weight": weight,
                "adapter_state_positive_zero_weight": weight if weight >= pz_threshold else 0.0,
                "debug": builder.debug_dict(),
            }
        )
        builder.update_executed_action(actions[frame_start])
    return rows
