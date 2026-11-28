"""Select opponent-action targets and measure next-token predictions."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as torch_functional

from opponent_style_probing.hand20_style_probe import find_hand21_positions


BLOCK4_RESIDUAL_HOOK = "blocks.4.hook_resid_post"
OPPONENT_ACTIONS = ("O:fold", "O:check", "O:call", "O:raise")
ACTION_SITUATIONS = ("opponent_first", "after_hero_call", "after_hero_raise")


@dataclass(frozen=True)
class ActionPredictions:
    losses: np.ndarray
    correct_probabilities: np.ndarray
    restricted_correct: np.ndarray


def find_next_opponent_targets(
    token_rows: np.ndarray,
    hand_token_id: int,
    opponent_action_ids: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Select the first opponent action after twenty complete hands."""

    hand21_positions = find_hand21_positions(token_rows, hand_token_id)
    predictor_positions = np.empty(len(token_rows), dtype=np.int32)
    target_ids = np.empty(len(token_rows), dtype=np.int64)
    for session_index, hand21_position in enumerate(hand21_positions):
        suffix = token_rows[session_index, int(hand21_position) :]
        action_offsets = np.flatnonzero(np.isin(suffix, opponent_action_ids))
        if not len(action_offsets):
            raise ValueError(f"Session {session_index} has no opponent action after hand 20")
        target_position = int(hand21_position + action_offsets[0])
        predictor_positions[session_index] = target_position - 1
        target_ids[session_index] = token_rows[session_index, target_position]
    return predictor_positions, target_ids


def action_situation_ids(
    token_rows: np.ndarray,
    predictor_positions: np.ndarray,
    hand_token_id: int,
    hero_call_id: int,
    hero_raise_id: int,
) -> np.ndarray:
    """Classify the complete visible prefix of the current hand."""

    preceding_ids = token_rows[np.arange(len(token_rows)), predictor_positions]
    token_to_situation = {
        hand_token_id: 0,
        hero_call_id: 1,
        hero_raise_id: 2,
    }
    unexpected_ids = sorted(set(preceding_ids.tolist()) - set(token_to_situation))
    if unexpected_ids:
        raise ValueError(f"Unexpected predictor tokens: {unexpected_ids}")
    return np.asarray([token_to_situation[int(token_id)] for token_id in preceding_ids], dtype=np.int64)


def restricted_action_probabilities(
    predictor_logits: np.ndarray,
    opponent_action_ids: tuple[int, ...],
) -> np.ndarray:
    selected_logits = torch.from_numpy(predictor_logits[:, opponent_action_ids]).to(torch.float64)
    probabilities = selected_logits.softmax(dim=1).numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("Opponent-action probabilities must be finite")
    return probabilities


def empirical_action_distributions(
    target_ids: np.ndarray,
    style_labels: np.ndarray,
    situation_ids: np.ndarray,
    reference_indices: np.ndarray,
    opponent_action_ids: tuple[int, ...],
    class_count: int,
    situation_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    action_lookup = {action_id: action_index for action_index, action_id in enumerate(opponent_action_ids)}
    action_indices = np.asarray([action_lookup[int(target_id)] for target_id in target_ids])
    counts = np.zeros((class_count, situation_count, len(opponent_action_ids)), dtype=np.int64)
    for session_index in reference_indices:
        counts[
            int(style_labels[session_index]),
            int(situation_ids[session_index]),
            int(action_indices[session_index]),
        ] += 1
    cell_totals = counts.sum(axis=2, keepdims=True)
    if np.any(cell_totals == 0):
        raise ValueError("Every style-by-situation reference cell must be nonempty")
    return counts / cell_totals, counts


def target_policy_cross_entropies(
    model_probabilities: np.ndarray,
    target_distributions: np.ndarray,
) -> np.ndarray:
    if model_probabilities.shape != target_distributions.shape:
        raise ValueError("Model and target distributions must have matching shapes")
    if np.any(model_probabilities <= 0):
        raise ValueError("Model probabilities must be positive")
    return -np.sum(target_distributions * np.log(model_probabilities), axis=-1)


def cross_style_situation_means(
    values: np.ndarray,
    source_labels: np.ndarray,
    situation_ids: np.ndarray,
    situation_count: int,
) -> np.ndarray:
    class_count = values.shape[0]
    means = np.full((class_count, class_count, situation_count), np.nan, dtype=np.float64)
    for source_style_id in range(class_count):
        for target_style_id in range(class_count):
            if source_style_id == target_style_id:
                continue
            for situation_id in range(situation_count):
                selected = (source_labels == source_style_id) & (
                    situation_ids == situation_id
                )
                if not np.any(selected):
                    raise ValueError("Every held-out source-by-situation cell must be nonempty")
                means[source_style_id, target_style_id, situation_id] = values[
                    target_style_id, selected
                ].mean()
    return means


def equal_cross_style_situation_mean(
    values: np.ndarray,
    source_labels: np.ndarray,
    situation_ids: np.ndarray,
    situation_count: int,
) -> float:
    means = cross_style_situation_means(
        values, source_labels, situation_ids, situation_count
    )
    return float(np.nanmean(means))


def stratified_cross_style_interval(
    values: np.ndarray,
    source_labels: np.ndarray,
    situation_ids: np.ndarray,
    situation_count: int,
    repetitions: int,
    random_seed: int,
) -> dict[str, float | int]:
    observed = equal_cross_style_situation_mean(
        values, source_labels, situation_ids, situation_count
    )
    random_generator = np.random.default_rng(random_seed)
    strata = [
        np.flatnonzero((source_labels == source_style_id) & (situation_ids == situation_id))
        for source_style_id in range(values.shape[0])
        for situation_id in range(situation_count)
    ]
    sampled_values = np.empty(repetitions, dtype=np.float64)
    for repetition_index in range(repetitions):
        sampled_indices = np.concatenate([
            random_generator.choice(stratum, size=len(stratum), replace=True)
            for stratum in strata
        ])
        sampled_values[repetition_index] = equal_cross_style_situation_mean(
            values[:, sampled_indices],
            source_labels[sampled_indices],
            situation_ids[sampled_indices],
            situation_count,
        )
    lower_bound, upper_bound = np.quantile(sampled_values, [0.025, 0.975])
    return {
        "mean": observed,
        "confidence_level": 0.95,
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "repetitions": repetitions,
    }


def extract_predictor_states_and_logits(
    model,
    token_rows: np.ndarray,
    predictor_positions: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract block-4 states and untouched logits without receiving style labels."""

    residual_width = int(model.cfg.d_model)
    vocabulary_size = int(model.cfg.d_vocab)
    predictor_states = np.empty((len(token_rows), residual_width), dtype=np.float32)
    predictor_logits = np.empty((len(token_rows), vocabulary_size), dtype=np.float32)
    model_device = next(model.parameters()).device

    with torch.inference_mode():
        for batch_start in range(0, len(token_rows), batch_size):
            batch_stop = min(batch_start + batch_size, len(token_rows))
            batch_positions = predictor_positions[batch_start:batch_stop]
            batch_length = int(batch_positions.max()) + 1
            batch_tokens = torch.from_numpy(
                np.asarray(token_rows[batch_start:batch_stop, :batch_length], dtype=np.int64)
            ).to(model_device)
            logits, activation_cache = model.run_with_cache(
                batch_tokens,
                names_filter=lambda hook_name: hook_name == BLOCK4_RESIDUAL_HOOK,
                return_type="logits",
            )
            batch_rows = torch.arange(batch_stop - batch_start, device=model_device)
            position_indices = torch.from_numpy(batch_positions.astype(np.int64)).to(model_device)
            predictor_states[batch_start:batch_stop] = (
                activation_cache[BLOCK4_RESIDUAL_HOOK][batch_rows, position_indices]
                .float()
                .cpu()
                .numpy()
            )
            predictor_logits[batch_start:batch_stop] = (
                logits[batch_rows, position_indices].float().cpu().numpy()
            )

    if not np.isfinite(predictor_states).all() or not np.isfinite(predictor_logits).all():
        raise ValueError("Extracted states and logits must be finite")
    return predictor_states, predictor_logits


def action_predictions(
    predictor_logits: np.ndarray,
    target_ids: np.ndarray,
    opponent_action_ids: tuple[int, ...],
) -> ActionPredictions:
    logits_tensor = torch.from_numpy(predictor_logits).float()
    targets_tensor = torch.from_numpy(target_ids).long()
    losses = torch_functional.cross_entropy(logits_tensor, targets_tensor, reduction="none").numpy()
    probabilities = logits_tensor.softmax(dim=1)
    row_indices = torch.arange(len(target_ids))
    correct_probabilities = probabilities[row_indices, targets_tensor].numpy()
    opponent_logits = predictor_logits[:, opponent_action_ids]
    restricted_ids = np.asarray(opponent_action_ids)[opponent_logits.argmax(axis=1)]
    return ActionPredictions(
        losses=losses,
        correct_probabilities=correct_probabilities,
        restricted_correct=restricted_ids == target_ids,
    )


def prediction_measurements(predictions: ActionPredictions) -> dict[str, float]:
    return {
        "full_vocabulary_cross_entropy": float(predictions.losses.mean()),
        "correct_action_probability": float(predictions.correct_probabilities.mean()),
        "restricted_opponent_action_accuracy": float(predictions.restricted_correct.mean()),
    }


def bootstrap_mean_difference(
    first_values: np.ndarray,
    second_values: np.ndarray,
    repetitions: int,
    random_seed: int,
) -> dict[str, float | int]:
    if first_values.shape != second_values.shape:
        raise ValueError("Paired measurements must have matching shapes")
    paired_differences = first_values - second_values
    random_generator = np.random.default_rng(random_seed)
    sampled_means = np.empty(repetitions, dtype=np.float64)
    for repetition_index in range(repetitions):
        sampled_indices = random_generator.integers(
            0,
            len(paired_differences),
            len(paired_differences),
        )
        sampled_means[repetition_index] = paired_differences[sampled_indices].mean()
    lower_bound, upper_bound = np.quantile(sampled_means, [0.025, 0.975])
    return {
        "mean_difference": float(paired_differences.mean()),
        "confidence_level": 0.95,
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "repetitions": repetitions,
    }
