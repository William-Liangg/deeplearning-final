"""Test whether opponent-style component replacement directionally steers predictions."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import torch

from opponent_style_probing.hand20_style_probe import (
    checkpoint_identity,
    make_session_partition,
    read_vocabulary,
)
from opponent_style_probing.leace_opponent_action_intervention import (
    ResidualStateIntervention,
    all_measurement_numbers_finite,
    intervention_from_leace,
    intervention_from_random_projection,
)
from opponent_style_probing.leace_style_transformation import (
    OrthogonalEraser,
    component_prototypes,
    fit_leace,
    leace_components,
    orthogonal_components,
    train_style_classifier,
    transform_with_leace,
    transformation_rank,
)
from opponent_style_probing.opponent_action_prediction import (
    ACTION_SITUATIONS,
    BLOCK4_RESIDUAL_HOOK,
    OPPONENT_ACTIONS,
    action_situation_ids,
    cross_style_situation_means,
    empirical_action_distributions,
    equal_cross_style_situation_mean,
    extract_predictor_states_and_logits,
    find_next_opponent_targets,
    restricted_action_probabilities,
    stratified_cross_style_interval,
    target_policy_cross_entropies,
)
from training.train import load_checkpoint


OUTER_SPLIT_SEED = 0
INNER_SPLIT_SEED = 30
SHUFFLE_SEED = 31
RANDOM_CONTROL_SEEDS = tuple(range(32, 42))
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPETITIONS = 1000
HOOK_TOLERANCE = 1e-4
NUMERICAL_TOLERANCE = 1e-8
CHECKPOINT_PATH = Path("training/checkpoints/seed0/step_008439.pt")
TOKEN_PATH = Path("data/full/val_tokens.npy")
STYLE_PATH = Path("data/full/val_styles.npy")
VOCABULARY_PATH = Path("data/full/vocab.json")
MEASUREMENT_PATH = Path(
    "opponent_style_probing/measurements/counterfactual_style_component_seed0.json"
)


@dataclass(frozen=True)
class InnerPartition:
    prototype_indices: np.ndarray
    behavior_indices: np.ndarray


@dataclass(frozen=True)
class PatchCondition:
    intervention: ResidualStateIntervention
    prototypes: np.ndarray


@dataclass(frozen=True)
class PatchOutcome:
    probabilities: np.ndarray
    effects: np.ndarray
    probe_target_probability_changes: np.ndarray
    probe_target_predictions: np.ndarray


def make_inner_partition(
    fitting_indices: np.ndarray,
    style_labels: np.ndarray,
    situation_ids: np.ndarray,
    random_seed: int,
) -> InnerPartition:
    random_generator = np.random.default_rng(random_seed)
    prototype_groups: list[np.ndarray] = []
    behavior_groups: list[np.ndarray] = []
    for style_id in np.unique(style_labels):
        for situation_id in np.unique(situation_ids):
            cell_indices = fitting_indices[
                (style_labels[fitting_indices] == style_id)
                & (situation_ids[fitting_indices] == situation_id)
            ]
            if len(cell_indices) < 2:
                raise ValueError("Every fitting style-by-situation cell needs at least two sessions")
            shuffled_indices = random_generator.permutation(cell_indices)
            midpoint = len(shuffled_indices) // 2
            prototype_groups.append(shuffled_indices[:midpoint])
            behavior_groups.append(shuffled_indices[midpoint:])
    prototype_indices = np.sort(np.concatenate(prototype_groups))
    behavior_indices = np.sort(np.concatenate(behavior_groups))
    if np.intersect1d(prototype_indices, behavior_indices).size:
        raise AssertionError("Internal fitting halves overlap")
    if not np.array_equal(
        np.sort(np.concatenate((prototype_indices, behavior_indices))),
        np.sort(fitting_indices),
    ):
        raise AssertionError("Internal fitting halves must partition every fitting session")
    return InnerPartition(prototype_indices, behavior_indices)


def patch_state_values(
    state_values: np.ndarray,
    intervention: ResidualStateIntervention,
    replacement_rows: np.ndarray,
) -> np.ndarray:
    if state_values.shape != replacement_rows.shape:
        raise ValueError("States and replacement rows must have matching shapes")
    centered_values = np.asarray(state_values, dtype=np.float64) - intervention.center
    components = centered_values @ intervention.coordinate_encoder @ intervention.state_decoder
    return np.asarray(state_values, dtype=np.float64) + intervention.displacement_scale * (
        replacement_rows - components
    )


def edit_states_with_replacements(
    residual_states: torch.Tensor,
    predictor_positions: torch.Tensor,
    replacement_rows: np.ndarray,
    intervention: ResidualStateIntervention,
) -> torch.Tensor:
    """Edit selected states using numeric replacements and no style labels."""

    edited_states = residual_states.clone()
    batch_rows = torch.arange(len(predictor_positions), device=residual_states.device)
    selected_states = edited_states[batch_rows, predictor_positions]
    center = torch.as_tensor(
        intervention.center, dtype=residual_states.dtype, device=residual_states.device
    )
    coordinate_encoder = torch.as_tensor(
        intervention.coordinate_encoder,
        dtype=residual_states.dtype,
        device=residual_states.device,
    )
    state_decoder = torch.as_tensor(
        intervention.state_decoder, dtype=residual_states.dtype, device=residual_states.device
    )
    replacements = torch.as_tensor(
        replacement_rows, dtype=residual_states.dtype, device=residual_states.device
    )
    components = (selected_states - center) @ coordinate_encoder @ state_decoder
    edited_states[batch_rows, predictor_positions] = selected_states + (
        intervention.displacement_scale * (replacements - components)
    )
    return edited_states


def run_patch_logits(
    model,
    token_rows: np.ndarray,
    predictor_positions: np.ndarray,
    replacement_rows: np.ndarray,
    intervention: ResidualStateIntervention,
    batch_size: int,
) -> np.ndarray:
    """Run numeric state replacements without accepting style labels."""

    predictor_logits = np.empty((len(token_rows), int(model.cfg.d_vocab)), dtype=np.float32)
    model_device = next(model.parameters()).device
    with torch.inference_mode():
        for batch_start in range(0, len(token_rows), batch_size):
            batch_stop = min(batch_start + batch_size, len(token_rows))
            batch_positions = predictor_positions[batch_start:batch_stop]
            batch_length = int(batch_positions.max()) + 1
            batch_tokens = torch.from_numpy(
                np.asarray(token_rows[batch_start:batch_stop, :batch_length], dtype=np.int64)
            ).to(model_device)
            position_indices = torch.from_numpy(batch_positions.astype(np.int64)).to(model_device)
            batch_replacements = replacement_rows[batch_start:batch_stop]

            def replacement_hook(residual_states: torch.Tensor, hook) -> torch.Tensor:
                return edit_states_with_replacements(
                    residual_states,
                    position_indices,
                    batch_replacements,
                    intervention,
                )

            logits = model.run_with_hooks(
                batch_tokens,
                return_type="logits",
                fwd_hooks=[(BLOCK4_RESIDUAL_HOOK, replacement_hook)],
            )
            batch_rows = torch.arange(batch_stop - batch_start, device=model_device)
            predictor_logits[batch_start:batch_stop] = (
                logits[batch_rows, position_indices].float().cpu().numpy()
            )
    if not np.isfinite(predictor_logits).all():
        raise ValueError("Patched logits must be finite")
    return predictor_logits


def all_target_patch_probabilities(
    model,
    token_rows: np.ndarray,
    predictor_positions: np.ndarray,
    opponent_action_ids: tuple[int, ...],
    condition: PatchCondition,
    batch_size: int,
) -> np.ndarray:
    class_count = len(condition.prototypes)
    probabilities = np.empty(
        (class_count, len(token_rows), len(opponent_action_ids)), dtype=np.float64
    )
    for target_style_id in range(class_count):
        replacement_rows = np.repeat(
            condition.prototypes[target_style_id][np.newaxis, :], len(token_rows), axis=0
        )
        logits = run_patch_logits(
            model,
            token_rows,
            predictor_positions,
            replacement_rows,
            condition.intervention,
            batch_size,
        )
        probabilities[target_style_id] = restricted_action_probabilities(
            logits, opponent_action_ids
        )
    return probabilities


def target_cross_entropy_grid(
    model_probabilities: np.ndarray,
    target_distributions: np.ndarray,
    situation_ids: np.ndarray,
) -> np.ndarray:
    class_count = len(target_distributions)
    if model_probabilities.ndim == 2:
        probability_grid = np.repeat(
            model_probabilities[np.newaxis, :, :], class_count, axis=0
        )
    elif model_probabilities.ndim == 3 and model_probabilities.shape[0] == class_count:
        probability_grid = model_probabilities
    else:
        raise ValueError("Action probabilities must contain one row or one grid per target style")
    cross_entropies = np.empty((class_count, len(situation_ids)), dtype=np.float64)
    for target_style_id in range(class_count):
        session_targets = target_distributions[target_style_id, situation_ids]
        cross_entropies[target_style_id] = target_policy_cross_entropies(
            probability_grid[target_style_id], session_targets
        )
    return cross_entropies


def directional_effects(
    untouched_probabilities: np.ndarray,
    patched_probabilities: np.ndarray,
    target_distributions: np.ndarray,
    situation_ids: np.ndarray,
) -> np.ndarray:
    return target_cross_entropy_grid(
        untouched_probabilities, target_distributions, situation_ids
    ) - target_cross_entropy_grid(
        patched_probabilities, target_distributions, situation_ids
    )


def patch_displacement_mse(
    component_values: np.ndarray,
    source_labels: np.ndarray,
    prototypes: np.ndarray,
) -> float:
    squared_changes: list[np.ndarray] = []
    for target_style_id in range(len(prototypes)):
        selected = source_labels != target_style_id
        changes = prototypes[target_style_id] - component_values[selected]
        squared_changes.append(np.square(changes))
    return float(np.concatenate(squared_changes).mean())


def scaled_intervention(
    intervention: ResidualStateIntervention,
    displacement_scale: float,
) -> ResidualStateIntervention:
    if not np.isfinite(displacement_scale) or displacement_scale <= 0:
        raise ValueError("Patch scale must be positive and finite")
    return ResidualStateIntervention(
        center=intervention.center,
        coordinate_encoder=intervention.coordinate_encoder,
        state_decoder=intervention.state_decoder,
        displacement_scale=displacement_scale,
    )


def magnitude_matched_condition(
    reference_patch_mse: float,
    component_values: np.ndarray,
    source_labels: np.ndarray,
    intervention: ResidualStateIntervention,
    prototypes: np.ndarray,
) -> tuple[PatchCondition, float]:
    control_patch_mse = patch_displacement_mse(
        component_values, source_labels, prototypes
    )
    if reference_patch_mse <= 0 or control_patch_mse <= 0:
        raise ValueError("Magnitude matching requires positive fitting displacement")
    matching_scale = float(np.sqrt(reference_patch_mse / control_patch_mse))
    matched_intervention = scaled_intervention(intervention, matching_scale)
    matched_mse = control_patch_mse * matching_scale**2
    if not np.isclose(matched_mse, reference_patch_mse, rtol=1e-10, atol=1e-12):
        raise ValueError("Control patch magnitude does not match the true patch")
    return PatchCondition(matched_intervention, prototypes), matched_mse


def action_probability_change_table(
    untouched_probabilities: np.ndarray,
    patched_probabilities: np.ndarray,
    source_labels: np.ndarray,
    situation_ids: np.ndarray,
    style_names: list[str],
) -> list[dict[str, object]]:
    table: list[dict[str, object]] = []
    for source_style_id, source_name in enumerate(style_names):
        for target_style_id, target_name in enumerate(style_names):
            if source_style_id == target_style_id:
                continue
            for situation_id, situation_name in enumerate(ACTION_SITUATIONS):
                selected = (source_labels == source_style_id) & (
                    situation_ids == situation_id
                )
                mean_change = (
                    patched_probabilities[target_style_id, selected]
                    - untouched_probabilities[selected]
                ).mean(axis=0)
                table.append({
                    "source_style": source_name,
                    "target_style": target_name,
                    "situation": situation_name,
                    "probability_changes": {
                        action_name: float(mean_change[action_index])
                        for action_index, action_name in enumerate(OPPONENT_ACTIONS)
                    },
                })
    return table


def condition_measurements(
    effects: np.ndarray,
    source_labels: np.ndarray,
    situation_ids: np.ndarray,
    style_names: list[str],
    bootstrap_seed: int,
) -> dict[str, object]:
    means = cross_style_situation_means(
        effects, source_labels, situation_ids, len(ACTION_SITUATIONS)
    )
    by_situation = []
    for situation_id, situation_name in enumerate(ACTION_SITUATIONS):
        by_situation.append({
            "situation": situation_name,
            "mean": float(np.nanmean(means[:, :, situation_id])),
        })
    by_pair = []
    cells = []
    for source_style_id, source_name in enumerate(style_names):
        for target_style_id, target_name in enumerate(style_names):
            if source_style_id == target_style_id:
                continue
            by_pair.append({
                "source_style": source_name,
                "target_style": target_name,
                "mean": float(np.nanmean(means[source_style_id, target_style_id])),
            })
            for situation_id, situation_name in enumerate(ACTION_SITUATIONS):
                cells.append({
                    "source_style": source_name,
                    "target_style": target_name,
                    "situation": situation_name,
                    "mean": float(means[source_style_id, target_style_id, situation_id]),
                })
    return {
        "primary_macro_target_cross_entropy_improvement": stratified_cross_style_interval(
            effects,
            source_labels,
            situation_ids,
            len(ACTION_SITUATIONS),
            BOOTSTRAP_REPETITIONS,
            bootstrap_seed,
        ),
        "by_situation": by_situation,
        "by_ordered_pair": by_pair,
        "all_cells": cells,
    }


def probe_changes(
    classifier,
    untouched_states: np.ndarray,
    patched_states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    untouched_probabilities = classifier.predict_proba(untouched_states)
    class_count = patched_states.shape[0]
    changes = np.empty((class_count, len(untouched_states)), dtype=np.float64)
    predictions = np.empty((class_count, len(untouched_states)), dtype=np.int64)
    session_rows = np.arange(len(untouched_states))
    for target_style_id in range(class_count):
        patched_class_probabilities = classifier.predict_proba(patched_states[target_style_id])
        changes[target_style_id] = (
            patched_class_probabilities[:, target_style_id]
            - untouched_probabilities[:, target_style_id]
        )
        predictions[target_style_id] = classifier.predict(patched_states[target_style_id])
    return changes, predictions


def offline_all_target_states(
    state_values: np.ndarray,
    condition: PatchCondition,
) -> np.ndarray:
    return np.stack([
        patch_state_values(
            state_values,
            condition.intervention,
            np.repeat(prototype[np.newaxis, :], len(state_values), axis=0),
        )
        for prototype in condition.prototypes
    ])


def cell_count_table(
    indices: np.ndarray,
    style_labels: np.ndarray,
    situation_ids: np.ndarray,
    style_names: list[str],
) -> list[dict[str, object]]:
    table = []
    for style_id, style_name in enumerate(style_names):
        for situation_id, situation_name in enumerate(ACTION_SITUATIONS):
            count = int(np.count_nonzero(
                (style_labels[indices] == style_id)
                & (situation_ids[indices] == situation_id)
            ))
            if count == 0:
                raise ValueError("Every reported style-by-situation cell must be nonempty")
            table.append({"style": style_name, "situation": situation_name, "sessions": count})
    return table


def run_counterfactual_style_component_patching(
    batch_size: int,
    device: str,
) -> dict[str, object]:
    vocabulary, style_names = read_vocabulary(VOCABULARY_PATH)
    token_rows = np.load(TOKEN_PATH, mmap_mode="r")
    style_labels = np.load(STYLE_PATH)
    class_count = len(style_names)
    opponent_action_ids = tuple(vocabulary.index(action_name) for action_name in OPPONENT_ACTIONS)
    predictor_positions, target_ids = find_next_opponent_targets(
        token_rows, vocabulary.index("[HAND]"), opponent_action_ids
    )
    situation_ids = action_situation_ids(
        token_rows,
        predictor_positions,
        vocabulary.index("[HAND]"),
        vocabulary.index("H:call"),
        vocabulary.index("H:raise"),
    )
    outer_partition = make_session_partition(style_labels, OUTER_SPLIT_SEED)
    fitting_indices = outer_partition.fitting_indices
    test_indices = outer_partition.test_indices
    inner_partition = make_inner_partition(
        fitting_indices, style_labels, situation_ids, INNER_SPLIT_SEED
    )

    model, checkpoint_state = load_checkpoint(str(CHECKPOINT_PATH), device=device)
    predictor_states, untouched_logits = extract_predictor_states_and_logits(
        model, token_rows, predictor_positions, batch_size
    )
    if predictor_states.shape != (len(token_rows), 256):
        raise ValueError("The approved experiment requires one width-256 state per session")

    style_eraser = fit_leace(
        predictor_states,
        fitting_indices,
        style_labels[fitting_indices],
        class_count,
    )
    if transformation_rank(style_eraser) != class_count - 1:
        raise ValueError("The style transformation must have rank three")
    style_intervention = intervention_from_leace(style_eraser)
    style_component_values = leace_components(predictor_states, style_eraser)
    true_prototypes = component_prototypes(
        style_component_values,
        inner_partition.prototype_indices,
        style_labels[inner_partition.prototype_indices],
        class_count,
    )
    true_condition = PatchCondition(style_intervention, true_prototypes)

    random_generator = np.random.default_rng(SHUFFLE_SEED)
    shuffled_labels = random_generator.permutation(
        style_labels[inner_partition.prototype_indices]
    )
    shuffled_prototypes = component_prototypes(
        style_component_values,
        inner_partition.prototype_indices,
        shuffled_labels,
        class_count,
    )

    reference_distributions, reference_counts = empirical_action_distributions(
        target_ids,
        style_labels,
        situation_ids,
        inner_partition.behavior_indices,
        opponent_action_ids,
        class_count,
        len(ACTION_SITUATIONS),
    )
    classifier = train_style_classifier(
        predictor_states,
        inner_partition.behavior_indices,
        style_labels[inner_partition.behavior_indices],
    )

    prototype_components = style_component_values[inner_partition.prototype_indices]
    prototype_labels = style_labels[inner_partition.prototype_indices]
    reference_patch_mse = patch_displacement_mse(
        prototype_components, prototype_labels, true_prototypes
    )
    shuffled_condition, shuffled_matched_mse = magnitude_matched_condition(
        reference_patch_mse,
        prototype_components,
        prototype_labels,
        style_intervention,
        shuffled_prototypes,
    )
    fitting_mean = predictor_states[fitting_indices].mean(axis=0, dtype=np.float64)
    random_conditions: list[tuple[int, PatchCondition, float]] = []
    for random_seed in RANDOM_CONTROL_SEEDS:
        random_intervention = intervention_from_random_projection(
            fitting_mean, predictor_states.shape[1], class_count - 1, random_seed
        )
        random_components = orthogonal_components(
            predictor_states,
            OrthogonalEraser(
                center=random_intervention.center,
                directions=random_intervention.state_decoder,
            ),
        )
        random_prototypes = component_prototypes(
            random_components,
            inner_partition.prototype_indices,
            prototype_labels,
            class_count,
        )
        matched_condition, matched_mse = magnitude_matched_condition(
            reference_patch_mse,
            random_components[inner_partition.prototype_indices],
            prototype_labels,
            random_intervention,
            random_prototypes,
        )
        random_conditions.append((random_seed, matched_condition, matched_mse))

    test_token_rows = np.asarray(token_rows[test_indices])
    test_positions = predictor_positions[test_indices]
    test_states = predictor_states[test_indices]
    test_sources = style_labels[test_indices]
    test_situations = situation_ids[test_indices]
    untouched_probabilities = restricted_action_probabilities(
        untouched_logits[test_indices], opponent_action_ids
    )

    true_probabilities = all_target_patch_probabilities(
        model,
        test_token_rows,
        test_positions,
        opponent_action_ids,
        true_condition,
        batch_size,
    )
    shuffled_probabilities = all_target_patch_probabilities(
        model,
        test_token_rows,
        test_positions,
        opponent_action_ids,
        shuffled_condition,
        batch_size,
    )
    true_effects = directional_effects(
        untouched_probabilities, true_probabilities, reference_distributions, test_situations
    )
    shuffled_effects = directional_effects(
        untouched_probabilities,
        shuffled_probabilities,
        reference_distributions,
        test_situations,
    )

    true_patched_states = offline_all_target_states(test_states, true_condition)
    shuffled_patched_states = offline_all_target_states(test_states, shuffled_condition)
    true_probe_changes, true_probe_predictions = probe_changes(
        classifier, test_states, true_patched_states
    )
    shuffled_probe_changes, shuffled_probe_predictions = probe_changes(
        classifier, test_states, shuffled_patched_states
    )

    random_outcomes: list[tuple[int, PatchOutcome, float]] = []
    for control_index, (random_seed, condition, matched_mse) in enumerate(random_conditions):
        probabilities = all_target_patch_probabilities(
            model,
            test_token_rows,
            test_positions,
            opponent_action_ids,
            condition,
            batch_size,
        )
        effects = directional_effects(
            untouched_probabilities, probabilities, reference_distributions, test_situations
        )
        patched_states = offline_all_target_states(test_states, condition)
        target_probability_changes, target_predictions = probe_changes(
            classifier, test_states, patched_states
        )
        random_outcomes.append((
            random_seed,
            PatchOutcome(
                probabilities,
                effects,
                target_probability_changes,
                target_predictions,
            ),
            matched_mse,
        ))

    same_style_replacements = true_prototypes[test_sources]
    same_style_logits = run_patch_logits(
        model,
        test_token_rows,
        test_positions,
        same_style_replacements,
        style_intervention,
        batch_size,
    )
    same_style_probabilities = restricted_action_probabilities(
        same_style_logits, opponent_action_ids
    )
    source_targets = reference_distributions[test_sources, test_situations]
    same_style_ce_improvement = target_policy_cross_entropies(
        untouched_probabilities, source_targets
    ) - target_policy_cross_entropies(same_style_probabilities, source_targets)

    untouched_target_cross_entropies = target_cross_entropy_grid(
        untouched_probabilities, reference_distributions, test_situations
    )
    true_patched_cross_entropies = target_cross_entropy_grid(
        true_probabilities, reference_distributions, test_situations
    )
    untouched_probe_probabilities = classifier.predict_proba(test_states)
    untouched_probe_predictions = classifier.predict(test_states)

    true_condition_measurements = condition_measurements(
        true_effects,
        test_sources,
        test_situations,
        style_names,
        BOOTSTRAP_SEED,
    )
    shuffled_condition_measurements = condition_measurements(
        shuffled_effects,
        test_sources,
        test_situations,
        style_names,
        BOOTSTRAP_SEED + 1,
    )
    random_condition_measurements = [
        {
            "seed": random_seed,
            "matching_fitting_mean_squared_change": matched_mse,
            **condition_measurements(
                outcome.effects,
                test_sources,
                test_situations,
                style_names,
                BOOTSTRAP_SEED + 2 + control_index,
            ),
        }
        for control_index, (random_seed, outcome, matched_mse) in enumerate(random_outcomes)
    ]

    true_probe_macro = equal_cross_style_situation_mean(
        true_probe_changes, test_sources, test_situations, len(ACTION_SITUATIONS)
    )
    shuffled_probe_macro = equal_cross_style_situation_mean(
        shuffled_probe_changes, test_sources, test_situations, len(ACTION_SITUATIONS)
    )
    random_probe_macros = [
        equal_cross_style_situation_mean(
            outcome.probe_target_probability_changes,
            test_sources,
            test_situations,
            len(ACTION_SITUATIONS),
        )
        for _, outcome, _ in random_outcomes
    ]
    control_comparisons = [{
        "condition": "shuffled_label_patch",
        **stratified_cross_style_interval(
            true_effects - shuffled_effects,
            test_sources,
            test_situations,
            len(ACTION_SITUATIONS),
            BOOTSTRAP_REPETITIONS,
            BOOTSTRAP_SEED + 20,
        ),
    }]
    control_comparisons.extend([
        {
            "condition": f"magnitude_matched_random_seed{random_seed}",
            **stratified_cross_style_interval(
                true_effects - outcome.effects,
                test_sources,
                test_situations,
                len(ACTION_SITUATIONS),
                BOOTSTRAP_REPETITIONS,
                BOOTSTRAP_SEED + 21 + control_index,
            ),
        }
        for control_index, (random_seed, outcome, _) in enumerate(random_outcomes)
    ])

    session_count = min(batch_size, len(test_indices))
    check_replacements = np.repeat(
        true_prototypes[0][np.newaxis, :], session_count, axis=0
    )
    check_states = torch.from_numpy(
        np.asarray(test_states[:session_count], dtype=np.float32)
    ).unsqueeze(1)
    check_positions = torch.zeros(session_count, dtype=torch.int64)
    hook_values = edit_states_with_replacements(
        check_states, check_positions, check_replacements, style_intervention
    )[:, 0].numpy()
    offline_values = patch_state_values(
        test_states[:session_count], style_intervention, check_replacements
    )
    hook_offline_difference = float(np.max(np.abs(hook_values - offline_values)))
    if hook_offline_difference > HOOK_TOLERANCE:
        raise ValueError("Hook-time and offline patches disagree")
    retained_before = transform_with_leace(test_states[:session_count], style_eraser)
    retained_after = transform_with_leace(offline_values, style_eraser)
    retained_difference = float(np.max(np.abs(retained_before - retained_after)))
    if retained_difference > NUMERICAL_TOLERANCE:
        raise ValueError("Style patch changed the LEACE-retained recipient part")

    primary = true_condition_measurements["primary_macro_target_cross_entropy_improvement"]
    situation_means = [row["mean"] for row in true_condition_measurements["by_situation"]]
    decision = {
        "true_patch_interval_above_zero": bool(primary["lower_bound"] > 0),
        "true_patch_positive_in_every_situation": bool(all(value > 0 for value in situation_means)),
        "true_patch_exceeds_shuffled_and_every_random_control": bool(
            all(row["lower_bound"] > 0 for row in control_comparisons)
        ),
        "all_reciprocal_directions_reported": bool(
            len(true_condition_measurements["by_ordered_pair"]) == 12
        ),
        "probe_shift_exceeds_controls": bool(
            true_probe_macro > shuffled_probe_macro
            and all(true_probe_macro > value for value in random_probe_macros)
        ),
    }
    decision["directional_style_component_evidence"] = all(decision.values())

    measurements: dict[str, object] = {
        "question": "Does replacing the LEACE-identified opponent-style component move next-action predictions toward the replacement style's behavior?",
        "inputs": {
            "checkpoint": checkpoint_identity(CHECKPOINT_PATH, checkpoint_state),
            "tokens": str(TOKEN_PATH),
            "styles": str(STYLE_PATH),
            "vocabulary": str(VOCABULARY_PATH),
        },
        "experiment": {
            "sessions": len(token_rows),
            "outer_fitting_sessions": len(fitting_indices),
            "prototype_sessions": len(inner_partition.prototype_indices),
            "behavior_reference_sessions": len(inner_partition.behavior_indices),
            "test_sessions": len(test_indices),
            "activation_hook": BLOCK4_RESIDUAL_HOOK,
            "target": "first opponent action after hand 20",
            "style_names": style_names,
            "situations": list(ACTION_SITUATIONS),
            "outer_split_seed": OUTER_SPLIT_SEED,
            "inner_split_seed": INNER_SPLIT_SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "random_control_seeds": list(RANDOM_CONTROL_SEEDS),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            "batch_size": batch_size,
            "device": device,
        },
        "cell_counts": {
            "prototype": cell_count_table(
                inner_partition.prototype_indices, style_labels, situation_ids, style_names
            ),
            "behavior_reference": cell_count_table(
                inner_partition.behavior_indices, style_labels, situation_ids, style_names
            ),
            "test": cell_count_table(test_indices, style_labels, situation_ids, style_names),
        },
        "behavior_reference": {
            "counts": reference_counts.tolist(),
            "distributions": reference_distributions.tolist(),
        },
        "conditions": {
            "true_global_style_patch": {
                "fitting_mean_squared_change": reference_patch_mse,
                "untouched_macro_target_cross_entropy": equal_cross_style_situation_mean(
                    untouched_target_cross_entropies,
                    test_sources,
                    test_situations,
                    len(ACTION_SITUATIONS),
                ),
                "patched_macro_target_cross_entropy": equal_cross_style_situation_mean(
                    true_patched_cross_entropies,
                    test_sources,
                    test_situations,
                    len(ACTION_SITUATIONS),
                ),
                **true_condition_measurements,
                "action_probability_changes": action_probability_change_table(
                    untouched_probabilities,
                    true_probabilities,
                    test_sources,
                    test_situations,
                    style_names,
                ),
            },
            "shuffled_label_patch": {
                "matching_fitting_mean_squared_change": shuffled_matched_mse,
                "displacement_scale": shuffled_condition.intervention.displacement_scale,
                **shuffled_condition_measurements,
            },
            "magnitude_matched_random_rank_three": random_condition_measurements,
            "same_style_prototype_patch": {
                "mean_source_policy_cross_entropy_improvement": float(
                    same_style_ce_improvement.mean()
                )
            },
        },
        "paired_primary_comparisons": control_comparisons,
        "manipulation_check": {
            "untouched_held_out_accuracy": float(np.mean(
                untouched_probe_predictions == test_sources
            )),
            "untouched_mean_source_style_probability": float(np.mean(
                untouched_probe_probabilities[np.arange(len(test_sources)), test_sources]
            )),
            "true_patch_macro_target_probability_change": true_probe_macro,
            "shuffled_patch_macro_target_probability_change": shuffled_probe_macro,
            "random_patch_macro_target_probability_changes": random_probe_macros,
            "true_patch_macro_target_classification_rate": equal_cross_style_situation_mean(
                true_probe_predictions == np.arange(class_count)[:, np.newaxis],
                test_sources,
                test_situations,
                len(ACTION_SITUATIONS),
            ),
            "shuffled_patch_macro_target_classification_rate": equal_cross_style_situation_mean(
                shuffled_probe_predictions == np.arange(class_count)[:, np.newaxis],
                test_sources,
                test_situations,
                len(ACTION_SITUATIONS),
            ),
            "random_patch_macro_target_classification_rates": [
                equal_cross_style_situation_mean(
                    outcome.probe_target_predictions
                    == np.arange(class_count)[:, np.newaxis],
                    test_sources,
                    test_situations,
                    len(ACTION_SITUATIONS),
                )
                for _, outcome, _ in random_outcomes
            ],
        },
        "validation": {
            "leace_rank": transformation_rank(style_eraser),
            "reference_fitting_mean_squared_change": reference_patch_mse,
            "maximum_hook_offline_difference": hook_offline_difference,
            "maximum_retained_part_difference": retained_difference,
            "internal_halves_disjoint": True,
            "all_cells_nonempty": True,
            "all_values_finite": True,
            "hook_tolerance": HOOK_TOLERANCE,
            "numerical_tolerance": NUMERICAL_TOLERANCE,
        },
        "decision": decision,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformer_lens": version("transformer-lens"),
            "numpy": np.__version__,
            "scikit_learn": version("scikit-learn"),
            "concept_erasure": version("concept-erasure"),
        },
    }
    if not all_measurement_numbers_finite(measurements):
        raise ValueError("Every reported numeric measurement must be finite")
    MEASUREMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEASUREMENT_PATH.write_text(json.dumps(measurements, indent=2), encoding="utf-8")
    return measurements


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--batch-size", type=int, default=64)
    argument_parser.add_argument("--device", default="cpu")
    arguments = argument_parser.parse_args()
    measurements = run_counterfactual_style_component_patching(
        arguments.batch_size, arguments.device
    )
    print(json.dumps({
        "primary": measurements["conditions"]["true_global_style_patch"][
            "primary_macro_target_cross_entropy_improvement"
        ],
        "paired_primary_comparisons": measurements["paired_primary_comparisons"],
        "manipulation_check": measurements["manipulation_check"],
        "decision": measurements["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
