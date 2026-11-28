import inspect
import json
from pathlib import Path

import numpy as np
import torch

from opponent_style_probing.counterfactual_style_component_patching import (
    edit_states_with_replacements,
    magnitude_matched_condition,
    make_inner_partition,
    patch_displacement_mse,
    patch_state_values,
    run_patch_logits,
)
from opponent_style_probing.hand20_style_probe import make_session_partition
from opponent_style_probing.leace_opponent_action_intervention import (
    intervention_from_leace,
    intervention_from_random_projection,
)
from opponent_style_probing.leace_style_transformation import (
    OrthogonalEraser,
    component_prototypes,
    fit_leace,
    leace_components,
    orthogonal_components,
    transform_with_leace,
)
from opponent_style_probing.opponent_action_prediction import (
    ACTION_SITUATIONS,
    OPPONENT_ACTIONS,
    action_situation_ids,
    cross_style_situation_means,
    equal_cross_style_situation_mean,
    empirical_action_distributions,
    extract_predictor_states_and_logits,
    find_next_opponent_targets,
    restricted_action_probabilities,
    stratified_cross_style_interval,
    target_policy_cross_entropies,
)
from training.train import load_checkpoint


HAND_TOKEN_ID = 1
HERO_CALL_ID = 10
HERO_RAISE_ID = 11
OPPONENT_ACTION_IDS = (12, 13, 14, 15)


def balanced_cells() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    style_labels = np.repeat(np.arange(4, dtype=np.int64), 12)
    situation_ids = np.tile(np.repeat(np.arange(3, dtype=np.int64), 4), 4)
    fitting_indices = np.arange(len(style_labels), dtype=np.int64)
    return fitting_indices, style_labels, situation_ids


def synthetic_states() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    random_generator = np.random.default_rng(9)
    style_labels = np.tile(np.arange(4, dtype=np.int64), 30)
    state_values = random_generator.normal(0, 0.1, (120, 10))
    state_values[np.arange(120), style_labels] += 1.5
    fitting_indices = np.arange(84, dtype=np.int64)
    return state_values, style_labels, fitting_indices


def test_internal_partition_is_deterministic_disjoint_and_cell_stratified() -> None:
    fitting_indices, style_labels, situation_ids = balanced_cells()

    first_partition = make_inner_partition(
        fitting_indices, style_labels, situation_ids, random_seed=30
    )
    second_partition = make_inner_partition(
        fitting_indices, style_labels, situation_ids, random_seed=30
    )

    np.testing.assert_array_equal(
        first_partition.prototype_indices, second_partition.prototype_indices
    )
    np.testing.assert_array_equal(
        first_partition.behavior_indices, second_partition.behavior_indices
    )
    assert not np.intersect1d(
        first_partition.prototype_indices, first_partition.behavior_indices
    ).size
    for indices in (
        first_partition.prototype_indices,
        first_partition.behavior_indices,
    ):
        for style_id in range(4):
            for situation_id in range(3):
                assert np.count_nonzero(
                    (style_labels[indices] == style_id)
                    & (situation_ids[indices] == situation_id)
                ) == 2


def test_action_situations_are_exactly_the_three_approved_prefixes() -> None:
    token_rows = np.array([
        [HAND_TOKEN_ID, 0, 0],
        [HAND_TOKEN_ID, HERO_CALL_ID, 0],
        [HAND_TOKEN_ID, HERO_RAISE_ID, 0],
    ])
    predictor_positions = np.array([0, 1, 1])

    situation_ids = action_situation_ids(
        token_rows,
        predictor_positions,
        HAND_TOKEN_ID,
        HERO_CALL_ID,
        HERO_RAISE_ID,
    )

    np.testing.assert_array_equal(situation_ids, [0, 1, 2])
    assert len(ACTION_SITUATIONS) == 3


def test_frozen_artifact_cells_are_nonempty_in_every_partition() -> None:
    token_path = Path("data/full/val_tokens.npy")
    style_path = Path("data/full/val_styles.npy")
    vocabulary_path = Path("data/full/vocab.json")
    if not all(path.exists() for path in (token_path, style_path, vocabulary_path)):
        raise AssertionError("Downloaded probing artifacts are required for cell coverage")

    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))["vocab"]
    token_rows = np.load(token_path, mmap_mode="r")
    style_labels = np.load(style_path)
    action_ids = tuple(vocabulary.index(name) for name in OPPONENT_ACTIONS)
    positions, _ = find_next_opponent_targets(
        token_rows, vocabulary.index("[HAND]"), action_ids
    )
    situation_ids = action_situation_ids(
        token_rows,
        positions,
        vocabulary.index("[HAND]"),
        vocabulary.index("H:call"),
        vocabulary.index("H:raise"),
    )
    outer_partition = make_session_partition(style_labels, split_seed=0)
    inner_partition = make_inner_partition(
        outer_partition.fitting_indices,
        style_labels,
        situation_ids,
        random_seed=30,
    )

    for indices in (
        inner_partition.prototype_indices,
        inner_partition.behavior_indices,
        outer_partition.test_indices,
    ):
        for style_id in range(4):
            for situation_id in range(3):
                assert np.count_nonzero(
                    (style_labels[indices] == style_id)
                    & (situation_ids[indices] == situation_id)
                ) > 0


def test_global_prototypes_have_one_row_per_style_without_situation_input() -> None:
    state_values, style_labels, fitting_indices = synthetic_states()
    eraser = fit_leace(
        state_values, fitting_indices, style_labels[fitting_indices], class_count=4
    )
    components = leace_components(state_values, eraser)

    prototypes = component_prototypes(
        components,
        fitting_indices,
        style_labels[fitting_indices],
        class_count=4,
    )

    assert prototypes.shape == (4, 10)
    assert "situation_ids" not in inspect.signature(component_prototypes).parameters


def test_patch_preserves_leace_retained_recipient_part() -> None:
    state_values, style_labels, fitting_indices = synthetic_states()
    eraser = fit_leace(
        state_values, fitting_indices, style_labels[fitting_indices], class_count=4
    )
    intervention = intervention_from_leace(eraser)
    components = leace_components(state_values, eraser)
    prototypes = component_prototypes(
        components,
        fitting_indices,
        style_labels[fitting_indices],
        class_count=4,
    )
    replacement_rows = np.repeat(prototypes[2][np.newaxis, :], 8, axis=0)

    patched_values = patch_state_values(
        state_values[:8], intervention, replacement_rows
    )

    np.testing.assert_allclose(
        transform_with_leace(patched_values, eraser),
        transform_with_leace(state_values[:8], eraser),
        atol=1e-9,
    )


def test_hook_time_and_offline_patch_values_agree() -> None:
    state_values, style_labels, fitting_indices = synthetic_states()
    eraser = fit_leace(
        state_values, fitting_indices, style_labels[fitting_indices], class_count=4
    )
    intervention = intervention_from_leace(eraser)
    components = leace_components(state_values, eraser)
    prototypes = component_prototypes(
        components,
        fitting_indices,
        style_labels[fitting_indices],
        class_count=4,
    )
    residual_states = torch.from_numpy(state_values[:6].reshape(2, 3, 10)).to(torch.float64)
    positions = torch.tensor([1, 2])
    replacements = np.repeat(prototypes[1][np.newaxis, :], 2, axis=0)

    edited_states = edit_states_with_replacements(
        residual_states, positions, replacements, intervention
    )
    selected_values = residual_states[torch.arange(2), positions].numpy()
    expected_values = patch_state_values(selected_values, intervention, replacements)

    np.testing.assert_allclose(
        edited_states[torch.arange(2), positions].numpy(), expected_values, atol=1e-10
    )


def test_transformer_patch_interfaces_cannot_receive_style_labels() -> None:
    for function in (edit_states_with_replacements, run_patch_logits):
        parameter_names = set(inspect.signature(function).parameters)
        assert "style_labels" not in parameter_names
        assert "source_labels" not in parameter_names
        assert "target_labels" not in parameter_names


def test_restricted_action_probabilities_are_finite_and_normalized() -> None:
    logits = np.array([
        [100.0, -50.0, 1.0, 2.0, 3.0, 4.0],
        [-100.0, 20.0, -2.0, 2.0, 0.0, 1.0],
    ])

    probabilities = restricted_action_probabilities(logits, (2, 3, 4, 5))

    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_target_policy_cross_entropy_matches_hand_calculation() -> None:
    model_probabilities = np.array([[0.3, 0.55, 0.15]])
    target_distribution = np.array([[0.13, 0.67, 0.20]])

    measured = target_policy_cross_entropies(
        model_probabilities, target_distribution
    )
    expected = -(
        0.13 * np.log(0.3) + 0.67 * np.log(0.55) + 0.20 * np.log(0.15)
    )

    np.testing.assert_allclose(measured, [expected])


def test_behavior_distributions_use_only_supplied_reference_indices() -> None:
    target_ids = np.tile(np.array(OPPONENT_ACTION_IDS), 12)
    fitting_indices, style_labels, situation_ids = balanced_cells()
    reference_indices = fitting_indices[::2]

    distributions, counts = empirical_action_distributions(
        target_ids,
        style_labels,
        situation_ids,
        reference_indices,
        OPPONENT_ACTION_IDS,
        class_count=4,
        situation_count=3,
    )

    np.testing.assert_allclose(distributions.sum(axis=2), 1.0)
    assert counts.sum() == len(reference_indices)
    assert set(inspect.signature(empirical_action_distributions).parameters) >= {
        "reference_indices"
    }


def test_macro_measurement_weights_all_thirty_six_cells_equally() -> None:
    source_labels = np.repeat(np.arange(4, dtype=np.int64), 6)
    situation_ids = np.tile(np.repeat(np.arange(3, dtype=np.int64), 2), 4)
    values = np.zeros((4, len(source_labels)), dtype=np.float64)
    expected_cell_values = []
    for source_style_id in range(4):
        for target_style_id in range(4):
            if source_style_id == target_style_id:
                continue
            for situation_id in range(3):
                cell_value = 100 * source_style_id + 10 * target_style_id + situation_id
                selected = (source_labels == source_style_id) & (
                    situation_ids == situation_id
                )
                values[target_style_id, selected] = cell_value
                expected_cell_values.append(cell_value)

    means = cross_style_situation_means(
        values, source_labels, situation_ids, situation_count=3
    )

    assert np.count_nonzero(np.isfinite(means)) == 36
    assert equal_cross_style_situation_mean(
        values, source_labels, situation_ids, situation_count=3
    ) == np.mean(expected_cell_values)


def test_stratified_interval_repeats_with_fixed_seed() -> None:
    source_labels = np.repeat(np.arange(4, dtype=np.int64), 6)
    situation_ids = np.tile(np.repeat(np.arange(3, dtype=np.int64), 2), 4)
    random_generator = np.random.default_rng(12)
    values = random_generator.normal(size=(4, len(source_labels)))

    first_measurement = stratified_cross_style_interval(
        values,
        source_labels,
        situation_ids,
        situation_count=3,
        repetitions=100,
        random_seed=42,
    )
    second_measurement = stratified_cross_style_interval(
        values,
        source_labels,
        situation_ids,
        situation_count=3,
        repetitions=100,
        random_seed=42,
    )

    assert first_measurement == second_measurement


def test_shuffled_and_random_magnitude_matching_use_only_fitting_values() -> None:
    state_values, style_labels, fitting_indices = synthetic_states()
    fitting_values = state_values[fitting_indices]
    fitting_labels = style_labels[fitting_indices]
    eraser = fit_leace(state_values, fitting_indices, fitting_labels, class_count=4)
    style_intervention = intervention_from_leace(eraser)
    style_components = leace_components(state_values, eraser)[fitting_indices]
    true_prototypes = component_prototypes(
        style_components,
        np.arange(len(fitting_indices)),
        fitting_labels,
        class_count=4,
    )
    reference_mse = patch_displacement_mse(
        style_components, fitting_labels, true_prototypes
    )

    shuffled_labels = np.random.default_rng(31).permutation(fitting_labels)
    shuffled_prototypes = component_prototypes(
        style_components,
        np.arange(len(fitting_indices)),
        shuffled_labels,
        class_count=4,
    )
    shuffled_condition, shuffled_mse = magnitude_matched_condition(
        reference_mse,
        style_components,
        fitting_labels,
        style_intervention,
        shuffled_prototypes,
    )

    random_intervention = intervention_from_random_projection(
        fitting_values.mean(axis=0), 10, 3, random_seed=32
    )
    random_components = (
        (fitting_values - random_intervention.center)
        @ random_intervention.coordinate_encoder
        @ random_intervention.state_decoder
    )
    random_prototypes = component_prototypes(
        random_components,
        np.arange(len(fitting_indices)),
        fitting_labels,
        class_count=4,
    )
    random_condition, random_mse = magnitude_matched_condition(
        reference_mse,
        random_components,
        fitting_labels,
        random_intervention,
        random_prototypes,
    )

    np.testing.assert_allclose(shuffled_mse, reference_mse, rtol=1e-10)
    np.testing.assert_allclose(random_mse, reference_mse, rtol=1e-10)
    assert shuffled_condition.intervention.displacement_scale > 0
    assert random_condition.intervention.displacement_scale > 0
    assert set(inspect.signature(magnitude_matched_condition).parameters) == {
        "reference_patch_mse",
        "component_values",
        "source_labels",
        "intervention",
        "prototypes",
    }


def test_complete_fitting_measurements_repeat_with_fixed_seeds() -> None:
    def fitting_measurements() -> dict[str, object]:
        fitting_indices, style_labels, situation_ids = balanced_cells()
        random_generator = np.random.default_rng(17)
        state_values = random_generator.normal(0, 0.2, (len(fitting_indices), 10))
        state_values[np.arange(len(fitting_indices)), style_labels] += 1.5
        partition = make_inner_partition(
            fitting_indices, style_labels, situation_ids, random_seed=30
        )
        eraser = fit_leace(
            state_values, fitting_indices, style_labels, class_count=4
        )
        intervention = intervention_from_leace(eraser)
        components = leace_components(state_values, eraser)
        prototype_labels = style_labels[partition.prototype_indices]
        true_prototypes = component_prototypes(
            components,
            partition.prototype_indices,
            prototype_labels,
            class_count=4,
        )
        reference_mse = patch_displacement_mse(
            components[partition.prototype_indices],
            prototype_labels,
            true_prototypes,
        )

        shuffled_labels = np.random.default_rng(31).permutation(prototype_labels)
        shuffled_prototypes = component_prototypes(
            components,
            partition.prototype_indices,
            shuffled_labels,
            class_count=4,
        )
        shuffled_condition, shuffled_mse = magnitude_matched_condition(
            reference_mse,
            components[partition.prototype_indices],
            prototype_labels,
            intervention,
            shuffled_prototypes,
        )

        random_measurements = []
        fitting_mean = state_values.mean(axis=0)
        for random_seed in (32, 33):
            random_intervention = intervention_from_random_projection(
                fitting_mean, 10, 3, random_seed
            )
            random_components = orthogonal_components(
                state_values,
                OrthogonalEraser(
                    center=random_intervention.center,
                    directions=random_intervention.state_decoder,
                ),
            )
            random_prototypes = component_prototypes(
                random_components,
                partition.prototype_indices,
                prototype_labels,
                class_count=4,
            )
            random_condition, random_mse = magnitude_matched_condition(
                reference_mse,
                random_components[partition.prototype_indices],
                prototype_labels,
                random_intervention,
                random_prototypes,
            )
            random_measurements.append({
                "seed": random_seed,
                "scale": random_condition.intervention.displacement_scale,
                "mse": random_mse,
                "prototypes": random_prototypes.tolist(),
            })

        target_ids = np.tile(np.asarray(OPPONENT_ACTION_IDS), len(fitting_indices) // 4)
        distributions, counts = empirical_action_distributions(
            target_ids,
            style_labels,
            situation_ids,
            partition.behavior_indices,
            OPPONENT_ACTION_IDS,
            class_count=4,
            situation_count=3,
        )
        effect_values = np.random.default_rng(42).normal(
            size=(4, len(fitting_indices))
        )
        interval = stratified_cross_style_interval(
            effect_values,
            style_labels,
            situation_ids,
            situation_count=3,
            repetitions=100,
            random_seed=42,
        )
        return {
            "prototype_indices": partition.prototype_indices.tolist(),
            "behavior_indices": partition.behavior_indices.tolist(),
            "true_prototypes": true_prototypes.tolist(),
            "shuffled_prototypes": shuffled_prototypes.tolist(),
            "shuffled_scale": shuffled_condition.intervention.displacement_scale,
            "shuffled_mse": shuffled_mse,
            "random_controls": random_measurements,
            "behavior_distributions": distributions.tolist(),
            "behavior_counts": counts.tolist(),
            "bootstrap": interval,
        }

    assert fitting_measurements() == fitting_measurements()


def test_real_checkpoint_patch_changes_finite_logits() -> None:
    checkpoint_path = Path("training/checkpoints/seed0/step_008439.pt")
    token_path = Path("data/full/val_tokens.npy")
    vocabulary_path = Path("data/full/vocab.json")
    style_path = Path("data/full/val_styles.npy")
    if not all(path.exists() for path in (
        checkpoint_path, token_path, vocabulary_path, style_path
    )):
        raise AssertionError("Downloaded probing artifacts are required for integration")

    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))["vocab"]
    all_style_labels = np.load(style_path)
    selected_indices = np.sort(np.concatenate([
        np.flatnonzero(all_style_labels == style_id)[:2] for style_id in range(4)
    ]))
    token_rows = np.asarray(np.load(token_path, mmap_mode="r")[selected_indices])
    style_labels = all_style_labels[selected_indices]
    opponent_action_ids = tuple(vocabulary.index(name) for name in OPPONENT_ACTIONS)
    positions, _ = find_next_opponent_targets(
        token_rows, vocabulary.index("[HAND]"), opponent_action_ids
    )
    model, _ = load_checkpoint(str(checkpoint_path), device="cpu")
    states, untouched_logits = extract_predictor_states_and_logits(
        model, token_rows, positions, batch_size=8
    )
    fitting_indices = np.arange(8)
    eraser = fit_leace(states, fitting_indices, style_labels, class_count=4)
    intervention = intervention_from_leace(eraser)
    components = leace_components(states, eraser)
    prototypes = component_prototypes(
        components, fitting_indices, style_labels, class_count=4
    )
    replacements = np.repeat(prototypes[0][np.newaxis, :], 8, axis=0)

    changed_logits = run_patch_logits(
        model, token_rows, positions, replacements, intervention, batch_size=8
    )

    assert changed_logits.shape == untouched_logits.shape == (8, 68)
    assert np.isfinite(changed_logits).all()
    assert np.max(np.abs(changed_logits - untouched_logits)) > 0
