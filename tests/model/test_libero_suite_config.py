import pytest

from examples.LIBERO.suite_config import (
    LIBERO_PRO_BASE_SUITES,
    LIBERO_PRO_PACKAGED_PERTURBATIONS,
    LIBERO_PRO_PERTURBATIONS,
    build_packaged_libero_pro_suite_matrix,
    build_libero_pro_suite_matrix,
    ensure_suite_registered,
    get_suite_max_steps,
    parse_task_ids,
)


@pytest.mark.parametrize(
    ("suite_name", "max_steps"),
    [
        ("libero_spatial", 220),
        ("libero_spatial_lan", 220),
        ("libero_spatial_object", 220),
        ("libero_spatial_swap", 220),
        ("libero_spatial_task", 220),
        ("libero_spatial_env", 220),
        ("libero_object", 280),
        ("libero_object_lan", 280),
        ("libero_goal", 300),
        ("libero_goal_task", 300),
        ("libero_10", 520),
        ("libero_10_env", 520),
        ("libero_90", 400),
    ],
)
def test_get_suite_max_steps_for_libero_and_libero_pro(suite_name, max_steps):
    assert get_suite_max_steps(suite_name) == max_steps


def test_get_suite_max_steps_rejects_unknown_suite():
    with pytest.raises(ValueError, match="Unknown LIBERO task suite"):
        get_suite_max_steps("libero_goal_unknown")


def test_libero_pro_matrix_is_official_four_by_five_order():
    suites = build_libero_pro_suite_matrix()
    assert len(suites) == len(LIBERO_PRO_BASE_SUITES) * len(LIBERO_PRO_PERTURBATIONS)
    assert suites[:5] == [
        "libero_goal_lan",
        "libero_goal_object",
        "libero_goal_swap",
        "libero_goal_task",
        "libero_goal_env",
    ]
    assert suites[-5:] == [
        "libero_10_lan",
        "libero_10_object",
        "libero_10_swap",
        "libero_10_task",
        "libero_10_env",
    ]


def test_packaged_libero_pro_matrix_excludes_dynamic_env_suites():
    suites = build_packaged_libero_pro_suite_matrix()
    assert len(suites) == len(LIBERO_PRO_BASE_SUITES) * len(LIBERO_PRO_PACKAGED_PERTURBATIONS)
    assert suites == [
        "libero_goal_lan",
        "libero_goal_object",
        "libero_goal_swap",
        "libero_goal_task",
        "libero_spatial_lan",
        "libero_spatial_object",
        "libero_spatial_swap",
        "libero_spatial_task",
        "libero_object_lan",
        "libero_object_object",
        "libero_object_swap",
        "libero_object_task",
        "libero_10_lan",
        "libero_10_object",
        "libero_10_swap",
        "libero_10_task",
    ]


def test_ensure_suite_registered_accepts_present_suite():
    suite_name = ensure_suite_registered(
        "libero_goal_lan",
        {"libero_goal_lan": object, "libero_goal_task": object},
    )
    assert suite_name == "libero_goal_lan"


def test_ensure_suite_registered_rejects_missing_suite_with_available_names():
    with pytest.raises(ValueError, match="Available suites: libero_goal_lan, libero_goal_task"):
        ensure_suite_registered(
            "libero_goal_env",
            {"libero_goal_lan": object, "libero_goal_task": object},
        )


@pytest.mark.parametrize(
    ("raw_task_ids", "expected"),
    [
        ("", list(range(10))),
        ("0", [0]),
        ("0,3,9", [0, 3, 9]),
        (" 1, 2 ", [1, 2]),
    ],
)
def test_parse_task_ids_accepts_empty_or_comma_separated_ids(raw_task_ids, expected):
    assert parse_task_ids(raw_task_ids, num_tasks=10) == expected


@pytest.mark.parametrize("raw_task_ids", ["-1", "10", "a", "0,,1"])
def test_parse_task_ids_rejects_invalid_ids(raw_task_ids):
    with pytest.raises(ValueError):
        parse_task_ids(raw_task_ids, num_tasks=10)
