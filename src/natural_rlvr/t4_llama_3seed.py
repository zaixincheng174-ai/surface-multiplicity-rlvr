"""Independent Llama replication using the frozen Qwen development choices."""

from t3_main_3seed import run as paired_run


def run(folder, freezes, factory, *, rubric_freeze=None, **protocol):
    return paired_run(
        "t4", folder, freezes, factory, rubric_freeze=rubric_freeze, **protocol
    )


if __name__ == "__main__":
    from t3_smoke import entry

    entry("t4")
