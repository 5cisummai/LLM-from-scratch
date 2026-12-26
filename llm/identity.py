"""Public names for released First Light models."""

FIRST_LIGHT_PARAMETERS = 174_393_232
FIRST_LIGHT = {
    "id": "first-light-174m-pretrained",
    "display_name": "First Light 174M",
    "stage": "pretrained",
    "parameters": FIRST_LIGHT_PARAMETERS,
}
FIRST_LIGHT_BASE_0 = {
    "id": "first-light-174m-base-0",
    "display_name": "First Light 174M Base-0",
    "stage": "base-0",
    "parameters": FIRST_LIGHT_PARAMETERS,
}
FIRST_LIGHT_V1_BASE = {
    "id": "first-light-174m-v1-base",
    "display_name": "First Light 174M V1 Base",
    "stage": "v1-base",
    "parameters": FIRST_LIGHT_PARAMETERS,
}
RELEASES = {
    "v1-base": FIRST_LIGHT_V1_BASE,
    "pretrained": FIRST_LIGHT,
    "base-0": FIRST_LIGHT_BASE_0,
}


def identity_for(config_name, parameters, *, stage=None):
    if parameters == FIRST_LIGHT_PARAMETERS:
        if stage in RELEASES:
            return dict(RELEASES[stage])
        if stage in (None, "pretrained"):
            return dict(FIRST_LIGHT)
        return {
            "id": f"first-light-174m-{stage}",
            "display_name": f"First Light 174M {stage}",
            "stage": stage,
            "parameters": parameters,
        }
    return {
        "id": config_name,
        "display_name": config_name,
        "stage": stage or "pretrained",
        "parameters": parameters,
    }


def model_card(identity, step=None):
    step_line = f"Checkpoint step: {step:,}\n" if isinstance(step, int) else ""
    stage = str(identity["stage"])
    if stage == "v1-base" or stage.startswith("base"):
        description = "This is a continued-pretraining base model. It continues text and is not instruction-tuned.\n"
    else:
        description = "This is the original pretrained model. It continues text and is not instruction-tuned.\n"
    return (
        f"# {identity['display_name']}\n\n"
        f"Formal id: `{identity['id']}`\n\n"
        f"Stage: {identity['stage']}\n\n"
        f"Parameters: {identity['parameters']:,}\n\n"
        f"{step_line}"
        f"{description}"
    )
