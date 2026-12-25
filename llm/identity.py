"""Public names for released base models."""

FIRST_LIGHT_PARAMETERS = 174_393_232
FIRST_LIGHT = {
    "id": "first-light-174m-base",
    "display_name": "First Light 174M",
    "stage": "base",
    "parameters": FIRST_LIGHT_PARAMETERS,
}


def identity_for(config_name, parameters):
    if parameters == FIRST_LIGHT_PARAMETERS:
        return dict(FIRST_LIGHT)
    return {
        "id": config_name,
        "display_name": config_name,
        "stage": "base",
        "parameters": parameters,
    }


def model_card(identity, step=None):
    step_line = f"Checkpoint step: {step:,}\n" if isinstance(step, int) else ""
    return (
        f"# {identity['display_name']}\n\n"
        f"Formal id: `{identity['id']}`\n\n"
        f"Stage: {identity['stage']}\n\n"
        f"Parameters: {identity['parameters']:,}\n\n"
        f"{step_line}"
        "This is the original pretrained base model. It continues text and is not instruction-tuned.\n"
    )
