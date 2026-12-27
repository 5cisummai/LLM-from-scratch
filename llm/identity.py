"""Public names for released First Light models."""

FIRST_LIGHT_PARAMETERS = 174_393_232
FIRST_LIGHT_VERSION = "0.1"
FIRST_LIGHT_PREFIX = "first-light-174m-v0.1"
FIRST_LIGHT_DISPLAY = "First Light 174M v0.1"
FIRST_LIGHT = {
    "id": f"{FIRST_LIGHT_PREFIX}-pretrained",
    "display_name": f"{FIRST_LIGHT_DISPLAY} Pretrained",
    "stage": "pretrained",
    "parameters": FIRST_LIGHT_PARAMETERS,
    "release_version": FIRST_LIGHT_VERSION,
}
FIRST_LIGHT_BASE_0 = {
    "id": f"{FIRST_LIGHT_PREFIX}-base-0",
    "display_name": f"{FIRST_LIGHT_DISPLAY} Base-0",
    "stage": "base-0",
    "parameters": FIRST_LIGHT_PARAMETERS,
    "release_version": FIRST_LIGHT_VERSION,
}
FIRST_LIGHT_V1_BASE = {
    "id": f"{FIRST_LIGHT_PREFIX}-base",
    "display_name": f"{FIRST_LIGHT_DISPLAY} Base",
    "stage": "v1-base",
    "parameters": FIRST_LIGHT_PARAMETERS,
    "release_version": FIRST_LIGHT_VERSION,
}
FIRST_LIGHT_DISTILL_V1 = {
    "id": f"{FIRST_LIGHT_PREFIX}-distill",
    "display_name": f"{FIRST_LIGHT_DISPLAY} Distill",
    "stage": "distill-v1",
    "parameters": FIRST_LIGHT_PARAMETERS,
    "release_version": FIRST_LIGHT_VERSION,
}
FIRST_LIGHT_SFT_EPOCH_1 = {
    "id": f"{FIRST_LIGHT_PREFIX}-sft-epoch-1",
    "display_name": f"{FIRST_LIGHT_DISPLAY} SFT · Epoch 1",
    "stage": "sft-epoch-1",
    "parameters": FIRST_LIGHT_PARAMETERS,
    "release_version": FIRST_LIGHT_VERSION,
}
FIRST_LIGHT_SFT_EPOCH_2 = {
    **FIRST_LIGHT_SFT_EPOCH_1,
    "id": f"{FIRST_LIGHT_PREFIX}-sft-epoch-2",
    "display_name": f"{FIRST_LIGHT_DISPLAY} SFT · Epoch 2",
    "stage": "sft-epoch-2",
}
FIRST_LIGHT_DPO_PILOT = {
    "id": f"{FIRST_LIGHT_PREFIX}-dpo-pilot",
    "display_name": f"{FIRST_LIGHT_DISPLAY} DPO Pilot",
    "stage": "dpo-pilot",
    "parameters": FIRST_LIGHT_PARAMETERS,
    "release_version": FIRST_LIGHT_VERSION,
}
RELEASES = {
    "sft-epoch-1": FIRST_LIGHT_SFT_EPOCH_1,
    "sft-epoch-2": FIRST_LIGHT_SFT_EPOCH_2,
    "dpo-pilot": FIRST_LIGHT_DPO_PILOT,
    "distill-v1": FIRST_LIGHT_DISTILL_V1,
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
            "id": f"{FIRST_LIGHT_PREFIX}-{stage}",
            "display_name": f"{FIRST_LIGHT_DISPLAY} {stage}",
            "stage": stage,
            "parameters": parameters,
            "release_version": FIRST_LIGHT_VERSION,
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
    if stage == "distill-v1":
        description = (
            "Single-turn response distillation from First Light 174M v0.1 SFT Epoch 2 "
            "using Qwen3.5-4B answers and screened SFT replay.\n\n"
            "Load this custom architecture with the project’s llm.inference.load_mlx. "
            "Use BOS followed by `User: <question>\\nAssistant:\\n`. "
            "Answers may repeat or contain factual and arithmetic errors.\n"
        )
    elif stage.startswith("sft-"):
        description = "Supervised fine-tuning from the v0.1 base model; use the User/Assistant prompt format. Experimental, not a production model.\n"
    elif stage.startswith("dpo"):
        description = "Experimental direct preference optimization pilot initialized from v0.1 Distill.\n"
    elif stage == "v1-base" or stage.startswith("base"):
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
