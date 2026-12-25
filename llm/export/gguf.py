"""GGUF conversion is not available for this hybrid architecture yet."""


def export_gguf(source, output):
    raise NotImplementedError(
        "GGUF export needs architecture support for the attention and DeltaNet hybrid. "
        "Export a Hugging Face directory first, then convert it after that support exists."
    )
