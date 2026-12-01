from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vision_language_benchmarks.atomic import content_hash
from vision_language_benchmarks.registry import ProtocolName

CLIP_BENCHMARK_COMMIT = "ee14a9a8a9bcde09d51f4a4b1dff5a75182a3596"

CLIP_BENCHMARK_CIFAR_TEMPLATES: tuple[str, ...] = (
    "a photo of a {c}.",
    "a blurry photo of a {c}.",
    "a black and white photo of a {c}.",
    "a low contrast photo of a {c}.",
    "a high contrast photo of a {c}.",
    "a bad photo of a {c}.",
    "a good photo of a {c}.",
    "a photo of a small {c}.",
    "a photo of a big {c}.",
    "a photo of the {c}.",
    "a blurry photo of the {c}.",
    "a black and white photo of the {c}.",
    "a low contrast photo of the {c}.",
    "a high contrast photo of the {c}.",
    "a bad photo of the {c}.",
    "a good photo of the {c}.",
    "a photo of the small {c}.",
    "a photo of the big {c}.",
)

CLIP_SINGLE_TEMPLATE = "a photo of a {c}."
SIGLIP2_SINGLE_TEMPLATE = "This is a photo of a {c}."
DINOTXT_SINGLE_TEMPLATE = "a photo of a {c}."
QWEN3_VL_DEFAULT_INSTRUCTION = "Represent the user's input."
QWEN3_VL_RETRIEVAL_QUERY_INSTRUCTION = (
    "Retrieve images or text relevant to the user's query."
)


def model_input_policy(
    model_key: str,
    task: str,
    protocol: ProtocolName,
    dataset_key: str | None = None,
) -> dict[str, Any] | None:
    if dataset_key is not None and dataset_key.startswith("vidore_v3_"):
        if task != "retrieval" or protocol != "p2":
            raise ValueError("ViDoRe v3 uses P2 text-query-to-page retrieval.")
        if model_key in {
            "openvlclip_granite_vision_r2",
            "openvlclip_granite_vision_r2_maxsim",
        }:
            return {
                "name": "vidore_v3_granite_query_page_v1",
                "query": "OpenVLCLIP encode_texts() query route; raw English query",
                "document": "OpenVLCLIP encode_image() document route; NaFlex page image",
                "scoring": (
                    "MultiVectorEncoder MaxSim over valid 128D token vectors"
                    if model_key.endswith("_maxsim")
                    else "cosine similarity over normalized 768D single vectors"
                ),
            }
        if model_key == "embeddinggemma2":
            return {
                "name": "vidore_v3_embeddinggemma_searchquery_v1",
                "query": "official SearchQuery task instruction",
                "document": "image embedding from the model's official image encoder",
                "scoring": "cosine similarity over normalized single vectors",
            }
        if model_key == "openvlclip_clipstral":
            return {
                "name": "vidore_v3_clipstral_query_page_v1",
                "query": "OpenVLCLIP encode_texts() on the unmodified English query",
                "document": "OpenVLCLIP encode_image() on the document page image",
                "scoring": "cosine similarity over normalized single vectors",
            }
        return None
    if model_key != "openvlclip_qwen3_vl_embedding_2b":
        return None
    if task == "classification":
        if protocol == "p0":
            return {
                "name": "qwen3_vl_p0_common_templates_v1",
                "instruction": QWEN3_VL_DEFAULT_INSTRUCTION,
                "label_rendering": "dataset class names unchanged",
            }
        if protocol == "p1":
            return {
                "name": "qwen3_vl_p1_plain_labels_v1",
                "instruction": QWEN3_VL_DEFAULT_INSTRUCTION,
                "label_rendering": "replace underscores with spaces",
            }
        raise ValueError("P2 is a paired-language retrieval protocol, not classification.")
    if task == "retrieval" and protocol == "p2":
        return {
            "name": "qwen3_vl_directional_retrieval_instructions_v1",
            "text_to_image": {
                "role": "query",
                "instruction": QWEN3_VL_RETRIEVAL_QUERY_INSTRUCTION,
            },
            "image_to_text": {
                "role": "document",
                "instruction": QWEN3_VL_DEFAULT_INSTRUCTION,
            },
        }
    raise ValueError(f"Unsupported Qwen3-VL input policy for {task!r} {protocol!r}.")


def classification_prompt_groups(
    classnames: Sequence[str],
    protocol: ProtocolName,
    model_key: str,
) -> tuple[list[list[str]], str, str]:
    if protocol == "p0":
        templates = CLIP_BENCHMARK_CIFAR_TEMPLATES
        prompt_policy = "clip_benchmark_zeroshot_templates"
    elif protocol == "p1":
        if model_key == "embeddinggemma2":
            templates = ("{c}",)
            prompt_policy = "model_native_classification_task"
        elif model_key == "siglip2_base_224":
            templates = (SIGLIP2_SINGLE_TEMPLATE,)
            prompt_policy = "siglip2_model_card_photo_prompt"
        elif model_key == "openvlclip_siglip2_base":
            templates = (SIGLIP2_SINGLE_TEMPLATE,)
            prompt_policy = "openvlclip_siglip2_fixres_model_card_photo_prompt"
        elif model_key == "openvlclip_siglip2_naflex_base":
            templates = (SIGLIP2_SINGLE_TEMPLATE,)
            prompt_policy = "openvlclip_siglip2_naflex_model_card_photo_prompt"
        elif model_key == "openvlclip_qwen3_vl_embedding_2b":
            templates = ("{c}",)
            prompt_policy = "qwen3_vl_default_instruction_spaced_labels"
        elif model_key == "openvlclip_clipstral":
            templates = (CLIP_SINGLE_TEMPLATE,)
            prompt_policy = "clipstral_single_photo_template"
        elif model_key == "dinov2_dinotxt":
            templates = (DINOTXT_SINGLE_TEMPLATE,)
            prompt_policy = "dinotxt_p1_single_photo_template"
        else:
            templates = (CLIP_SINGLE_TEMPLATE,)
            prompt_policy = "model_native_single_photo_template"
    else:
        raise ValueError("P2 is a paired-language retrieval protocol, not classification.")

    prompt_classnames = list(classnames)
    if model_key == "openvlclip_qwen3_vl_embedding_2b" and protocol == "p1":
        prompt_classnames = [name.replace("_", " ") for name in classnames]

    groups = [
        [template.format(c=name) for template in templates]
        for name in prompt_classnames
    ]
    hash_payload: dict[str, Any] = {"templates": templates, "classes": classnames}
    if prompt_classnames != list(classnames):
        hash_payload["rendered_classes"] = prompt_classnames
    return groups, prompt_policy, content_hash(hash_payload)


def retrieval_prompt_name(model_key: str) -> str | None:
    return "SearchQuery" if model_key == "embeddinggemma2" else None


def classification_prompt_name(model_key: str) -> str | None:
    return "Classification" if model_key == "embeddinggemma2" else None
