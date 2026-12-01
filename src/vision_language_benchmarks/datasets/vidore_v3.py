from __future__ import annotations

import importlib
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from vision_language_benchmarks.atomic import content_hash
from vision_language_benchmarks.errors import DataIntegrityError, DatasetUnavailableError

ENGLISH_CONFIGS = ("english-corpus", "english-queries", "english-qrels")


@dataclass(frozen=True, slots=True)
class VidoreV3Spec:
    key: str
    name: str
    repository: str
    revision: str
    page_count: int
    query_count: int


VIDORE_V3_SPECS: dict[str, VidoreV3Spec] = {
    "vidore_v3_hr": VidoreV3Spec(
        "vidore_v3_hr",
        "ViDoRe v3 — Human Resources",
        "vidore/vidore_v3_hr_mteb_format",
        "bc7d43d64815ed30f664168c8052106484aba7fd",
        1_110,
        318,
    ),
    "vidore_v3_finance_en": VidoreV3Spec(
        "vidore_v3_finance_en",
        "ViDoRe v3 — Finance (English)",
        "vidore/vidore_v3_finance_en_mteb_format",
        "fa78cb14152b3dde8c5defdc4e3ddf50de69dfeb",
        2_942,
        309,
    ),
    "vidore_v3_industrial": VidoreV3Spec(
        "vidore_v3_industrial",
        "ViDoRe v3 — Industrial",
        "vidore/vidore_v3_industrial_mteb_format",
        "f732b725cf4a70803210edfe265a04f8bd5328f6",
        5_244,
        283,
    ),
    "vidore_v3_pharmaceuticals": VidoreV3Spec(
        "vidore_v3_pharmaceuticals",
        "ViDoRe v3 — Pharmaceuticals",
        "vidore/vidore_v3_pharmaceuticals_mteb_format",
        "237ed4f43c7fb3c4df07ec4e9dd0a4366be555b0",
        2_313,
        364,
    ),
    "vidore_v3_computer_science": VidoreV3Spec(
        "vidore_v3_computer_science",
        "ViDoRe v3 — Computer Science",
        "vidore/vidore_v3_computer_science_mteb_format",
        "fb7fb69f81f7db62790f40494124b8ad22b424ab",
        1_360,
        215,
    ),
    "vidore_v3_energy": VidoreV3Spec(
        "vidore_v3_energy",
        "ViDoRe v3 — Energy",
        "vidore/vidore_v3_energy_mteb_format",
        "84fca99e5978604bae30f2436eacb6dbaa0532e9",
        2_225,
        308,
    ),
    "vidore_v3_physics": VidoreV3Spec(
        "vidore_v3_physics",
        "ViDoRe v3 — Physics",
        "vidore/vidore_v3_physics_mteb_format",
        "2c18ef90ab3ef93a9d86ecc6521cdae2a29f8300",
        1_674,
        302,
    ),
    "vidore_v3_finance_fr": VidoreV3Spec(
        "vidore_v3_finance_fr",
        "ViDoRe v3 — Finance (French documents, English queries)",
        "vidore/vidore_v3_finance_fr_mteb_format",
        "8a2adfda85a7967c7252129703d9b3c7c9f038a9",
        2_384,
        320,
    ),
}


@dataclass(slots=True)
class VidoreV3Data:
    corpus: Any
    corpus_images: Any
    corpus_ids: list[str]
    query_ids: list[str]
    queries: list[str]
    qrels: dict[str, dict[str, int]]
    record: dict[str, Any]


def _column(columns: list[str], candidates: tuple[str, ...], name: str) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise DataIntegrityError(
        f"ViDoRe {name} has no supported column; found {', '.join(columns)}."
    )


def _file_manifest(api: Any, spec: VidoreV3Spec) -> list[dict[str, Any]]:
    info = api.dataset_info(
        spec.repository,
        revision=spec.revision,
        files_metadata=True,
        token=False,
    )
    if info.sha != spec.revision:
        raise DataIntegrityError(
            f"{spec.repository} resolved to {info.sha}, not pinned revision {spec.revision}."
        )
    files = []
    for sibling in info.siblings:
        config = sibling.rfilename.split("/", maxsplit=1)[0]
        if (
            config not in ENGLISH_CONFIGS
            or not sibling.rfilename.endswith(".parquet")
            or "/test-" not in f"/{sibling.rfilename}"
        ):
            continue
        lfs = getattr(sibling, "lfs", None)
        files.append(
            {
                "path": sibling.rfilename,
                "size_bytes": sibling.size,
                "sha256": getattr(lfs, "sha256", None),
                "git_blob_sha": sibling.blob_id,
            }
        )
    files.sort(key=lambda item: item["path"])
    configs = {item["path"].split("/", maxsplit=1)[0] for item in files}
    if configs != set(ENGLISH_CONFIGS):
        raise DataIntegrityError(
            f"{spec.repository} is missing one or more pinned English test data files."
        )
    return files


@lru_cache(maxsize=len(VIDORE_V3_SPECS))
def load_vidore_v3_data(dataset_key: str) -> VidoreV3Data:
    try:
        spec = VIDORE_V3_SPECS[dataset_key]
    except KeyError as error:
        raise ValueError(f"Unknown ViDoRe v3 dataset: {dataset_key!r}.") from error

    try:
        datasets = importlib.import_module("datasets")
        hub = importlib.import_module("huggingface_hub")
    except ImportError as error:
        raise DatasetUnavailableError(
            "ViDoRe v3 loading requires the project 'vidore' extra."
        ) from error

    from vision_language_benchmarks.adapters.base import configure_huggingface_cache

    cache_dir = configure_huggingface_cache() / "datasets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    loaded = {
        config: datasets.load_dataset(
            spec.repository,
            name=config,
            split="test",
            revision=spec.revision,
            cache_dir=str(cache_dir),
            token=False,
        )
        for config in ENGLISH_CONFIGS
    }
    corpus, queries, qrels_dataset = (
        loaded["english-corpus"],
        loaded["english-queries"],
        loaded["english-qrels"],
    )

    corpus_id_column = _column(corpus.column_names, ("_id", "id"), "corpus")
    image_column = _column(corpus.column_names, ("image",), "corpus image")
    query_id_column = _column(queries.column_names, ("_id", "id"), "queries")
    query_text_column = _column(queries.column_names, ("text", "query"), "queries")
    qrel_query_column = _column(qrels_dataset.column_names, ("query-id", "query_id"), "qrels")
    qrel_corpus_column = _column(qrels_dataset.column_names, ("corpus-id", "corpus_id"), "qrels")
    qrel_score_column = _column(qrels_dataset.column_names, ("score", "relevance"), "qrels")

    corpus_ids = [str(value) for value in corpus[corpus_id_column]]
    query_ids = [str(value) for value in queries[query_id_column]]
    query_texts = [str(value).strip() for value in queries[query_text_column]]
    if len(corpus_ids) != spec.page_count or len(query_ids) != spec.query_count:
        raise DataIntegrityError(
            f"{spec.repository} has {len(corpus_ids)} pages and {len(query_ids)} queries; "
            f"expected {spec.page_count} and {spec.query_count}."
        )
    if (
        any(not value or value == "None" for value in corpus_ids)
        or len(set(corpus_ids)) != len(corpus_ids)
    ):
        raise DataIntegrityError(f"{spec.repository} corpus IDs are empty or duplicated.")
    if (
        any(not value or value == "None" for value in query_ids)
        or len(set(query_ids)) != len(query_ids)
    ):
        raise DataIntegrityError(f"{spec.repository} query IDs are empty or duplicated.")
    if any(not value for value in query_texts):
        raise DataIntegrityError(f"{spec.repository} contains an empty English query.")

    query_id_set = set(query_ids)
    corpus_id_set = set(corpus_ids)
    qrels_by_query: dict[str, dict[str, int]] = defaultdict(dict)
    filtered_qrel_count = 0
    raw_qrel_count = len(qrels_dataset)
    for query_id, corpus_id, raw_score in zip(
        qrels_dataset[qrel_query_column],
        qrels_dataset[qrel_corpus_column],
        qrels_dataset[qrel_score_column],
        strict=True,
    ):
        query_id = str(query_id)
        if query_id not in query_id_set:
            filtered_qrel_count += 1
            continue
        corpus_id = str(corpus_id)
        if corpus_id not in corpus_id_set:
            raise DataIntegrityError(
                f"ViDoRe qrels reference unknown corpus ID {corpus_id!r}."
            )
        if isinstance(raw_score, bool):
            raise DataIntegrityError("ViDoRe qrels relevance scores must be numeric.")
        try:
            score = int(raw_score)
        except (TypeError, ValueError, OverflowError) as error:
            raise DataIntegrityError(
                "ViDoRe qrels contain a non-integer relevance score."
            ) from error
        if score < 0 or score != raw_score:
            raise DataIntegrityError("ViDoRe qrels relevance scores must be non-negative integers.")
        existing_score = qrels_by_query[query_id].get(corpus_id)
        if existing_score is not None:
            raise DataIntegrityError(
                f"Duplicate ViDoRe qrel for query {query_id!r} and corpus {corpus_id!r}."
            )
        qrels_by_query[query_id][corpus_id] = score

    missing_positive = [
        query_id
        for query_id in query_ids
        if not any(score > 0 for score in qrels_by_query.get(query_id, {}).values())
    ]
    if missing_positive:
        raise DataIntegrityError(
            f"{len(missing_positive)} English queries have no positive qrel; "
            f"first missing ID {missing_positive[0]!r}."
        )

    file_manifest = _file_manifest(hub.HfApi(token=False), spec)
    corpus_files = [
        item for item in file_manifest if item["path"].startswith("english-corpus/")
    ]
    annotation_files = [
        item
        for item in file_manifest
        if item["path"].startswith(("english-queries/", "english-qrels/"))
    ]
    qrels_payload = [
        (query_id, corpus_id, score)
        for query_id in query_ids
        for corpus_id, score in sorted(qrels_by_query[query_id].items())
    ]
    dataset_checksum = content_hash(
        {
            "repository": spec.repository,
            "revision": spec.revision,
            "files": file_manifest,
            "corpus_ids": corpus_ids,
            "queries": list(zip(query_ids, query_texts, strict=True)),
            "qrels": qrels_payload,
        }
    )
    record = {
        "dataset": dataset_key,
        "version": spec.revision,
        "repository": spec.repository,
        "download_source": f"https://huggingface.co/datasets/{spec.repository}",
        "license": "CC BY 4.0; cite ViDoRe v3 and preserve dataset attribution.",
        "license_status": "verified_attribution_required",
        "dataset_terms_confirmed": False,
        "split": "English test corpus, queries, and qrels",
        "expected_sample_count": spec.page_count,
        "actual_sample_count": len(corpus_ids),
        "expected_text_count": spec.query_count,
        "actual_text_count": len(query_ids),
        "qrel_row_count": sum(len(values) for values in qrels_by_query.values()),
        "positive_qrel_count": sum(
            score > 0 for values in qrels_by_query.values() for score in values.values()
        ),
        "filtered_non_english_qrel_count": filtered_qrel_count,
        "unfiltered_qrel_row_count": raw_qrel_count,
        "corpus_fingerprint": getattr(corpus, "_fingerprint", None),
        "query_fingerprint": getattr(queries, "_fingerprint", None),
        "qrels_fingerprint": getattr(qrels_dataset, "_fingerprint", None),
        "dataset_source_file_checksums": file_manifest,
        "corpus_files_sha256": content_hash(corpus_files),
        "annotation_files_sha256": content_hash(annotation_files),
        "annotation_source": content_hash(
            {
                "queries": list(zip(query_ids, query_texts, strict=True)),
                "qrels": qrels_payload,
            }
        ),
        "dataset_checksum": dataset_checksum,
        "data_integrity_status": (
            "verified against pinned Hugging Face revision, English test shard checksums, "
            "ordered corpus/query IDs, and filtered qrels"
        ),
    }
    return VidoreV3Data(
        corpus=corpus,
        corpus_images=corpus.select_columns([image_column]),
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        queries=query_texts,
        qrels=dict(qrels_by_query),
        record=record,
    )


def prepare_vidore_v3_dataset(dataset_key: str) -> dict[str, Any]:
    return load_vidore_v3_data(dataset_key).record
