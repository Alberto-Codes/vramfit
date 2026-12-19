from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tests.unit.conftest import make_map
from vramfit.adapters.outbound.json_common import ArtifactError
from vramfit.adapters.outbound.sensitivity_map_json import (
    MAP_SCHEMA_VERSION,
    load_sensitivity_map,
    map_from_dict,
    map_to_dict,
    save_sensitivity_map,
)
from vramfit.adapters.outbound.sensitivity_map_scan_json import (
    DIGEST_RECORDED_FROM,
    MARK_REQUIRED_FROM,
)

DIGEST = "74f2665d6e6925fc2c17dec644bec9e87df478a0f1836822125e8acbb3777806"


def map_with_calibration_content(
    schema: int = DIGEST_RECORDED_FROM, **scan: object
) -> dict:
    """Build a map that records the calibration file's content identity.

    The digest and its byte count arrived with schema 4 (#586), and
    the mark and its revision with schema 5 (#589), so the reader
    refuses each of the four below the version that raised it. The
    default is the first producer that could write a digest, whose
    absent mark reads as `measured`.

    Args:
        schema: The version the document declares.
        scan: Fields to set on the ``scan`` object.

    Returns:
        A raw map dict a producer at that version could emit.
    """
    raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
    raw["vramfit_schema"] = schema
    raw["scan"].update(scan)
    return raw


@pytest.mark.unit
class TestSensitivityMap:
    def test_round_trip_preserves_data(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert again == map_
        assert map_.groups[0].sensitivity == {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3}
        assert map_.scan.precisions == (8, 4, 3, 2)

    def test_load_file_round_trip_equals_original(self, tmp_path) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        map_ = map_from_dict(raw)
        path = tmp_path / "map.json"

        save_sensitivity_map(map_, path)

        assert load_sensitivity_map(path) == map_
        assert path.read_text().endswith("\n")

    def test_absent_within_group_defaults_to_rtn(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        assert "within_group" not in raw["scan"]

        map_ = map_from_dict(raw)

        assert map_.scan.within_group == "rtn-block32"

    def test_within_group_round_trips(self) -> None:
        raw = make_map([("g0", 1000, {3: 0.2, 2: 0.3})], precisions=(3, 2))
        raw["scan"]["within_group"] = "kquant-ref"

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert map_.scan.within_group == "kquant-ref"
        assert again == map_

    def test_empty_within_group_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["within_group"] = ""

        with pytest.raises(ArtifactError, match="within_group"):
            map_from_dict(raw)

    def test_absent_imatrix_defaults_to_none(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        assert "imatrix" not in raw["scan"]

        map_ = map_from_dict(raw)

        assert map_.scan.imatrix is None

    def test_null_imatrix_loads_as_none(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["imatrix"] = None

        map_ = map_from_dict(raw)

        assert map_.scan.imatrix is None

    def test_assisted_map_round_trips_the_imatrix(self) -> None:
        raw = make_map([("g0", 1000, {3: 0.2, 2: 0.3})], precisions=(3, 2))
        raw["scan"]["within_group"] = "kquant-imx"
        raw["scan"]["imatrix"] = "/runs/model.imatrix.gguf"

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert map_.scan.within_group == "kquant-imx"
        assert map_.scan.imatrix == "/runs/model.imatrix.gguf"
        assert again == map_

    def test_assisted_token_without_imatrix_rejected(self) -> None:
        # A map claiming assistance without naming its imatrix is
        # corrupted provenance (ADR-0020).
        raw = make_map([("g0", 1000, {3: 0.2, 2: 0.3})], precisions=(3, 2))
        raw["scan"]["within_group"] = "kquant-imx"

        with pytest.raises(ArtifactError, match="imatrix"):
            map_from_dict(raw)

    def test_imatrix_without_the_assisted_token_rejected(self) -> None:
        raw = make_map([("g0", 1000, {3: 0.2, 2: 0.3})], precisions=(3, 2))
        raw["scan"]["within_group"] = "kquant-ref"
        raw["scan"]["imatrix"] = "/runs/model.imatrix.gguf"

        with pytest.raises(ArtifactError, match="kquant-imx"):
            map_from_dict(raw)

    def test_assisted_q0_map_round_trips_the_imatrix(self) -> None:
        # The q0-imx token pairs with scan.imatrix exactly like
        # kquant-imx (ADR-0018, 2026-08-21 amendment, decision 6).
        raw = make_map([("g0", 1000, {4: 0.2, 2: 0.3})], precisions=(4, 2))
        raw["scan"]["within_group"] = "q0-imx"
        raw["scan"]["imatrix"] = "/runs/model.imatrix.gguf"

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert map_.scan.within_group == "q0-imx"
        assert map_.scan.imatrix == "/runs/model.imatrix.gguf"
        assert again == map_

    def test_q0_imx_token_without_imatrix_rejected(self) -> None:
        raw = make_map([("g0", 1000, {4: 0.2, 2: 0.3})], precisions=(4, 2))
        raw["scan"]["within_group"] = "q0-imx"

        with pytest.raises(ArtifactError, match="imatrix"):
            map_from_dict(raw)

    def test_imatrix_on_a_q0_ref_map_rejected(self) -> None:
        raw = make_map([("g0", 1000, {4: 0.2, 2: 0.3})], precisions=(4, 2))
        raw["scan"]["within_group"] = "q0-ref"
        raw["scan"]["imatrix"] = "/runs/model.imatrix.gguf"

        with pytest.raises(ArtifactError, match="q0-imx"):
            map_from_dict(raw)

    def test_empty_imatrix_rejected(self) -> None:
        raw = make_map([("g0", 1000, {3: 0.2, 2: 0.3})], precisions=(3, 2))
        raw["scan"]["within_group"] = "kquant-imx"
        raw["scan"]["imatrix"] = ""

        with pytest.raises(ArtifactError, match="imatrix"):
            map_from_dict(raw)

    def test_missing_field_raises_error_with_json_path(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        del raw["scan"]["metric"]

        with pytest.raises(ArtifactError) as excinfo:
            map_from_dict(raw)

        assert excinfo.value.json_path == "$.scan"
        assert "metric" in excinfo.value.message

    def test_empty_metric_reports_its_own_field_path(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["metric"] = ""

        with pytest.raises(ArtifactError) as excinfo:
            map_from_dict(raw)

        assert excinfo.value.json_path == "$.scan.metric"
        assert excinfo.value.message == "must not be empty"

    def test_wrong_schema_version_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["vramfit_schema"] = 6

        with pytest.raises(ArtifactError, match="unsupported schema version 6"):
            map_from_dict(raw)

    def test_schema_version_two_map_still_reads(self) -> None:
        # Version 3 only widened group_by with "stack" (#161), so every
        # version-2 map is already a valid version-3 document. The
        # published maps dataset ships version 2.
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["vramfit_schema"] = 2

        assert map_from_dict(raw).scan.group_by == "layer"

    def test_schema_version_three_map_reads(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["vramfit_schema"] = 3

        assert map_from_dict(raw).scan.group_by == "layer"

    def test_schema_version_four_map_reads(self) -> None:
        # Version 5 only added the calibration digest's provenance
        # mark with its revision referent, and each group's measured
        # row width (issue #558). Neither is required, so every
        # version-4 map is already a valid version-5 document.
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["vramfit_schema"] = 4

        assert map_from_dict(raw).scan.group_by == "layer"

    def test_writer_emits_schema_version_five(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        assert map_to_dict(map_from_dict(raw))["vramfit_schema"] == 5

    def test_absent_calibration_content_reads_as_not_recorded(self) -> None:
        # A map written before the fields existed records no content
        # identity. The loader never hashes a file to fill the gap.
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        assert "calibration_sha256" not in raw["scan"]

        map_ = map_from_dict(raw)

        assert map_.scan.calibration_sha256 is None
        assert map_.scan.calibration_bytes is None

    def test_not_recorded_writes_as_null(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        written = map_to_dict(map_from_dict(raw))

        assert written["scan"]["calibration_sha256"] is None
        assert written["scan"]["calibration_bytes"] is None

    def test_calibration_content_round_trips(self) -> None:
        raw = map_with_calibration_content(
            calibration_sha256=DIGEST, calibration_bytes=772386
        )

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert map_.scan.calibration_sha256 == DIGEST
        assert map_.scan.calibration_bytes == 772386
        assert again == map_

    @pytest.mark.parametrize(
        "digest,size",
        [(DIGEST, None), (None, 772386)],
        ids=["digest-only", "bytes-only"],
    )
    def test_half_a_calibration_identity_rejected(self, digest, size) -> None:
        raw = map_with_calibration_content(
            calibration_sha256=digest, calibration_bytes=size
        )

        with pytest.raises(ArtifactError, match="pair"):
            map_from_dict(raw)

    def test_malformed_calibration_digest_rejected(self) -> None:
        raw = map_with_calibration_content(
            calibration_sha256="not-a-digest", calibration_bytes=772386
        )

        with pytest.raises(ArtifactError, match="calibration_sha256") as excinfo:
            map_from_dict(raw)

        assert excinfo.value.json_path == "$.scan"

    def test_nonpositive_calibration_bytes_rejected(self) -> None:
        raw = map_with_calibration_content(
            calibration_sha256=DIGEST, calibration_bytes=0
        )

        with pytest.raises(ArtifactError, match="calibration_bytes"):
            map_from_dict(raw)

    def test_mistyped_calibration_bytes_rejected(self) -> None:
        raw = map_with_calibration_content(
            calibration_sha256=DIGEST, calibration_bytes="772386"
        )

        with pytest.raises(ArtifactError, match="calibration_bytes") as excinfo:
            map_from_dict(raw)

        assert excinfo.value.json_path == "$.scan.calibration_bytes"

    def test_pre_rename_envelope_key_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["quantfit_schema"] = raw.pop("vramfit_schema")

        with pytest.raises(ArtifactError, match='renamed to "vramfit_schema"'):
            map_from_dict(raw)

    def test_pre_rename_map_at_a_readable_version_is_not_told_to_bump(self) -> None:
        # #154 tells a reader to bump when a key rename alone will not
        # load the document. Version 2 now reads (#161), so a
        # pre-rename schema-2 map needs the rename and nothing else.
        # Naming both blockers here would send the reader on a
        # pointless edit.
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw.pop("vramfit_schema")
        raw = {"quantfit_schema": 2, **raw}

        with pytest.raises(ArtifactError) as excinfo:
            map_from_dict(raw)

        message = excinfo.value.message
        assert "new key at version 2 or 3" in message
        assert "does not make it load" not in message

    def test_pre_rename_map_at_an_unreadable_version_names_both_blockers(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw.pop("vramfit_schema")
        raw = {"quantfit_schema": 1, **raw}

        with pytest.raises(ArtifactError) as excinfo:
            map_from_dict(raw)

        message = excinfo.value.message
        assert "declares version 1" in message
        assert "does not make it load" in message

    def test_non_integer_precision_key_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["groups"][0]["sensitivity"]["4x"] = 0.5

        with pytest.raises(ArtifactError, match="not an integer precision"):
            map_from_dict(raw)

    def test_bool_damage_value_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["groups"][0]["sensitivity"]["4"] = True

        with pytest.raises(ArtifactError, match="boolean"):
            map_from_dict(raw)

    def test_bool_calibration_tokens_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["calibration_tokens"] = True

        with pytest.raises(ArtifactError, match="boolean"):
            map_from_dict(raw)

    def test_duplicate_group_names_rejected(self) -> None:
        curve = {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3}
        raw = make_map([("g0", 1000, curve), ("g0", 2000, curve)])

        with pytest.raises(ArtifactError, match="duplicate group name"):
            map_from_dict(raw)

    def test_group_missing_scanned_precision_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2})])

        with pytest.raises(ArtifactError, match="must equal scan"):
            map_from_dict(raw)

    def test_unbounded_bytes_fp16_rejected(self) -> None:
        # Python integers are unbounded, so without the reader's cap a
        # map could declare a size no machine can hold (#260).
        raw = make_map([("g0", 10**400, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        with pytest.raises(ArtifactError, match="signed 64-bit range"):
            map_from_dict(raw)

    def test_unbounded_calibration_tokens_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["calibration_tokens"] = 2**63

        with pytest.raises(ArtifactError, match="signed 64-bit range"):
            map_from_dict(raw)

    def test_integer_below_the_lower_bound_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["calibration_tokens"] = -(2**63) - 1

        with pytest.raises(ArtifactError, match="signed 64-bit range"):
            map_from_dict(raw)

    def test_saving_an_unrepresentable_integer_refuses(self, tmp_path) -> None:
        # The reader's bound is one half of a round trip. Without the
        # same bound on the writer, vramfit emits a document its own
        # reader refuses and blames the artifact (#260).
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        map_ = map_from_dict(raw)
        oversized = replace(map_.groups[0], bytes_fp16=2**63)
        out = tmp_path / "map.json"

        with pytest.raises(ArtifactError, match="no reader would load it back"):
            save_sensitivity_map(replace(map_, groups=(oversized,)), out)

        assert not out.exists()

    def test_largest_representable_bytes_fp16_accepted(self) -> None:
        # The bound refuses nothing a real measurement produces. The
        # largest checkpoint this project reads is near 10^11.
        raw = make_map([("g0", 2**63 - 1, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        assert map_from_dict(raw).groups[0].bytes_fp16 == 2**63 - 1

    def test_nonpositive_bytes_fp16_rejected(self) -> None:
        raw = make_map([("g0", 0, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        with pytest.raises(ArtifactError, match="must be positive"):
            map_from_dict(raw)

    def test_empty_groups_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["groups"] = []

        with pytest.raises(ArtifactError, match="must not be empty"):
            map_from_dict(raw)

    def test_duplicate_precisions_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["precisions"] = [8, 8, 4]

        with pytest.raises(ArtifactError, match="duplicates"):
            map_from_dict(raw)

    def test_unsorted_precisions_rejected(self) -> None:
        raw = make_map(
            [("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})],
            precisions=(4, 8, 2, 3),
        )

        with pytest.raises(ArtifactError, match="strictly descending"):
            map_from_dict(raw)

    def test_nan_damage_in_file_rejected(self, tmp_path) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        path = tmp_path / "map.json"
        path.write_text(json.dumps(raw).replace("0.1", "NaN"))

        with pytest.raises(ArtifactError, match="finite"):
            load_sensitivity_map(path)

    def test_unknown_group_by_rejected(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["group_by"] = "block"

        with pytest.raises(ArtifactError, match="layer"):
            map_from_dict(raw)

    def test_stack_group_by_round_trips(self) -> None:
        # The pack-addressable key (#161): one group per fused expert
        # stack, which llama.cpp addresses as one tensor (#159).
        raw = make_map(
            [
                (
                    "model.layers.0.mlp.experts.up_proj",
                    1000,
                    {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3},
                )
            ]
        )
        raw["scan"]["group_by"] = "stack"

        map_ = map_from_dict(raw)

        assert map_.scan.group_by == "stack"
        assert map_from_dict(map_to_dict(map_)) == map_

    def test_non_utf8_file_rejected(self, tmp_path) -> None:
        path = tmp_path / "map.json"
        path.write_bytes(b'{"vramfit_schema": 2, "model_id": "\xff\xfe"}')

        with pytest.raises(ArtifactError, match="UTF-8"):
            load_sensitivity_map(path)

    def test_missing_file_raises_artifact_error(self, tmp_path) -> None:
        with pytest.raises(ArtifactError, match="cannot read"):
            load_sensitivity_map(tmp_path / "absent.json")

    def test_malformed_json_file_raises_artifact_error(self, tmp_path) -> None:
        path = tmp_path / "broken.json"
        path.write_text("{not json")

        with pytest.raises(ArtifactError, match="invalid JSON"):
            load_sensitivity_map(path)

    def test_map_nested_past_the_recursion_limit_raises_artifact_error(
        self, tmp_path, deeply_nested_json
    ) -> None:
        # Deep nesting exhausts the decoder's stack. `RecursionError` is
        # no `ValueError`, so it escaped every caller (#478).
        path = tmp_path / "deep.json"
        path.write_text('{"a": ' + deeply_nested_json + "}")

        with pytest.raises(ArtifactError, match="JSON nests too deeply") as caught:
            load_sensitivity_map(path)

        assert caught.value.json_path == "$"

    def test_duplicate_key_in_a_list_element_raises_artifact_error(
        self, tmp_path
    ) -> None:
        # The hook covers every object in the document, including one
        # inside a list. A repeated key needs raw text. `json.dumps`
        # cannot write one, so this test builds the map, then edits it.
        raw = make_map([("model.layers.0", 1_000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.4})])
        text = json.dumps(raw)
        assert text.count('"name": "model.layers.0"') == 1
        path = tmp_path / "map.json"
        path.write_text(
            text.replace(
                '"name": "model.layers.0"',
                '"name": "model.layers.1", "name": "model.layers.0"',
                1,
            ),
            encoding="utf-8",
        )

        with pytest.raises(ArtifactError, match='duplicate key "name"') as caught:
            load_sensitivity_map(path)

        # The hook has no ancestry, so the path is the artifact root
        # rather than the `$.groups[0].name` an extractor would report.
        assert caught.value.json_path == "$"

    def test_non_object_top_level_rejected(self) -> None:
        with pytest.raises(ArtifactError, match="expected a JSON object"):
            map_from_dict([1, 2, 3])


@pytest.mark.unit
class TestTensorBytes:
    def make_sized_dict(self) -> dict:
        raw = make_map([("model.layers.0", 1_000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.4})])
        raw["groups"][0]["tensors"] = ["a.weight", "b.weight"]
        raw["groups"][0]["tensor_bytes"] = {"a.weight": 400, "b.weight": 600}
        return raw

    def test_tensor_bytes_round_trip(self) -> None:
        raw = self.make_sized_dict()

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert again == map_
        assert dict(map_.groups[0].tensor_bytes) == {
            "a.weight": 400,
            "b.weight": 600,
        }

    def test_absent_tensor_bytes_loads_empty(self) -> None:
        raw = self.make_sized_dict()
        del raw["groups"][0]["tensor_bytes"]

        map_ = map_from_dict(raw)

        assert dict(map_.groups[0].tensor_bytes) == {}
        # The writer omits the unknown field instead of writing null.
        assert "tensor_bytes" not in map_to_dict(map_)["groups"][0]

    def test_partial_tensor_bytes_rejected(self) -> None:
        raw = self.make_sized_dict()
        del raw["groups"][0]["tensor_bytes"]["b.weight"]

        with pytest.raises(ArtifactError, match="tensor_bytes"):
            map_from_dict(raw)

    def test_non_positive_tensor_bytes_rejected(self) -> None:
        raw = self.make_sized_dict()
        raw["groups"][0]["tensor_bytes"]["a.weight"] = 0

        with pytest.raises(ArtifactError, match="positive"):
            map_from_dict(raw)

    def test_null_tensor_bytes_rejected(self) -> None:
        # The writer omits the field when unknown and never writes
        # null — an explicit null is a hand-edit (ADR-0022).
        raw = self.make_sized_dict()
        raw["groups"][0]["tensor_bytes"] = None

        with pytest.raises(ArtifactError, match="tensor_bytes"):
            map_from_dict(raw)


@pytest.mark.unit
class TestImatrixCounts:
    def make_summarized_dict(self) -> dict:
        raw = make_map([("model.layers.0", 1_000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.4})])
        raw["groups"][0]["imatrix_counts"] = {
            "min": 426,
            "median": 18114.0,
            "max": 192191,
        }
        return raw

    def test_imatrix_counts_round_trip(self) -> None:
        raw = self.make_summarized_dict()

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert again == map_
        summary = map_.groups[0].imatrix_counts
        assert summary is not None
        assert (summary.min, summary.median, summary.max) == (426, 18114.0, 192191)

    def test_median_writes_a_float_for_an_integer_value(self) -> None:
        # statistics.median returns an int for odd-length integer
        # input, and one field must not write two JSON types. The
        # fixture stores the median as an int to force the coercion.
        raw = self.make_summarized_dict()
        raw["groups"][0]["imatrix_counts"]["median"] = 18114

        written = map_to_dict(map_from_dict(raw))["groups"][0]["imatrix_counts"]

        assert isinstance(written["median"], float)

    def test_absent_imatrix_counts_loads_none(self) -> None:
        raw = self.make_summarized_dict()
        del raw["groups"][0]["imatrix_counts"]

        map_ = map_from_dict(raw)

        assert map_.groups[0].imatrix_counts is None
        # The writer omits the absent field instead of writing null.
        assert "imatrix_counts" not in map_to_dict(map_)["groups"][0]

    def test_null_imatrix_counts_rejected(self) -> None:
        # The writer omits the field when absent and never writes
        # null — an explicit null is a hand-edit (ADR-0026).
        raw = self.make_summarized_dict()
        raw["groups"][0]["imatrix_counts"] = None

        with pytest.raises(ArtifactError, match="imatrix_counts"):
            map_from_dict(raw)

    def test_extra_summary_key_rejected(self) -> None:
        # PR #195's proposed fourth field stays out (the #201
        # amendment): decision 4 is three numbers.
        raw = self.make_summarized_dict()
        raw["groups"][0]["imatrix_counts"]["covered"] = 128

        with pytest.raises(ArtifactError, match="exactly"):
            map_from_dict(raw)

    def test_missing_summary_key_rejected(self) -> None:
        raw = self.make_summarized_dict()
        del raw["groups"][0]["imatrix_counts"]["median"]

        with pytest.raises(ArtifactError, match="exactly"):
            map_from_dict(raw)

    def test_unordered_summary_rejected(self) -> None:
        raw = self.make_summarized_dict()
        raw["groups"][0]["imatrix_counts"]["min"] = 200_000

        with pytest.raises(ArtifactError, match="ordered"):
            map_from_dict(raw)

    def test_negative_min_rejected(self) -> None:
        raw = self.make_summarized_dict()
        raw["groups"][0]["imatrix_counts"]["min"] = -1

        with pytest.raises(ArtifactError, match="negative"):
            map_from_dict(raw)

    def test_non_integer_min_rejected(self) -> None:
        raw = self.make_summarized_dict()
        raw["groups"][0]["imatrix_counts"]["min"] = 426.5

        with pytest.raises(ArtifactError, match="min"):
            map_from_dict(raw)


@pytest.mark.unit
class TestDerived:
    # The published no-2 maps carry this note, and a load-then-save
    # deleted it (#136).
    NOTE = (
        "Derived from sensitivity-64k-kquant-imx.json by removing the "
        "2-bit column. Not a scan artifact."
    )

    def make_derived_dict(self) -> dict:
        raw = make_map(
            [("model.layers.0", 1_000, {8: 0.0, 4: 0.1, 3: 0.2})], precisions=(8, 4, 3)
        )
        raw["derived"] = self.NOTE
        return raw

    def test_derived_round_trip(self) -> None:
        raw = self.make_derived_dict()

        map_ = map_from_dict(raw)
        again = map_from_dict(map_to_dict(map_))

        assert map_.derived == self.NOTE
        assert again == map_

    def test_schema_two_map_keeps_the_note(self) -> None:
        # The published dataset ships version 2, and both carriers of
        # the note sit at that version.
        raw = self.make_derived_dict()
        raw["vramfit_schema"] = 2

        assert map_from_dict(raw).derived == self.NOTE

    def test_derived_writes_last_to_match_the_published_maps(self) -> None:
        # Key order is deliberate: a republished map should differ from
        # its source in content, never in field order.
        map_ = map_from_dict(self.make_derived_dict())

        assert list(map_to_dict(map_))[-1] == "derived"

    def test_save_after_load_keeps_the_note(self, tmp_path) -> None:
        path = tmp_path / "map.json"
        out = tmp_path / "resaved.json"
        path.write_text(json.dumps(self.make_derived_dict()))

        save_sensitivity_map(load_sensitivity_map(path), out)

        assert json.loads(out.read_text())["derived"] == self.NOTE

    def test_absent_derived_loads_none(self) -> None:
        raw = self.make_derived_dict()
        del raw["derived"]

        map_ = map_from_dict(raw)

        assert map_.derived is None
        # The writer omits the absent note instead of writing null.
        assert "derived" not in map_to_dict(map_)

    def test_null_derived_rejected(self) -> None:
        # The writer omits the note when absent and never writes null
        # — an explicit null is a hand-edit (#136).
        raw = self.make_derived_dict()
        raw["derived"] = None

        with pytest.raises(ArtifactError, match="derived"):
            map_from_dict(raw)

    def test_empty_derived_rejected(self) -> None:
        raw = self.make_derived_dict()
        raw["derived"] = ""

        with pytest.raises(ArtifactError, match="derived"):
            map_from_dict(raw)

    def test_non_string_derived_rejected(self) -> None:
        raw = self.make_derived_dict()
        raw["derived"] = {"note": self.NOTE}

        with pytest.raises(ArtifactError, match="derived"):
            map_from_dict(raw)


@pytest.mark.unit
class TestCalibrationProvenanceMark:
    """Schema 5's mark: who established the calibration digest.

    The mechanism is the evals sidecar's (#589). These tests hold the
    map's spelling of it, and the one reader rule a published map
    needs: a digest written before the mark existed still loads.
    """

    def marked_map(self, schema: int = MARK_REQUIRED_FROM, **scan) -> dict:
        return map_with_calibration_content(
            schema,
            calibration_sha256=DIGEST,
            calibration_bytes=772386,
            **scan,
        )

    def test_a_measured_mark_round_trips(self) -> None:
        map_ = map_from_dict(self.marked_map(calibration_provenance="measured"))

        assert map_.scan.calibration_provenance == "measured"
        assert map_from_dict(map_to_dict(map_)) == map_

    def test_a_re_derived_mark_round_trips_with_its_revision(self) -> None:
        raw = self.marked_map(
            calibration_provenance="re_derived", calibration_revision="b08601e"
        )

        map_ = map_from_dict(raw)

        assert map_.scan.calibration_revision == "b08601e"
        assert map_from_dict(map_to_dict(map_)) == map_

    def test_a_re_derived_mark_without_its_revision_is_refused(self) -> None:
        # The back-fill this schema exists for cannot write an
        # uncheckable claim, in JSON any more than in memory.
        raw = self.marked_map(calibration_provenance="re_derived")

        with pytest.raises(ArtifactError, match="requires calibration_revision"):
            map_from_dict(raw)

    def test_an_unknown_mark_is_refused(self) -> None:
        raw = self.marked_map(calibration_provenance="back_filled")

        with pytest.raises(ArtifactError, match="must be one of"):
            map_from_dict(raw)

    def test_an_empty_mark_is_refused(self) -> None:
        raw = self.marked_map(calibration_provenance="")

        with pytest.raises(ArtifactError, match=r"\$.scan.calibration_provenance"):
            map_from_dict(raw)

    def test_an_absent_mark_at_schema_4_reads_as_measured(self) -> None:
        # Schema 4 is the one version that records a digest and no
        # mark, and `vramfit scan` is the only producer that could
        # have written it, hashing the calibration file as it read it.
        raw = self.marked_map(schema=DIGEST_RECORDED_FROM)
        assert "calibration_provenance" not in raw["scan"]

        assert map_from_dict(raw).scan.calibration_provenance == "measured"

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("calibration_sha256", DIGEST),
            ("calibration_bytes", 772386),
            ("calibration_provenance", "measured"),
            ("calibration_revision", "b08601e"),
        ],
    )
    @pytest.mark.parametrize("version", [2, 3])
    def test_a_calibration_content_field_below_schema_4_is_refused(
        self, field: str, value: object, version: int
    ) -> None:
        # The published maps declare schema 2, which is where the
        # back-fill this schema was raised for lands. No producer at
        # that version wrote any of these four, so a present field
        # there carries a value no scan measured. Accepting the
        # digest read its absent mark as `measured`, which asserts
        # that the scan behind the damage numbers hashed those bytes.
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["vramfit_schema"] = version
        raw["scan"][field] = value

        with pytest.raises(ArtifactError, match="unmeasured") as caught:
            map_from_dict(raw)

        assert caught.value.json_path == f"$.scan.{field}"

    def test_an_absent_mark_at_schema_5_is_refused(self) -> None:
        # The schema-5 producer could have recorded a mark, so an
        # absent one is a missing claim, not a default.
        raw = self.marked_map()
        raw["vramfit_schema"] = 5

        with pytest.raises(ArtifactError, match="no reader can check"):
            map_from_dict(raw)

    def test_a_schema_5_back_fill_cannot_pass_a_fresh_digest_off_as_measured(
        self,
    ) -> None:
        # The concrete sequence this gate exists for: a back-fill
        # writes a schema-5 map with a digest hashed today and omits
        # the mark. Reading that as `measured` would assert that the
        # scan which produced the damage numbers hashed those bytes.
        raw = self.marked_map()
        raw["vramfit_schema"] = 5

        with pytest.raises(ArtifactError) as caught:
            map_from_dict(raw)

        assert caught.value.json_path == "$.scan.calibration_provenance"

    @pytest.mark.parametrize("mark", ["recovered", "re_derived"])
    def test_a_schema_5_back_fill_states_its_own_mark(self, mark: str) -> None:
        raw = self.marked_map(
            calibration_provenance=mark, calibration_revision="b08601e"
        )
        raw["vramfit_schema"] = 5

        assert map_from_dict(raw).scan.calibration_provenance == mark

    def test_an_explicit_null_mark_beside_a_digest_is_refused(self) -> None:
        # The schema-5 writer never pairs the two that way, so this
        # is a hand-edit. It is rejected, never normalized.
        raw = self.marked_map(calibration_provenance=None)

        with pytest.raises(ArtifactError, match="must pair"):
            map_from_dict(raw)

    def test_no_digest_carries_no_mark_and_writes_null(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        written = map_to_dict(map_from_dict(raw))

        assert written["scan"]["calibration_provenance"] is None
        assert written["scan"]["calibration_revision"] is None

    def test_a_mark_with_no_digest_is_refused(self) -> None:
        raw = map_with_calibration_content(
            MARK_REQUIRED_FROM, calibration_provenance="measured"
        )

        with pytest.raises(ArtifactError, match="must pair"):
            map_from_dict(raw)

    def test_the_reader_never_hashes_to_supply_a_mark(self, tmp_path) -> None:
        # The loader has no file to hash and must not acquire one.
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["scan"]["calibration"] = str(tmp_path / "gone.txt")

        map_ = map_from_dict(raw)

        assert map_.scan.calibration_sha256 is None
        assert map_.scan.calibration_provenance is None


@pytest.mark.unit
class TestGroupRowWidth:
    """Schema 5's per-group measured row width (issue #558)."""

    # A layer-class group, which is what the 256 super-block decision
    # reaches and therefore the only shape that carries a width.
    ROUTED = "model.layers.0.mixer.in_proj"

    def map_with_width(
        self, width, name: str = ROUTED, schema: int = MAP_SCHEMA_VERSION
    ) -> dict:
        raw = make_map([(name, 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        raw["vramfit_schema"] = schema
        raw["groups"][0]["row_width"] = width
        return raw

    def test_a_measured_width_round_trips(self) -> None:
        map_ = map_from_dict(self.map_with_width(2688))

        assert map_.groups[0].row_width == 2688
        assert map_from_dict(map_to_dict(map_)) == map_

    @pytest.mark.parametrize("schema", [2, 3, 4])
    def test_a_width_below_schema_5_is_refused(self, schema: int) -> None:
        # No producer at those versions wrote the field, so a width
        # there was hand-added and no scan measured it. The published
        # maps ship schema 2, and a width added to each routed group
        # would route the ADR-0028 expert-stack table with no
        # checkpoint to disagree.
        with pytest.raises(ArtifactError, match="unmeasured") as caught:
            map_from_dict(self.map_with_width(2688, schema=schema))

        assert caught.value.json_path == "$.groups[0].row_width"

    def test_an_absent_width_reads_as_none(self) -> None:
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])
        assert "row_width" not in raw["groups"][0]

        assert map_from_dict(raw).groups[0].row_width is None

    def test_an_absent_width_is_not_written(self) -> None:
        # A save never invents a width, and never writes null for one
        # — an absent field means the map states none.
        raw = make_map([("g0", 1000, {8: 0.0, 4: 0.1, 3: 0.2, 2: 0.3})])

        written = map_to_dict(map_from_dict(raw))

        assert "row_width" not in written["groups"][0]

    @pytest.mark.parametrize("width", [0, -1], ids=["zero", "negative"])
    def test_a_non_positive_width_is_refused(self, width: int) -> None:
        with pytest.raises(ArtifactError, match="must be positive"):
            map_from_dict(self.map_with_width(width))

    def test_an_explicit_null_width_is_refused(self) -> None:
        with pytest.raises(ArtifactError, match=r"\$.groups\[0\].row_width"):
            map_from_dict(self.map_with_width(None))

    def test_a_non_integer_width_is_refused(self) -> None:
        with pytest.raises(ArtifactError, match=r"\$.groups\[0\].row_width"):
            map_from_dict(self.map_with_width("2688"))

    @pytest.mark.parametrize(
        ("name", "reason"),
        [
            ("model.layers.0", "k-quant table"),
            ("model.layers.0.mixer.conv1d", "F16 passthrough"),
            ("model.embed_tokens", "k-quant table"),
        ],
        ids=["whole-layer", "unquantizable-class", "no-layer-index"],
    )
    def test_a_width_on_an_unreached_group_states_its_own_reason(
        self, name: str, reason: str
    ) -> None:
        # A back-filled `group_by: layer` map carrying a row_width on
        # a whole-layer group would otherwise price that layer through
        # the ADR-0028 expert-stack table, while `pack` gates on
        # `consults_row_width` and uses the k-quant table — a silent
        # misprice with no refusal. An unquantizable class takes
        # NEITHER type table — it holds at the F16 passthrough at the
        # convert dtype (#409) — so the k-quant reason would send the
        # operator hunting a routing problem that does not exist.
        with pytest.raises(ArtifactError, match=reason) as caught:
            map_from_dict(self.map_with_width(2688, name))

        assert caught.value.json_path == "$.groups[0].row_width"
