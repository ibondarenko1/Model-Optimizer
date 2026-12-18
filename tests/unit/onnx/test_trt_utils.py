# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import errno
import importlib
import os
import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.onnx_model import ONNXModel

from modelopt.onnx import trt_utils
from modelopt.onnx import utils as onnx_utils
from modelopt.onnx.quantization import ort_quantization, ort_utils, quantize

quantize_module = importlib.import_module("modelopt.onnx.quantization.quantize")


@pytest.fixture
def unavailable_tensorrt(monkeypatch):
    # Exercise the real loader and inspector without requiring CUDA on the CPU CI runner.
    trt = Mock()
    trt.Builder.side_effect = TypeError("pybind11::init(): factory function returned nullptr")
    trt.get_plugin_registry.return_value.all_creators = []
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", True)
    monkeypatch.setattr(trt_utils, "trt", trt, raising=False)
    monkeypatch.setattr(trt_utils.platform, "system", lambda: "Linux")
    return trt


def _save_model(
    tmp_path,
    op_type="MatMul",
    domain="",
    opset=13,
    nested=False,
    external=False,
    name="model.onnx",
    ir_version=10,
):
    node = helper.make_node(op_type, ["x", "weight"], ["y"], domain=domain, name="operation")
    shape = ["batch", 4]
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    if nested:
        then_branch = helper.make_graph(
            [helper.make_node("MatMul", ["x", "weight"], ["y"])], "standard_branch", [], [output]
        )
        else_branch = helper.make_graph([node], "alternate_branch", [], [output])
        node = helper.make_node(
            "If", ["condition"], ["y"], then_branch=then_branch, else_branch=else_branch
        )
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)]
    weight = numpy_helper.from_array(np.eye(4, dtype=np.float32), "weight")
    initializers = [weight]
    if nested:
        initializers.append(numpy_helper.from_array(np.array(True), "condition"))
    graph = helper.make_graph([node], "cpu_only", inputs, [output], initializer=initializers)
    imports = [helper.make_opsetid("", opset)]
    if domain and domain != "ai.onnx":
        imports.append(helper.make_opsetid(domain, 1))
    model = helper.make_model(graph, opset_imports=imports, ir_version=ir_version)
    path = tmp_path / name
    onnx.save_model(
        model,
        path,
        save_as_external_data=external,
        all_tensors_to_one_file=True,
        location="weights.data",
        size_threshold=0,
    )
    return path


def _save_model_with_unnamed_output(
    tmp_path, name="model.pb", external=False, weight_value=2, shape=(2, 3)
):
    weight = numpy_helper.from_array(np.full(shape, weight_value, dtype=np.float32), "weight")
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "weight"], ["y"])],
        "add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        initializer=[weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    path = tmp_path / name
    onnx.save_model(
        model,
        path,
        save_as_external_data=external,
        all_tensors_to_one_file=True,
        location="weights.data",
        size_threshold=0,
    )
    return path


def test_load_onnx_model_raises_without_cuda_by_default(tmp_path, unavailable_tensorrt):
    # Public load_onnx_model() retains its default error behavior when TensorRT cannot initialize.
    path = _save_model(tmp_path)
    with pytest.raises(trt_utils._TensorRTUnavailableError):
        trt_utils.load_onnx_model(str(path))


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("override_shapes", [None, "x:2x4"])
@pytest.mark.parametrize("builder_error", [TypeError, RuntimeError])
def test_internal_load_onnx_model_cpu_fallback(
    tmp_path, unavailable_tensorrt, external, override_shapes, builder_error
):
    unavailable_tensorrt.Builder.side_effect = builder_error("CUDA initialization failed")
    path = _save_model(tmp_path, external=external)
    loaded, has_custom, custom_ops, _, uses_external, trt_unavailable = trt_utils._load_onnx_model(
        str(path),
        override_shapes=override_shapes,
        use_external_data_format=external,
        allow_cpu_fallback=True,
    )

    assert trt_unavailable and not has_custom and not custom_ops
    assert uses_external == external
    session = ort.InferenceSession(loaded.SerializeToString(), providers=["CPUExecutionProvider"])
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.testing.assert_array_equal(session.run(None, {"x": values})[0], values)
    if override_shapes:
        assert loaded.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 2


@pytest.mark.parametrize(
    ("override_shapes", "ir_version"),
    [("x:2x4", 10), (None, trt_utils.MAX_IR_VERSION + 1)],
    ids=["static-shapes", "ir-downgrade"],
)
def test_load_onnx_model_keeps_pb_source(tmp_path, monkeypatch, override_shapes, ir_version):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    path = _save_model(tmp_path, name="model.pb", ir_version=ir_version)
    intermediates = []

    *_, loaded_path, _ = trt_utils.load_onnx_model(
        str(path), override_shapes=override_shapes, intermediate_generated_files=intermediates
    )

    assert loaded_path != str(path)
    assert str(path) not in intermediates
    source = onnx.load(path)
    assert source.ir_version == ir_version
    assert source.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"


@pytest.mark.parametrize(
    ("name", "override_shapes", "ir_version", "existing"),
    [
        ("model.onnx", "x:2x4", 10, "model_static.onnx"),
        ("model.pb", "x:2x4", 10, "model_static.onnx_data"),
        (
            "model.pb",
            None,
            trt_utils.MAX_IR_VERSION + 1,
            f"model_ir{trt_utils.MAX_IR_VERSION}.onnx",
        ),
    ],
)
def test_load_onnx_model_keeps_existing_files(
    tmp_path, monkeypatch, name, override_shapes, ir_version, existing
):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    path = _save_model(tmp_path, name=name, ir_version=ir_version)
    (tmp_path / existing).write_bytes(b"user file")
    intermediates = []

    *_, loaded_path, _ = trt_utils.load_onnx_model(
        str(path), override_shapes=override_shapes, intermediate_generated_files=intermediates
    )

    assert (tmp_path / existing).read_bytes() == b"user file"
    assert intermediates == [loaded_path]
    assert loaded_path != str(tmp_path / existing.removesuffix("_data"))
    onnx.checker.check_model(loaded_path)


def test_save_intermediate_uses_next_free_name(tmp_path):
    model = onnx.load(_save_model(tmp_path))
    occupied = tmp_path / "copy.onnx"
    occupied.write_bytes(b"original")
    files = []
    path = onnx_utils.save_intermediate_onnx(model, str(occupied), intermediate_files=files)
    assert Path(path) == tmp_path / "copy_1.onnx"
    assert files == [path]
    assert occupied.read_bytes() == b"original"
    onnx.checker.check_model(path)


def test_quantize_keeps_pb_source_and_static_output(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    path = _save_model(tmp_path, name="model.pb", opset=19)
    source = path.read_bytes()
    output = tmp_path / "model_static.onnx"

    quantize(str(path), calibration_eps=["cpu"], override_shapes="x:2x4", output_path=str(output))

    assert path.read_bytes() == source
    onnx.checker.check_model(str(output))
    assert set(tmp_path.iterdir()) == {path, output}


@pytest.fixture
def read_only_models(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    access = os.access

    def can_access(directory, mode, **kwargs):
        if mode == os.W_OK and Path(directory).resolve() == models:
            return False
        return access(directory, mode, **kwargs)

    monkeypatch.setattr(os, "access", can_access)
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    return models


@pytest.mark.parametrize("external", [False, True])
def test_load_onnx_model_preserves_inferred_shapes_without_sibling_write(
    tmp_path, read_only_models, external
):
    path = _save_model_with_unnamed_output(read_only_models, external=external)
    source = path.read_bytes()
    source_files = {f.name: f.read_bytes() for f in read_only_models.iterdir()}
    intermediates = []
    loaded, _, _, loaded_path, _ = trt_utils.load_onnx_model(
        str(path), use_external_data_format=external, intermediate_generated_files=intermediates
    )

    assert path.read_bytes() == source
    assert {f.name: f.read_bytes() for f in read_only_models.iterdir()} == source_files
    assert loaded_path in intermediates
    private = Path(loaded_path).parent
    assert private.parent == tmp_path
    if os.name == "posix":
        assert private.stat().st_mode & 0o077 == 0
    onnx.checker.check_model(loaded_path)
    for model in (loaded, onnx.load(loaded_path)):
        assert [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim] == [2, 3]
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    expected = values + 2
    for session in (
        ort.InferenceSession(loaded.SerializeToString(), providers=["CPUExecutionProvider"]),
        ort.InferenceSession(loaded_path, providers=["CPUExecutionProvider"]),
    ):
        np.testing.assert_allclose(session.run(None, {"x": values})[0], expected)


@pytest.mark.parametrize("failed_prefix", ["modelopt_infer_", "modelopt_model_"])
def test_loader_retries_source_directory_allocation(tmp_path, monkeypatch, failed_prefix):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    models = tmp_path / "models"
    models.mkdir()
    source = _save_model_with_unnamed_output(models)
    original = source.read_bytes()
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path))
    mkdtemp = trt_utils.tempfile.mkdtemp
    failed = []

    def allocate(suffix=None, prefix=None, dir=None):
        if prefix == failed_prefix and dir is not None and Path(dir) == models:
            failed.append(prefix)
            raise OSError("source directory quota exhausted")
        return mkdtemp(suffix=suffix, prefix=prefix, dir=dir)

    monkeypatch.setattr(trt_utils.tempfile, "mkdtemp", allocate)
    _, _, _, saved, _ = trt_utils.load_onnx_model(str(source))

    assert failed == [failed_prefix]
    assert Path(saved).parent.parent == tmp_path
    assert source.read_bytes() == original
    assert list(models.iterdir()) == [source]
    assert not list(tmp_path.glob("modelopt_infer_*"))
    onnx.checker.check_model(saved)


def test_loader_reserves_inference_output_before_native_write(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    models = tmp_path / "models"
    models.mkdir()
    source = _save_model_with_unnamed_output(models)
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path))
    attempts = []

    def reserve(path, mode):
        attempts.append(Path(path).parent.parent)
        if attempts[-1] == models:
            raise OSError(errno.ENOSPC, "no inodes left", path)
        return open(path, mode)

    monkeypatch.setattr(trt_utils, "open", reserve, raising=False)
    _, _, _, saved, _ = trt_utils.load_onnx_model(str(source))
    assert attempts == [models, tmp_path]
    assert list(models.iterdir()) == [source]
    onnx.checker.check_model(saved)


def test_quantize_uses_output_workspace_when_source_and_temp_are_full(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path))
    models, results = tmp_path / "models", tmp_path / "results"
    models.mkdir()
    results.mkdir()
    source = _save_model_with_unnamed_output(models)
    original = source.read_bytes()
    output = results / "result.onnx"
    infer = onnx.shape_inference.infer_shapes_path

    def write(src, dst, *args, **kwargs):
        if Path(dst).parent.parent in (models, tmp_path):
            raise OSError(errno.ENOSPC, "inference volume full")
        return infer(src, dst, *args, **kwargs)

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", write)
    module = importlib.import_module("modelopt.onnx.quantization.quantize")
    monkeypatch.setattr(module, "quantize_int8", lambda **kw: onnx.load(kw["onnx_path"]))
    quantize(str(source), output_path=str(output), calibration_eps=["cpu"])
    assert source.read_bytes() == original
    assert list(results.iterdir()) == [output]
    onnx.checker.check_model(str(output))


def test_standalone_loader_retries_full_inference_write(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    models = tmp_path / "models"
    models.mkdir()
    source = _save_model_with_unnamed_output(models)
    original = source.read_bytes()
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path))
    infer = onnx.shape_inference.infer_shapes_path
    attempts = []

    def write(src, dst, *args, **kwargs):
        attempts.append(Path(dst).parent.parent)
        if attempts[-1] == models:
            Path(dst).write_bytes(b"partial")
            raise OSError(errno.ENOSPC, "inference volume full")
        return infer(src, dst, *args, **kwargs)

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", write)
    _, _, _, saved, _ = trt_utils.load_onnx_model(str(source))
    assert attempts == [models, tmp_path]
    assert source.read_bytes() == original
    assert list(models.iterdir()) == [source]
    onnx.checker.check_model(saved)


@pytest.mark.parametrize("partial", [b"", b"\x3a\x07x"])
@pytest.mark.parametrize("keep", [False, True])
def test_quantize_retries_short_inference_write(tmp_path, monkeypatch, partial, keep):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    temp = tmp_path / "scratch"
    temp.mkdir()
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(temp))
    source = _save_model(tmp_path, opset=19)
    infer = onnx.shape_inference.infer_shapes_path
    attempts = []

    def write(src, dst, *args, **kwargs):
        attempts.append(Path(dst))
        if Path(dst).is_relative_to(temp) != keep:
            Path(dst).write_bytes(partial)
            return
        return infer(src, dst, *args, **kwargs)

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", write)
    quantize(str(source), calibration_eps=["cpu"], keep_intermediate_files=keep)
    assert len(attempts) == 2
    assert attempts[0].is_relative_to(temp) != keep
    assert attempts[1].is_relative_to(temp) == keep
    assert not any(path.exists() for path in attempts)
    onnx.checker.check_model(str(tmp_path / "model.quant.onnx"))


def test_quantize_retries_workspace_setup_on_full_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, opset=19)
    output = tmp_path / "result.onnx"
    first_workspace = []
    real_mkdir = Path.mkdir

    def fail_first_workspace(path, *args, **kwargs):
        if (
            path.name == "files"
            and path.parent.name.startswith(quantize_module._WORKSPACE_PREFIX)
            and not first_workspace
        ):
            first_workspace.append(path.parent)
            raise OSError(errno.ENOSPC, "workspace volume full")
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_first_workspace)
    quantize(str(source), output_path=str(output), calibration_eps=["cpu"])

    assert len(first_workspace) == 1
    assert not first_workspace[0].exists()
    onnx.checker.check_model(str(output))


def test_loader_can_infer_without_system_temp_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path / "missing"))
    source = _save_model_with_unnamed_output(tmp_path)
    original = source.read_bytes()
    _, _, _, saved, _ = trt_utils.load_onnx_model(str(source))
    assert Path(saved).parent.parent == tmp_path
    assert source.read_bytes() == original
    onnx.checker.check_model(saved)


def test_standalone_load_keeps_late_sibling_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model_with_unnamed_output(tmp_path, shape=(32, 32))
    sibling = tmp_path / "model_inferred.onnx_data"
    real_save = onnx_utils.save_onnx

    def save(model, path, external, **kwargs):
        sibling.write_bytes(b"other weights")
        real_save(model, path, external, **kwargs)

    monkeypatch.setattr(onnx_utils, "save_onnx", save)
    _, _, _, saved, _ = trt_utils.load_onnx_model(str(source), use_external_data_format=True)
    assert sibling.read_bytes() == b"other weights"
    generated_weights = Path(saved + "_data")
    assert generated_weights.is_file()
    assert generated_weights.stat().st_size >= 1024
    reloaded = onnx.load(saved, load_external_data=True)
    np.testing.assert_allclose(
        numpy_helper.to_array(reloaded.graph.initializer[0]),
        np.full((32, 32), 2, dtype=np.float32),
    )
    onnx.checker.check_model(saved)


def test_workspace_allows_output_outside_disposable_subtree(tmp_path):
    with quantize_module._quantization_workspace(str(tmp_path / "out.onnx"), False, []) as work:
        target = Path(work).parent / "other.onnx"
        with quantize_module._quantization_workspace(str(target), False, []):
            target.write_bytes(b"independent result")

    assert target.read_bytes() == b"independent result"


@pytest.mark.parametrize(
    "option", ["autotune_output_dir", "autotune_state_file", "autotune_timing_cache"]
)
def test_autotune_cannot_save_checkpoints_in_another_workspace(tmp_path, monkeypatch, option):
    source = _save_model(tmp_path, opset=19)
    preprocess = Mock(side_effect=AssertionError("invalid checkpoint reached preprocessing"))
    monkeypatch.setattr(quantize_module, "_preprocess_onnx", preprocess)
    with quantize_module._quantization_workspace(str(tmp_path / "other.onnx"), False, []) as work:
        path = Path(work) if option == "autotune_output_dir" else Path(work) / "run" / "state.yaml"
        with pytest.raises(ValueError, match="workspace"):
            quantize(str(source), autotune=True, **{option: str(path)})


def test_autotune_paths_stay_bound_to_callers_directory(tmp_path, monkeypatch):
    source = _save_model(tmp_path, opset=19)
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(
        quantize_module,
        "_preprocess_onnx",
        lambda *args, **kwargs: (str(source), object(), [], False, False, False, {}, {}, False),
    )
    monkeypatch.setattr(quantize_module, "_has_qdq_site", lambda *_: False)
    monkeypatch.setattr(
        quantize_module, "validate_op_types_spelling", lambda *_: monkeypatch.chdir(other)
    )
    monkeypatch.setattr(quantize_module, "find_nodes_from_mha_to_exclude", lambda *_: [])
    tune = Mock(side_effect=RuntimeError("stop before benchmark"))
    monkeypatch.setattr(quantize_module, "_find_nodes_to_quantize_autotune", tune)
    with pytest.raises(RuntimeError, match="stop before benchmark"):
        quantize(
            str(source),
            autotune=True,
            calibration_eps=["cpu"],
            calibration_data_reader=object(),
            autotune_output_dir="results",
            autotune_state_file="state.yaml",
            autotune_timing_cache="timing.cache",
        )
    assert Path.cwd() == other
    for key, filename in [
        ("output_dir", "results"),
        ("state_file", "state.yaml"),
        ("timing_cache_file", "timing.cache"),
    ]:
        assert Path(tune.call_args.kwargs[key]) == tmp_path / filename


def test_quantize_succeeds_with_strict_retention_warnings(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, opset=19)
    output = tmp_path / "result.onnx"
    (tmp_path / "model_static.onnx").write_bytes(b"neighbor")
    check = Mock(wraps=onnx.checker.check_model)
    monkeypatch.setattr(onnx.checker, "check_model", check)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        quantize(
            str(source),
            output_path=str(output),
            keep_intermediate_files=True,
            override_shapes="x:2x4",
            calibration_eps=["cpu"],
        )
    assert (tmp_path / "model_static.onnx").read_bytes() == b"neighbor"
    check.assert_any_call(str(output))
    onnx.checker.check_model(str(output))


@pytest.mark.parametrize("keep", [True, False])
def test_quantize_retries_full_staging_volume(tmp_path, monkeypatch, keep):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, opset=19)
    original = source.read_bytes()
    output = tmp_path / "result.onnx"
    fallback = tmp_path / "scratch"
    fallback.mkdir()
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(fallback))
    preprocess = quantize_module._preprocess_onnx
    attempts = []

    def stage(*args, **kwargs):
        prepared = preprocess(*args, **kwargs)
        attempts.append(Path(prepared[0]).parent)
        if len(attempts) == 1:
            raise OSError(errno.ENOSPC, "volume full", prepared[0])
        return prepared

    monkeypatch.setattr(quantize_module, "_preprocess_onnx", stage)
    quantize(
        str(source), output_path=str(output), calibration_eps=["cpu"], keep_intermediate_files=keep
    )
    assert len(attempts) == 2
    assert attempts[0].is_relative_to(fallback) == (not keep)
    assert attempts[1].is_relative_to(fallback) == keep
    assert not attempts[0].exists()
    if not keep:
        assert not attempts[1].exists()
    assert source.read_bytes() == original
    onnx.checker.check_model(str(output))


@pytest.mark.parametrize("keep", [False, True])
def test_quantize_preserves_unregistered_files(tmp_path, monkeypatch, keep):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    monkeypatch.setattr(quantize_module.tempfile, "tempdir", str(tmp_path))
    source = _save_model(tmp_path, opset=19)
    written = []

    def write_checkpoint(model_path, *_):
        folder = Path(model_path).parent
        assert folder != tmp_path
        for path in (folder / "run.log", folder / "state" / "autotuner_state.yaml"):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"other run")
            written.append(path)

    monkeypatch.setattr(quantize_module, "validate_op_types_spelling", write_checkpoint)
    quantize(
        str(source),
        output_path=str(tmp_path / "result.onnx"),
        calibration_eps=["cpu"],
        keep_intermediate_files=keep,
    )
    assert len(written) == 2
    assert all(path.read_bytes() == b"other run" for path in written)
    assert not (tmp_path / "run.log").exists()
    assert not list(written[0].parent.glob("*.onnx"))


@pytest.mark.parametrize("mode", ["int8", "fp8"])
@pytest.mark.parametrize("external", [False, True])
def test_quantize_without_room_for_a_second_ort_copy(tmp_path, monkeypatch, mode, external):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, opset=19, external=external)
    original = {path: path.read_bytes() for path in tmp_path.iterdir()}
    output = tmp_path / "result.onnx"

    def full_volume(*args, **kwargs):
        raise OSError(errno.ENOSPC, "no room for ORT intermediate")

    monkeypatch.setattr(ONNXModel, "save_model_to_file", full_volume)
    quantize(
        str(source),
        mode,
        output_path=str(output),
        calibration_eps=["cpu"],
        calibration_method="minmax",
        high_precision_dtype="fp32",
        use_external_data_format=external,
        nodes_to_quantize=["operation"],
        enable_gemv_detection_for_trt=False,
    )
    onnx.checker.check_model(str(output))
    assert any(node.op_type == "DequantizeLinear" for node in onnx.load(output).graph.node)
    assert all(path.read_bytes() == data for path, data in original.items())


@pytest.mark.parametrize("mode", ["int8", "fp8"])
def test_quantize_keeps_requested_ort_output(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, opset=19)
    quantize(
        str(source),
        mode,
        calibration_eps=["cpu"],
        calibration_method="minmax",
        high_precision_dtype="fp32",
        keep_intermediate_files=True,
        nodes_to_quantize=["operation"],
        enable_gemv_detection_for_trt=False,
    )
    (retained,) = tmp_path.glob("modelopt_quantize_*/files/tmp*.onnx")
    onnx.checker.check_model(str(retained))
    assert any(node.op_type == "DequantizeLinear" for node in onnx.load(retained).graph.node)


def test_failed_ort_save_registers_partial_model_and_weights(tmp_path, monkeypatch):
    def fail_save(source, target, *args, **kwargs):
        Path(target).write_bytes(b"partial model")
        Path(target + ".data").write_bytes(b"partial weights")
        raise OSError(errno.ENOSPC, "calibration volume full")

    monkeypatch.setattr(ort_quantization, "_quantize_static", fail_save)
    generated: list[str] = []
    with pytest.raises(OSError, match="calibration volume full"):
        ort_quantization._quantize_intermediate(
            "source.onnx",
            None,
            intermediate_dir=str(tmp_path),
            intermediate_generated_files=generated,
            keep_intermediate_files=True,
            use_external_data_format=True,
        )
    assert len(generated) == 2
    assert generated[1] == generated[0] + ".data"
    quantize_module._discard_intermediates(tmp_path, generated)
    assert not list(tmp_path.iterdir())


def test_simplified_save_retries_on_full_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, opset=19)
    monkeypatch.setattr(quantize_module.onnxslim, "slim", lambda model, **kwargs: model)
    save = quantize_module.save_intermediate_onnx
    attempted = []

    def save_simplified(model, path, *args):
        if path.endswith("_simp.onnx"):
            attempted.append(Path(path))
            if len(attempted) == 1:
                raise OSError(errno.ENOSPC, "volume full", path)
        return save(model, path, *args)

    monkeypatch.setattr(quantize_module, "save_intermediate_onnx", save_simplified)
    quantize(str(source), calibration_eps=["cpu"], simplify=True)
    assert len(attempted) == 2
    assert not any(path.exists() for path in attempted)
    onnx.checker.check_model(str(tmp_path / "model.quant.onnx"))


def test_read_only_output_with_strict_warnings(tmp_path, read_only_models, capsys):
    source = _save_model(read_only_models, opset=19)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        quantize(str(source), calibration_eps=["cpu"], log_level="ERROR")
    (output,) = tmp_path.glob("*/model.quant.onnx")
    assert str(output) in capsys.readouterr().err
    onnx.checker.check_model(str(output))


def test_quantize_read_only_default_output(tmp_path, read_only_models):
    source = _save_model(read_only_models, opset=19)
    original = source.read_bytes()
    with pytest.warns(RuntimeWarning, match="model.quant.onnx") as notices:
        quantize(str(source), calibration_eps=["cpu"], override_shapes="x:2x4", log_level="ERROR")

    assert list(read_only_models.iterdir()) == [source]
    assert source.read_bytes() == original
    (output,) = tmp_path.glob("*/model.quant.onnx")
    assert str(output) in str(notices[0].message)
    onnx.checker.check_model(str(output))


def test_quantize_ignores_marker_in_unrelated_ancestor(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    (tmp_path / ".modelopt-quantization-workspace").touch()
    models = tmp_path / "modelopt_quantize_stale"
    models.mkdir()
    marker = models / ".modelopt-quantization.lock"
    marker.write_bytes(b"unrelated file")
    source = _save_model(models, opset=19)
    quantize(str(source), calibration_eps=["cpu"], override_shapes="x:2x4")
    onnx.checker.check_model(str(models / "model.quant.onnx"))
    assert marker.read_bytes() == b"unrelated file"


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "export-subdirectory"])
def test_quantize_refuses_to_publish_inside_another_run(tmp_path, monkeypatch, nested):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, opset=19)
    original = source.read_bytes()
    intermediates = []

    def publish_inside_workspace(model_path, *_):
        output = Path(model_path)
        if nested:
            output = output.parent / "export" / output.name
            output.parent.mkdir()
        intermediates.append(output)
        assert output.parent != tmp_path
        quantize(str(source), calibration_eps=["cpu"], output_path=str(output))

    monkeypatch.setattr(quantize_module, "validate_op_types_spelling", publish_inside_workspace)
    with pytest.raises(ValueError, match="workspace"):
        quantize(str(source), calibration_eps=["cpu"])

    assert source.read_bytes() == original
    assert len(intermediates) == 1
    assert not intermediates[0].exists()
    if nested:
        # The caller created this directory, not the conversion.
        assert list(intermediates[0].parent.iterdir()) == []
    else:
        assert not intermediates[0].parent.exists()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlink traversal")
def test_quantize_uses_symlinked_source_with_parent_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "nested").mkdir()
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    source = _save_model_with_unnamed_output(source_dir, name="model.onnx", external=True)
    other = _save_model_with_unnamed_output(
        other_dir, name="model.onnx", external=True, weight_value=7
    )
    other_original = other.read_bytes()
    alias = other_dir / "link"
    alias.symlink_to(source_dir / "nested", target_is_directory=True)
    source_via_alias = alias / ".." / "model.onnx"
    destination = alias / ".." / "result.onnx"

    assert source_via_alias.resolve() == source.resolve()
    quantize(str(source_via_alias), calibration_eps=["cpu"], output_path=str(destination))

    assert destination.resolve() == source_dir / "result.onnx"
    assert destination.resolve().is_file()
    assert not (other_dir / "result.onnx").exists()
    assert other.read_bytes() == other_original
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    values = np.zeros((2, 3), dtype=np.float32)
    np.testing.assert_allclose(session.run(None, {"x": values})[0], np.full((2, 3), 2))


def test_file_backed_trt_inspection_uses_source_storage(
    tmp_path, monkeypatch, unavailable_tensorrt
):
    source = _save_model_with_unnamed_output(tmp_path)
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path / "missing"))
    monkeypatch.setattr(trt_utils, "_requires_file_backed_parse", lambda model: True)
    unavailable_tensorrt.Builder.side_effect = None
    network = unavailable_tensorrt.Builder.return_value.create_network.return_value
    network.num_layers = 0
    parser = unavailable_tensorrt.OnnxParser.return_value
    parser.parse_from_file.return_value = True
    trt_utils.load_onnx_model(str(source))
    parsed = Path(parser.parse_from_file.call_args.args[0])
    assert parsed.parent.parent == tmp_path
    assert not parsed.parent.exists()


def test_unchanged_model_uses_file_backed_trt_inspection_in_workspace(tmp_path, monkeypatch):
    source = _save_model(tmp_path, opset=19)
    inspect = Mock(return_value=([], {}))
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", True)
    monkeypatch.setattr(trt_utils.platform, "system", lambda: "Linux")
    monkeypatch.setattr(trt_utils, "get_custom_layers", inspect)
    with quantize_module._quantization_workspace(str(tmp_path / "out.onnx"), False, []) as work:
        assert Path(work).is_relative_to(tmp_path)
        _, _, _, loaded_path, _, _ = trt_utils._load_onnx_model(str(source), intermediate_dir=work)
        inspect.assert_called_once_with(str(source), None)
        assert Path(loaded_path).parent == Path(work)


@pytest.mark.parametrize("companion", ["stage.onnx_data", "another.onnx"])
def test_retain_intermediates_keeps_multi_file_sets_together(
    tmp_path, monkeypatch, recwarn, companion
):
    # A concurrent writer can reuse any linked name before a later link fails.
    monkeypatch.setattr(os, "link", Mock(side_effect=AssertionError("partial publication")))
    generated = []
    with quantize_module._quantization_workspace(
        str(tmp_path / "result.onnx"), True, generated
    ) as path:
        work = Path(path)
        (work / "stage.onnx").write_bytes(b"model")
        (work / companion).write_bytes(b"weights")
        generated.extend([str(work / "stage.onnx"), str(work / companion)])

    assert str(work) in str(recwarn.pop(RuntimeWarning).message)
    assert not (tmp_path / "stage.onnx").exists()
    assert not (tmp_path / companion).exists()
    assert (work / "stage.onnx").read_bytes() == b"model"
    assert (work / companion).read_bytes() == b"weights"


@pytest.mark.parametrize("interrupted", [False, True], ids=["calibration", "retention"])
def test_failed_quantization_keeps_private_intermediates(tmp_path, monkeypatch, interrupted):
    link = os.link

    def publish(src, dst):
        if src.name == "stage.onnx":
            raise KeyboardInterrupt
        link(src, dst)

    monkeypatch.setattr(os, "link", publish)
    generated = []
    with (
        pytest.raises(KeyboardInterrupt if interrupted else RuntimeError),
        quantize_module._quantization_workspace(
            str(tmp_path / "result.onnx"), True, generated
        ) as path,
    ):
        work = Path(path)
        (work / "stage.onnx").write_bytes(b"model")
        generated.append(str(work / "stage.onnx"))
        if not interrupted:
            raise RuntimeError("calibration failed")

    assert not (tmp_path / "stage.onnx_data").exists()
    assert not (tmp_path / "stage.onnx").exists()
    assert (work / "stage.onnx").read_bytes() == b"model"


@pytest.mark.parametrize("busy", [False, True])
def test_load_onnx_model_removes_generated_files_when_checker_fails(tmp_path, monkeypatch, busy):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    source = _save_model(tmp_path, name="model.pb")
    original = source.read_bytes()
    intermediates = []
    real_check_model = onnx.checker.check_model
    blocked = []

    def reject_remove(path, *args, **kwargs):
        if blocked and Path(path) == blocked[0]:
            raise PermissionError("busy model")
        return remove(path, *args, **kwargs)

    remove = os.remove
    monkeypatch.setattr(os, "remove", reject_remove)

    def reject_generated_copy(model_or_path, *args, **kwargs):
        if isinstance(model_or_path, str) and model_or_path != str(source):
            if busy:
                blocked.append(Path(model_or_path))
            raise onnx.checker.ValidationError("simulated checker failure")
        return real_check_model(model_or_path, *args, **kwargs)

    monkeypatch.setattr(onnx.checker, "check_model", reject_generated_copy)
    with pytest.raises(onnx.checker.ValidationError, match="simulated checker failure"):
        trt_utils.load_onnx_model(
            str(source),
            override_shapes="x:2x4",
            use_external_data_format=True,
            intermediate_generated_files=intermediates,
        )

    assert source.read_bytes() == original
    if busy:
        assert blocked[0].exists()
        assert not Path(str(blocked[0]) + "_data").exists()
    else:
        assert set(tmp_path.iterdir()) == {source}
    assert intermediates == []


def test_save_intermediate_onnx_removes_partial_files_on_failure(tmp_path, monkeypatch):
    """A failed save must release its claim and preserve neighboring user files."""
    model = onnx.load(_save_model(tmp_path))
    preferred = tmp_path / "model_static.onnx"
    preferred_sidecar = Path(str(preferred) + "_data")
    preferred_sidecar.write_bytes(b"user weights")
    preserved_sibling = tmp_path / "model_static_2.onnx"
    preserved_sibling.write_bytes(b"user model")
    intermediate_files = []

    def write_partial_model(model, path, save_as_external_data=False, **kwargs):
        Path(path).write_bytes(b"partial model")
        if save_as_external_data:
            Path(str(path) + "_data").write_bytes(b"partial weights")
        raise OSError("simulated save failure")

    monkeypatch.setattr(onnx_utils, "save_onnx", write_partial_model)
    with pytest.raises(OSError, match="simulated save failure"):
        onnx_utils.save_intermediate_onnx(
            model, str(preferred), save_as_external_data=True, intermediate_files=intermediate_files
        )

    failed_path = tmp_path / "model_static_1.onnx"
    assert not failed_path.exists()
    assert not Path(str(failed_path) + "_data").exists()
    assert preferred_sidecar.read_bytes() == b"user weights"
    assert preserved_sibling.read_bytes() == b"user model"
    assert intermediate_files == []


def test_cpu_fallback_allows_simplified_layer_norm(tmp_path, unavailable_tensorrt):
    # ModelOpt registers default-domain SimplifiedLayerNormalization, which ORT runs on CPU.
    gamma = numpy_helper.from_array(np.ones((4,), dtype=np.float32), "gamma")
    graph = helper.make_graph(
        [
            helper.make_node(
                "SimplifiedLayerNormalization",
                ["x", "gamma"],
                ["y"],
                name="rmsnorm",
                axis=-1,
                epsilon=1e-5,
            )
        ],
        "rmsnorm_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        initializer=[gamma],
    )
    path = tmp_path / "rmsnorm.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path
    )

    loaded, has_custom, custom_ops, _, _, trt_unavailable = trt_utils._load_onnx_model(
        str(path), allow_cpu_fallback=True
    )
    assert trt_unavailable and not has_custom and not custom_ops
    session = ort.InferenceSession(loaded.SerializeToString(), providers=["CPUExecutionProvider"])
    values = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
    out = session.run(None, {"x": values})[0]
    expected = values / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("nested", [False, True], ids=["top-level", "inactive-if-branch"])
def test_cpu_fallback_rejects_custom_domain_ops(tmp_path, unavailable_tensorrt, nested):
    parameter = onnx.defs.OpSchema.FormalParameter
    schema = onnx.defs.OpSchema(
        "IdentityConv",
        "test.plugins",
        1,
        inputs=[parameter("X", "T"), parameter("W", "T")],
        outputs=[parameter("Y", "T")],
        type_constraints=[("T", ["tensor(float)"], "")],
    )
    onnx.defs.register_schema(schema)
    try:
        path = _save_model(
            tmp_path,
            op_type="IdentityConv",
            domain="test.plugins",
            nested=nested,
        )
        onnx.checker.check_model(str(path), check_custom_domain=True)
        with pytest.raises(trt_utils._TensorRTUnavailableError):
            trt_utils._load_onnx_model(str(path), allow_cpu_fallback=True)
    finally:
        onnx.defs.deregister_schema(schema.name, schema.since_version, schema.domain)


@pytest.mark.parametrize("trt_plugins", [[], ["plugin.so"]])
def test_cpu_fallback_requires_tensorrt_for_explicit_plugins(
    tmp_path, unavailable_tensorrt, trt_plugins
):
    path = _save_model(tmp_path)
    with pytest.raises(trt_utils._TensorRTUnavailableError):
        trt_utils._load_onnx_model(str(path), trt_plugins=trt_plugins, allow_cpu_fallback=True)


def test_load_onnx_model_preserves_parser_failure(tmp_path, unavailable_tensorrt):
    path = _save_model(tmp_path)
    unavailable_tensorrt.Builder.side_effect = None
    unavailable_tensorrt.OnnxParser.return_value.parse_from_file.return_value = False
    unavailable_tensorrt.OnnxParser.return_value.num_errors = 0
    with pytest.raises(Exception, match="Failed to parse ONNX file"):
        trt_utils.load_onnx_model(str(path))


def test_cpu_quantization_without_cuda(tmp_path, unavailable_tensorrt, monkeypatch):
    # Simulate an image where CUDA/TensorRT libraries exist on disk so _prepare_ep_list would
    # otherwise include GPU EPs unless quantize() narrows the mixed list to CPU after builder failure.
    monkeypatch.setattr(ort_utils, "_check_for_libcudnn", lambda: True)
    monkeypatch.setattr(ort_utils, "_check_for_tensorrt", lambda min_version=None: True)
    real_session = ort.InferenceSession
    seen_providers = []

    def tracking_session(*args, **kwargs):
        seen_providers.append(list(kwargs.get("providers") or []))
        return real_session(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", tracking_session)

    rng = np.random.default_rng(6975097)
    gamma = np.ones((16,), dtype=np.float32)
    weights = rng.normal(size=(16, 16)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node(
                "SimplifiedLayerNormalization",
                ["x", "gamma"],
                ["norm"],
                name="rmsnorm",
                axis=-1,
                epsilon=1e-5,
            ),
            helper.make_node("MatMul", ["norm", "weight"], ["y"], name="operation"),
        ],
        "cpu_quantization",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 16])],
        initializer=[
            numpy_helper.from_array(gamma, "gamma"),
            numpy_helper.from_array(weights, "weight"),
        ],
    )
    path = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path
    )
    output = tmp_path / "quantized.onnx"
    quantize(
        str(path),
        calibration_data=rng.normal(size=(128, 16)).astype(np.float32),
        calibration_method="max",
        calibration_eps=["cpu", "cuda:0", "trt"],
        input_shapes_profile=[
            {},
            {"trt_profile_min_shapes": "x:2x16"},
            {"trt_profile_min_shapes": "x:2x16"},
        ],
        nodes_to_quantize=["operation"],
        high_precision_dtype="fp32",
        output_path=str(output),
    )
    assert seen_providers and all(
        [ep[0] if isinstance(ep, tuple) else ep for ep in p] == ["CPUExecutionProvider"]
        for p in seen_providers
    )
    model = onnx.load(output)
    onnx.checker.check_model(model)
    assert {"QuantizeLinear", "DequantizeLinear"} <= {node.op_type for node in model.graph.node}
    session = real_session(str(output), providers=["CPUExecutionProvider"])
    values = rng.normal(size=(2, 16)).astype(np.float32)
    actual = session.run(None, {"x": values})[0]
    normed = values / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + 1e-5)
    expected = normed @ weights
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert np.isfinite(actual).all()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.1


@pytest.mark.parametrize("calibration_eps", [["trt"], ["cuda:0"]])
def test_quantize_without_cpu_ep_propagates_builder_failure(
    tmp_path, unavailable_tensorrt, monkeypatch, calibration_eps
):
    path = _save_model(tmp_path, op_type="MatMul", opset=19)
    path_static = tmp_path / "static.onnx"
    model = onnx.load(path)
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
    onnx.save(model, path_static)

    def fail_if_session_created(*args, **kwargs):
        raise AssertionError(
            "ORT InferenceSession must not be created when CPU EP was not requested"
        )

    monkeypatch.setattr(ort, "InferenceSession", fail_if_session_created)
    output = tmp_path / "quantized.onnx"
    with pytest.raises(trt_utils._TensorRTUnavailableError):
        quantize(
            str(path_static),
            calibration_data=np.ones((2, 4), dtype=np.float32),
            calibration_method="max",
            calibration_eps=calibration_eps,
            output_path=str(output),
        )
    assert not output.exists()


def test_get_custom_layers_without_tensorrt_says_how_to_remediate(monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)

    with pytest.raises(ImportError, match="Install or repair"):
        trt_utils.get_custom_layers("model.onnx", [])


def test_quantize_cleans_loader_copy_when_preprocessing_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    monkeypatch.setattr(quantize_module.tempfile, "tempdir", str(tmp_path))
    path = _save_model(tmp_path, name="model.pb", opset=19)
    source = path.read_bytes()
    output = tmp_path / "result.onnx"

    def fail_after_load(_):
        raise RuntimeError("simulated preprocessing failure")

    monkeypatch.setattr(quantize_module, "clear_stale_value_info", fail_after_load)
    with pytest.raises(RuntimeError, match="simulated preprocessing failure"):
        quantize_module.quantize(
            str(path),
            calibration_eps=["cpu"],
            override_shapes="x:2x4",
            output_path=str(output),
            keep_intermediate_files=False,
        )

    assert path.read_bytes() == source
    assert not output.exists()
    assert not list(tmp_path.glob("modelopt_quantize_*"))
    assert not list(tmp_path.glob("modelopt_model_*"))
    assert not list(tmp_path.glob("modelopt_infer_*"))


@pytest.mark.parametrize("missing_part", ["functions", "opset_import"])
def test_standalone_loader_rejects_inference_without_local_functions(
    tmp_path, monkeypatch, missing_part
):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    function = helper.make_function(
        "custom.domain",
        "IdentityFn",
        ["X"],
        ["Y"],
        [helper.make_node("Identity", ["X"], ["Y"])],
        [helper.make_opsetid("", 18)],
    )
    node = helper.make_node("IdentityFn", ["x"], ["y"], domain="custom.domain")
    graph = helper.make_graph(
        [node],
        "with_function",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    source_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom.domain", 1)],
        ir_version=10,
    )
    source_model.functions.extend([function])
    source = tmp_path / "functions.onnx"
    onnx.save(source_model, source)
    source_snapshot = source.read_bytes()
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(tmp_path / "system"))
    Path(trt_utils.tempfile.tempdir).mkdir()
    attempts = []

    def write_missing_function(src, dst, *args, **kwargs):
        attempts.append(Path(dst))
        if len(attempts) == 1:
            incomplete = onnx.load(src)
            if missing_part == "functions":
                incomplete.ClearField("functions")
            else:
                incomplete.ClearField("opset_import")
                incomplete.opset_import.extend([helper.make_opsetid("", 18)])
            onnx.save(incomplete, dst)
        else:
            onnx.save(source_model, dst)

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", write_missing_function)
    loaded, _, _, saved, _ = trt_utils.load_onnx_model(str(source))

    assert len(attempts) == 2
    assert len(loaded.functions) == len(source_model.functions) == 1
    assert loaded.functions[0].name == "IdentityFn"
    assert any(opset.domain == "custom.domain" for opset in loaded.opset_import)
    onnx.checker.check_model(saved)
    assert source.read_bytes() == source_snapshot


@pytest.mark.parametrize(
    "storage_error",
    tuple(dict.fromkeys((errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)))),
    ids=lambda value: errno.errorcode.get(value, str(value)),
)
def test_standalone_loader_retries_model_save_with_external_weights(
    tmp_path, monkeypatch, storage_error
):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    models = tmp_path / "models"
    models.mkdir()
    system = tmp_path / "system"
    system.mkdir()
    source = _save_model_with_unnamed_output(models, external=True, shape=(32, 32))
    source_snapshot = {path.name: path.read_bytes() for path in models.iterdir()}
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(system))
    real_save = onnx_utils.save_onnx
    attempts = []

    def save(model, path, external, **kwargs):
        path = Path(path)
        attempts.append(path)
        if path.parent.parent == models and len(attempts) == 1:
            path.write_bytes(b"partial model")
            Path(str(path) + "_data").write_bytes(b"partial weights")
            raise OSError(storage_error, "preferred model volume full")
        return real_save(model, str(path), external, **kwargs)

    monkeypatch.setattr(onnx_utils, "save_onnx", save)
    _, _, _, saved, _ = trt_utils.load_onnx_model(str(source), use_external_data_format=True)

    assert [path.parent.parent for path in attempts] == [models, system]
    assert Path(saved).parent.parent == system
    assert {path.name: path.read_bytes() for path in models.iterdir()} == source_snapshot
    assert Path(saved + "_data").stat().st_size >= 1024
    onnx.checker.check_model(saved)
    np.testing.assert_allclose(
        numpy_helper.to_array(onnx.load(saved, load_external_data=True).graph.initializer[0]),
        np.full((32, 32), 2, dtype=np.float32),
    )


@pytest.mark.parametrize(
    "storage_error",
    tuple(dict.fromkeys((errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)))),
    ids=lambda value: errno.errorcode.get(value, str(value)),
)
def test_file_backed_trt_inspection_retries_save_on_full_volume(
    tmp_path, monkeypatch, unavailable_tensorrt, storage_error
):
    source = _save_model_with_unnamed_output(tmp_path, shape=(32, 32))
    model = onnx.load(source)
    preferred = tmp_path / "preferred"
    preferred.mkdir()
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(system))
    monkeypatch.setattr(trt_utils, "_requires_file_backed_parse", lambda _: True)

    unavailable_tensorrt.Builder.side_effect = None
    network = unavailable_tensorrt.Builder.return_value.create_network.return_value
    network.num_layers = 0
    parser = unavailable_tensorrt.OnnxParser.return_value
    parser.parse_from_file.return_value = True
    real_save = onnx.save
    attempts = []

    def save(model_to_save, path, *args, **kwargs):
        path = Path(path)
        attempts.append(path)
        if path.parent.parent == preferred and len(attempts) == 1:
            path.write_bytes(b"partial model")
            raise OSError(storage_error, "preferred TensorRT volume full")
        return real_save(model_to_save, str(path), *args, **kwargs)

    monkeypatch.setattr(trt_utils.onnx, "save", save)
    trt_utils.get_custom_layers(model, [], temporary_dir=str(preferred))

    assert [path.parent.parent for path in attempts] == [preferred, system]
    assert parser.parse_from_file.call_count == 1
    parsed = Path(parser.parse_from_file.call_args.args[0])
    assert parsed.parent.parent == system
    assert not list(preferred.glob("modelopt_trt_*/**/*"))


@pytest.mark.parametrize("custom_op", [False, True])
def test_loader_preserves_input_order_with_initializer_input_override(
    tmp_path, monkeypatch, custom_op
):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", custom_op)
    if custom_op:
        monkeypatch.setattr(trt_utils.platform, "system", lambda: "Linux")
        monkeypatch.setattr(trt_utils, "get_custom_layers", lambda *a, **kw: (["plugin"], {}))
        monkeypatch.setattr(trt_utils, "infer_types_shapes_tensorrt", lambda model, *_: model)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4])
    unused = helper.make_tensor_value_info("unused", TensorProto.FLOAT, [1])
    w = helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])
    graph = helper.make_graph(
        [
            helper.make_node("Add", ["x", "w"], ["h"]),
            helper.make_node("Identity", ["h"], ["y"], name="plugin"),
        ],
        "add_identity",
        [x, w, unused],
        [y],
        initializer=[
            numpy_helper.from_array(np.eye(4, dtype=np.float32), "w"),
            numpy_helper.from_array(np.array([7], dtype=np.float32), "unused"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    source = tmp_path / "add.pb"
    onnx.save(model, source)
    source_snapshot = source.read_bytes()

    loaded, _, _, loaded_path, _ = trt_utils.load_onnx_model(str(source), override_shapes="x:4x4")

    assert [value.name for value in loaded.graph.input] == ["x", "w", "unused"]
    defaults = {v.name: v for v in loaded.graph.initializer}
    np.testing.assert_array_equal(numpy_helper.to_array(defaults["unused"]), [7])
    x_shape = loaded.graph.input[0].type.tensor_type.shape.dim
    w_shape = loaded.graph.input[1].type.tensor_type.shape.dim
    assert [dim.dim_value for dim in x_shape] == [4, 4]
    assert [dim.dim_value for dim in w_shape] == [4, 4]
    assert source.read_bytes() == source_snapshot
    onnx.checker.check_model(loaded_path)
    if custom_op:
        saved = onnx.load(loaded_path)
        assert saved.graph.node[-1].domain == "trt.plugins"
        assert [value.name for value in saved.graph.input] == ["x", "w", "unused"]
        return
    session = ort.InferenceSession(loaded_path, providers=["CPUExecutionProvider"])
    values = np.ones((4, 4), dtype=np.float32)
    np.testing.assert_allclose(
        session.run(None, {"x": values})[0], values + np.eye(4, dtype=np.float32)
    )
    override = np.full_like(values, 5)
    np.testing.assert_allclose(
        session.run(None, {"x": values, "w": override})[0], values + override
    )


@pytest.mark.parametrize("allow_fallback", [False, True])
def test_file_backed_trt_inspection_controls_tempdir_allocation_fallback(
    tmp_path, monkeypatch, unavailable_tensorrt, allow_fallback
):
    source = _save_model_with_unnamed_output(tmp_path, shape=(32, 32))
    model = onnx.load(source)
    preferred = tmp_path / "preferred"
    preferred.mkdir()
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setattr(trt_utils.tempfile, "tempdir", str(system))
    monkeypatch.setattr(trt_utils, "_requires_file_backed_parse", lambda _: True)

    unavailable_tensorrt.Builder.side_effect = None
    network = unavailable_tensorrt.Builder.return_value.create_network.return_value
    network.num_layers = 0
    parser = unavailable_tensorrt.OnnxParser.return_value
    parser.parse_from_file.return_value = True
    real_temporary_directory = trt_utils.tempfile.TemporaryDirectory
    attempts = []

    def allocate(*args, **kwargs):
        attempts.append(kwargs.get("dir"))
        if kwargs.get("dir") == str(preferred):
            raise OSError(errno.ENOSPC, "preferred TensorRT directory full")
        return real_temporary_directory(*args, **kwargs)

    monkeypatch.setattr(trt_utils.tempfile, "TemporaryDirectory", allocate)
    if allow_fallback:
        trt_utils.get_custom_layers(
            model,
            [],
            temporary_dir=str(preferred),
            allow_system_temp_fallback=True,
        )
        parsed = Path(parser.parse_from_file.call_args.args[0])
        assert parsed.parent.parent == system
        assert parser.parse_from_file.call_count == 1
        assert attempts == [str(preferred), None]
    else:
        with pytest.raises(OSError, match="preferred TensorRT directory full"):
            trt_utils.get_custom_layers(
                model,
                [],
                temporary_dir=str(preferred),
                allow_system_temp_fallback=False,
            )
        assert parser.parse_from_file.call_count == 0
        assert attempts == [str(preferred)]
