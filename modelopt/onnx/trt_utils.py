# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""This module contains TensorRT utils."""

import contextlib
import copy
import ctypes
import errno
import filecmp
import os
import platform
import tempfile

import lief
import onnx
import onnx_graphsurgeon as gs
from google.protobuf.message import DecodeError

from modelopt.onnx.logging_config import logger
from modelopt.onnx.utils import (
    export_onnx,
    get_dynamic_graph_inputs,
    get_tensor_by_name,
    parse_shapes_spec,
    register_simplified_layer_norm_schema,
    save_intermediate_onnx,
)

try:
    import tensorrt as trt

    TRT_PYTHON_AVAILABLE = True
except ImportError:
    TRT_PYTHON_AVAILABLE = False

MAX_IR_VERSION = 10
_STORAGE_FULL = (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))


_CPU_FALLBACK_ALLOWED_DOMAINS = frozenset({"", "ai.onnx", "ai.onnx.ml", "com.microsoft"})


class _TensorRTUnavailableError(RuntimeError):
    """TensorRT bindings are installed but its builder cannot initialize."""


def _has_only_standard_onnx_ops(model: onnx.ModelProto) -> bool:
    """Return True when every node (including subgraphs) uses a standard ONNX/ORT domain."""
    graphs = [model.graph]
    while graphs:
        for node in graphs.pop().node:
            if node.domain not in _CPU_FALLBACK_ALLOWED_DOMAINS:
                return False
            for attr in node.attribute:
                subgraphs = (
                    (attr.g,)
                    if attr.type == onnx.AttributeProto.GRAPH
                    else (attr.graphs if attr.type == onnx.AttributeProto.GRAPHS else ())
                )
                graphs.extend(subgraphs)
    return True


def _ensure_standard_onnx_ops(model: onnx.ModelProto, cause: Exception | None = None) -> None:
    if not _has_only_standard_onnx_ops(model):
        raise _TensorRTUnavailableError(
            "Cannot inspect custom ONNX operators without a usable TensorRT runtime "
            "and CUDA device for plugin discovery."
        ) from cause


def _is_static_plugin(plugin_path: str) -> bool:
    """Check if a plugin is statically linked against 'libnvinfer'.

    Args:
        plugin_path: Path to the plugin .so file.

    Returns:
        True if plugin is statically linked, False otherwise.
    """
    try:
        return any(dep.startswith("libnvinfer.so") for dep in lief.parse(plugin_path).libraries)
    except Exception as e:
        logger.debug(
            f"Could not find 'libnvinfer.so' link in {plugin_path}: {e}. Assuming it's dynamically linked."
        )
        return False


def _load_trt_plugin(plugin_path: str, registry) -> None:
    """Load a TensorRT plugin using the appropriate method.

    Static plugins (linked against 'libnvinfer') are loaded with ctypes.CDLL to avoid double-loading TensorRT and
    thus avoid SegFault error. Dynamic plugins use registry.load_library for proper TensorRT registration.

    Args:
        plugin_path: Path to the plugin .so file.
        registry: TensorRT plugin registry.
    """
    is_static = _is_static_plugin(plugin_path)
    logger.debug(f"Loading {'static' if is_static else 'dynamic'} plugin: {plugin_path}")

    if is_static:
        # Static plugins: use ctypes.CDLL to avoid double-loading 'libnvinfer'.
        ctypes.CDLL(plugin_path)
    else:
        # Dynamic plugins: use registry.load_library for proper TensorRT registration, falling back to ctypes.CDLL
        # as needed.
        try:
            registry.load_library(plugin_path)
        except Exception as e:
            logger.warning(f"registry.load_library() failed: {e}, falling back to ctypes.CDLL()")
            ctypes.CDLL(plugin_path)


def _requires_file_backed_parse(model: onnx.ModelProto) -> bool:
    """Return True if the model must be parsed from a file rather than in-memory bytes.

    TensorRT's in-memory ``OnnxParser.parse(bytes)`` can silently return an empty network
    (0 layers/0 tensors) for models at or above the protobuf 2 GiB limit, even though
    ``SerializeToString()`` succeeds. In that regime we must serialize to an external-data
    file and use ``parse_from_file()`` instead. If the size cannot even be computed
    (e.g. ``ByteSize()`` overflows), we conservatively route through the file path as well.

    Args:
        model: In-memory ONNX model.

    Returns:
        True if the model should be parsed via a temporary external-data file.
    """
    try:
        return model.ByteSize() >= onnx.checker.MAXIMUM_PROTOBUF
    except Exception as e:
        logger.debug(f"Could not compute model ByteSize ({e}); using file-backed TRT parsing.")
        return True


def _model_scratch(
    prefix: str, parent: str | None, *, allow_system_temp_fallback: bool = True
) -> tempfile.TemporaryDirectory:
    """Retry directory allocation on the system volume if the preferred one is full."""
    try:
        return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)
    except OSError:
        if parent is None or not allow_system_temp_fallback:
            raise
        return tempfile.TemporaryDirectory(prefix=prefix)


def get_custom_layers(
    onnx_path: str | onnx.ModelProto,
    trt_plugins: list[str] | None,
    strongly_typed: bool = False,
    *,
    temporary_dir: str | None = None,
    allow_system_temp_fallback: bool = True,
) -> tuple[list[str], dict]:
    """Gets custom layers in ONNX model.

    Args:
        onnx_path: Path or ModelProto of the input ONNX model.
        trt_plugins: list with paths to custom TensorRT plugins.
        strongly_typed: Boolean indicating whether to run TensorRT inference in stronglyTyped mode or not.
        temporary_dir: Preferred parent for file-backed inspection of a large in-memory model.
        allow_system_temp_fallback: Retry file-backed inspection in the system temporary directory
            when the preferred directory runs out of space.

    Returns:
        List of custom layers.
        Dictionary containing tensors information: {'tensor_name': {'shape': tensor.shape, 'dtype': tensor.dtype}}
    """
    if not TRT_PYTHON_AVAILABLE:
        raise ImportError(
            "TensorRT Python bindings could not be imported and are required for custom-layer "
            "introspection. Install or repair a compatible TensorRT installation."
        )

    logger.debug("Checking for custom TensorRT ops")

    # Initialize TensorRT logger and plugins
    trt_logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(trt_logger, "")

    # Load custom TensorRT plugins
    if trt_plugins:
        logger.debug(f"Loading {len(trt_plugins)} TensorRT plugin(s)")
        registry = trt.get_plugin_registry()

        for plugin in trt_plugins:
            _load_trt_plugin(plugin, registry)

        logger.debug(f"Total registered plugin creators: {len(registry.all_creators)}")
    try:
        builder = trt.Builder(trt_logger)
    except (TypeError, RuntimeError) as e:
        raise _TensorRTUnavailableError(
            "TensorRT custom-layer inspection requires a usable CUDA device and TensorRT runtime."
        ) from e
    network = (
        builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        if strongly_typed
        else builder.create_network()
    )
    logger.debug("Created TensorRT builder and network")

    # Parse ONNX file.
    #
    # For an in-memory ModelProto at or above the protobuf 2 GiB limit, TensorRT's
    # `parser.parse(bytes)` can silently build an empty network (0 layers/0 tensors) even
    # though `SerializeToString()` succeeds. Route such models through a temporary
    # external-data file and `parse_from_file()` (the same branch used for string paths, and
    # matching ModelOpt's file-backed policy in `save_onnx()`/`load_onnx_model()`).
    parser = trt.OnnxParser(network, trt_logger)
    if isinstance(onnx_path, str):
        parse_ok = parser.parse_from_file(onnx_path)
    elif _requires_file_backed_parse(onnx_path):

        def _write_file_backed_model(tmpdir: str) -> str:
            model_path = os.path.join(tmpdir, "model.onnx")
            # Deep-copy so externalization doesn't strip weights from the caller's model.
            model_copy = copy.deepcopy(onnx_path)
            onnx.save(
                model_copy,
                model_path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=f"{os.path.basename(tmpdir)}.data",
                size_threshold=0,
            )
            return model_path

        while True:
            with _model_scratch(
                "modelopt_trt_",
                temporary_dir,
                allow_system_temp_fallback=allow_system_temp_fallback,
            ) as tmpdir:
                try:
                    model_path = _write_file_backed_model(tmpdir)
                except OSError as exc:
                    if (
                        not allow_system_temp_fallback
                        or exc.errno not in _STORAGE_FULL
                        or temporary_dir is None
                        or os.path.realpath(os.path.dirname(tmpdir))
                        == os.path.realpath(tempfile.gettempdir())
                    ):
                        raise
                    temporary_dir = None
                    continue
                # A parser error is not a failed write. Never replay the parse.
                parse_ok = parser.parse_from_file(model_path)
                break
    else:
        parse_ok = parser.parse(onnx_path.SerializeToString())
    if not parse_ok:
        error_str = [str(parser.get_error(error)) for error in range(parser.num_errors)]
        raise Exception(f"Failed to parse ONNX file: {''.join(error_str)}")

    # Obtain layer info
    custom_layers = []
    all_tensor_info = {}
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)

        # Obtain plugin layer names
        if "PLUGIN" in str(layer.type):
            custom_layers.append(layer.name)
            logger.debug(f"Found custom layer: {layer.name}")

        # Collect all tensors' type and shape.
        # Replace dynamic axis representation from -1 to 'unk' for 'onnxsim' support if enabled.
        for i in range(layer.num_inputs):
            input_tensor = layer.get_input(i)
            if input_tensor:
                all_tensor_info[input_tensor.name] = {
                    "shape": ["unk" if (s == -1) else s for s in input_tensor.shape],
                    "dtype": input_tensor.dtype,
                }

        for i in range(layer.num_outputs):
            output_tensor = layer.get_output(i)
            if output_tensor and not all_tensor_info.get(output_tensor.name):
                all_tensor_info[output_tensor.name] = {
                    "shape": ["unk" if (s == -1) else s for s in output_tensor.shape],
                    "dtype": output_tensor.dtype,
                }

    logger.info(f"Found {len(custom_layers)} custom layers and {len(all_tensor_info)} tensors")
    return custom_layers, all_tensor_info


def infer_types_shapes(model: onnx.ModelProto, all_tensor_info: dict) -> onnx.ModelProto:
    """Updates tensor shapes in ONNX graph.

    Args:
        model: ONNX model.
        all_tensor_info: Dictionary containing tensors information.

    Returns:
        onnx.ModelProto: ONNX model with inferred types and shapes.
    """
    logger.debug("Inferring types and shapes for graph tensors")

    def _map_trt_to_onnx_type(trt_type: trt.DataType):
        trt_to_onnx_dtype_mapping = {
            trt.float32: onnx.TensorProto.FLOAT,
            trt.float16: onnx.TensorProto.FLOAT16,
            trt.bfloat16: onnx.TensorProto.BFLOAT16,
            trt.int4: onnx.TensorProto.INT4,
            trt.int8: onnx.TensorProto.INT8,
            trt.uint8: onnx.TensorProto.UINT8,
            trt.int32: onnx.TensorProto.INT32,
            trt.int64: onnx.TensorProto.INT64,
            trt.bool: onnx.TensorProto.BOOL,
            trt.fp8: onnx.TensorProto.FLOAT8E4M3FN,
            trt.fp4: onnx.TensorProto.FLOAT4E2M1,
        }
        try:
            return trt_to_onnx_dtype_mapping[trt_type]
        except TypeError as e:
            logger.warning(f"{e}. TRT datatype: {trt_type}. Setting to None")
            return None

    def _create_tensor_shape_proto_from_np_arr(np_arr):
        new_shape_proto = onnx.TensorShapeProto()
        for dim_val in np_arr:
            dim = onnx.TensorShapeProto.Dimension()
            setattr(dim, "dim_param" if isinstance(dim_val, str) else "dim_value", dim_val)
            new_shape_proto.dim.append(dim)
        return new_shape_proto

    for node in model.graph.node:
        for out in node.output:
            if out not in all_tensor_info:
                continue

            tensor = get_tensor_by_name(model, out)
            if isinstance(tensor, onnx.ValueInfoProto):
                if not tensor.type.tensor_type.elem_type:
                    tensor.type.tensor_type.elem_type = _map_trt_to_onnx_type(
                        all_tensor_info[tensor.name]["dtype"]
                    )
                if all_tensor_info[tensor.name]["shape"]:
                    tensor.type.tensor_type.shape.CopyFrom(
                        _create_tensor_shape_proto_from_np_arr(
                            all_tensor_info[tensor.name]["shape"]
                        )
                    )
            elif tensor is None:
                tensor = onnx.helper.make_tensor_value_info(
                    name=out,
                    elem_type=_map_trt_to_onnx_type(all_tensor_info[out]["dtype"]),
                    shape=all_tensor_info[out]["shape"],
                )
                model.graph.value_info.append(tensor)

    logger.info("Updated tensors with type and shape information")

    # Topologically sort graph
    graph = gs.import_onnx(model)
    graph.cleanup().toposort()
    model = export_onnx(graph)

    return model


def set_trt_plugin_domain(model: onnx.ModelProto, custom_ops: list[str]) -> onnx.ModelProto:
    """Set TensorRT plugin domain info in the graph.

    Args:
        model: ONNX model to set custom op domain.
        custom_ops: list of custom ops.

    Returns:
        onnx.ModelProto: ONNX model with domain set in custom ops.
    """
    logger.info(f"Found custom operators: {custom_ops}")
    trt_plugin_domain = "trt.plugins"
    trt_plugin_version = 1

    graph = gs.import_onnx(model)
    for node in graph.nodes:
        if node.op in custom_ops:
            # Add TRT domain to each custom node
            node.domain = trt_plugin_domain

    # Add TRT domain and version to the graph
    model = export_onnx(graph)
    model.opset_import.append(onnx.helper.make_opsetid(trt_plugin_domain, trt_plugin_version))
    logger.info(f"Added TRT plugin domain {trt_plugin_domain} version {trt_plugin_version}")
    return model


def infer_types_shapes_tensorrt(
    model: onnx.ModelProto,
    trt_plugins: list[str] = [],
    all_tensor_info: dict = {},
    strongly_typed: bool = False,
) -> onnx.ModelProto:
    """Update tensor types and shapes from TensorRT inference data.

    Args:
        model: ONNX model to infer types and shapes.
        trt_plugins: list of TensorRT plugin library paths in .so format (compiled shared library).
        all_tensor_info: dictionary with tensor data from TensorRT run.
        strongly_typed: boolean indicating if the TensorRT run should be stronglyTyped or not.

    Returns:
        onnx.ModelProto: ONNX model with inferred types and shapes.
    """
    # Obtain tensor data if not given
    if not all_tensor_info:
        _, all_tensor_info = get_custom_layers(model, trt_plugins, strongly_typed)

    # Ensure that all tensors in the graph have type and shape info
    return infer_types_shapes(model, all_tensor_info)


def _load_onnx_model(
    onnx_path: str,
    trt_plugins: list[str] | None = None,
    override_shapes: str | None = None,
    use_external_data_format: bool = False,
    intermediate_generated_files: list[str] | None = None,
    allow_cpu_fallback: bool = False,
    intermediate_dir: str | None = None,
) -> tuple[onnx.ModelProto, bool, list[str], str, bool, bool]:
    """Internal implementation of ``load_onnx_model()`` with opt-in CPU fallback.

    Defaults ``allow_cpu_fallback`` to ``False`` so the public ``load_onnx_model()`` wrapper keeps
    its existing 5-tuple return signature and error behavior unchanged, while ``quantize()`` can
    opt into CPU fallback and receive the sixth ``trt_unavailable`` flag to narrow calibration EPs.
    """
    custom_ops = []
    has_custom_op = False
    trt_unavailable = False

    # Before shape inference, so ONNX can infer and check this ONNX Runtime op.
    register_simplified_layer_norm_schema()

    # Path-based inference supports large models. Its default destination is the
    # source itself, so write elsewhere and resolve relative weights at the source.
    source_dir = os.path.realpath(os.path.dirname(onnx_path) or os.curdir)
    inference_dir = intermediate_dir
    if inference_dir is None and os.access(source_dir, os.W_OK):
        inference_dir = source_dir

    source_function_signatures: set[tuple[str, str, str]] | None = None
    source_opset_imports: set[tuple[str, int]] | None = None
    source_ir_version: int | None = None
    onnx_model: onnx.ModelProto
    while True:
        with _model_scratch(
            "modelopt_infer_",
            inference_dir,
            allow_system_temp_fallback=intermediate_dir is None,
        ) as tmp_dir:
            parent = os.path.dirname(tmp_dir)
            inferred_path = os.path.join(tmp_dir, "inferred.onnx")
            try:
                # Reserve the output here so a native stream failure cannot
                # hide ENOSPC or EDQUOT behind a later FileNotFoundError.
                with open(inferred_path, "xb"):
                    pass
                onnx.shape_inference.infer_shapes_path(onnx_path, inferred_path)
            except OSError as exc:
                # Standalone inference may run out of space after directory creation.
                # Quantize already retries the entire preprocessing step.
                if (
                    intermediate_dir is not None
                    or inference_dir != parent
                    or exc.errno not in _STORAGE_FULL
                ):
                    raise
                inference_dir = None
                continue
            # ORT can write sibling files next to the model it receives. Compare
            # before parsing the generated payload so the source is not retained
            # alongside a large inferred model in memory.
            inferred_changed = not filecmp.cmp(onnx_path, inferred_path, shallow=False)
            if inferred_changed and source_function_signatures is None:
                source_model = onnx.load(onnx_path, load_external_data=False)
                source_function_signatures = {
                    (function.domain, function.name, function.overload)
                    for function in source_model.functions
                }
                source_opset_imports = {
                    (opset.domain, opset.version) for opset in source_model.opset_import
                }
                source_ir_version = source_model.ir_version
                del source_model
            candidate_model: onnx.ModelProto | None = None
            try:
                candidate_model = onnx.load(inferred_path, load_external_data=False)
                if not candidate_model.HasField("graph"):
                    raise DecodeError("Shape inference wrote an incomplete model")
            except DecodeError:
                candidate_model = None
                # Some native writers return normally after a short write.
                # Only retry the generated file, never a source parsing error.
                if intermediate_dir is not None:
                    raise OSError(
                        errno.ENOSPC, "Shape inference wrote an incomplete model"
                    ) from None
                if inference_dir != parent:
                    raise
                inference_dir = None
                continue
            if inferred_changed:
                assert candidate_model is not None
                if source_function_signatures is None:
                    raise RuntimeError("Source model signatures were not captured")
                inferred_function_signatures = {
                    (function.domain, function.name, function.overload)
                    for function in candidate_model.functions
                }
                inferred_opset_imports = {
                    (opset.domain, opset.version) for opset in candidate_model.opset_import
                }
                missing_functions = not source_function_signatures.issubset(
                    inferred_function_signatures
                )
                missing_opsets = (
                    source_ir_version is not None
                    and source_ir_version >= 3
                    and source_opset_imports is not None
                    and not source_opset_imports.issubset(inferred_opset_imports)
                )
                if missing_functions or missing_opsets:
                    candidate_model = None
                    if intermediate_dir is not None:
                        raise OSError(errno.ENOSPC, "Shape inference wrote an incomplete model")
                    if inference_dir != parent:
                        raise DecodeError("Shape inference wrote an incomplete model")
                    inference_dir = None
                    continue
            assert candidate_model is not None
            onnx_model = candidate_model
            inference_dir = parent
            needs_copy = intermediate_dir is not None or inferred_changed
            break
    onnx.external_data_helper.load_external_data_for_model(onnx_model, source_dir)

    if not use_external_data_format:
        try:
            model_size = onnx_model.ByteSize()
        except Exception as e:
            logger.warning(
                "Failed to compute model size with ByteSize (%s). Saving tensors as external data.",
                e,
            )
            use_external_data_format = True
        else:
            if model_size <= 0 or model_size >= onnx.checker.MAXIMUM_PROTOBUF:
                use_external_data_format = True
                logger.debug(
                    "Model is too large to save as a single file but 'use_external_data_format'"
                    " is False. Saving tensors as external data, regardless."
                )

    # If inputs are dynamic and override shapes are given, set them as static
    dynamic_inputs = get_dynamic_graph_inputs(onnx_model)
    shapes_overridden = False
    if len(dynamic_inputs) > 0:
        input_names = [inp.name for inp in dynamic_inputs]
        logger.info(f"Model has dynamic inputs: {input_names}")

        if override_shapes:
            override_shapes_arr = parse_shapes_spec(override_shapes)
            for graph_input in onnx_model.graph.input:
                if (
                    graph_input.name not in input_names
                    or graph_input.name not in override_shapes_arr
                ):
                    continue
                inp_shapes = override_shapes_arr[graph_input.name]
                logger.info(f"Setting '{graph_input.name}' shape to {inp_shapes}")
                for idx, (d, s) in enumerate(
                    zip(graph_input.type.tensor_type.shape.dim, inp_shapes)
                ):
                    if not d.dim_value:
                        graph_input.type.tensor_type.shape.dim[idx].dim_value = s
                        shapes_overridden = True

    # GraphSurgeon treats an initializer-backed input as a constant and drops its
    # ValueInfo. Restore those inputs after export so callers can still override
    # the initializer at runtime, preserving the original input order.
    original_input_order = [graph_input.name for graph_input in onnx_model.graph.input]
    input_names_set = set(original_input_order)
    input_defaults = {
        tensor.name: tensor
        for tensor in onnx_model.graph.initializer
        if tensor.name in input_names_set
    }
    runtime_input_info = {
        graph_input.name: copy.deepcopy(graph_input)
        for graph_input in onnx_model.graph.input
        if graph_input.name in input_defaults
    }

    if TRT_PYTHON_AVAILABLE and platform.system() != "Windows":
        # Check if there's a custom TensorRT op in the ONNX model. If so, make it ORT compatible by adding
        # `trt.plugins to the ONNX graph.
        try:
            if shapes_overridden or inferred_changed:
                custom_layers, all_tensor_info = get_custom_layers(
                    onnx_model,
                    trt_plugins,
                    temporary_dir=inference_dir,
                    allow_system_temp_fallback=intermediate_dir is None,
                )
            else:
                custom_layers, all_tensor_info = get_custom_layers(onnx_path, trt_plugins)
        except _TensorRTUnavailableError as e:
            if not allow_cpu_fallback or trt_plugins is not None:
                raise
            _ensure_standard_onnx_ops(onnx_model, e)
            trt_unavailable = True
            logger.warning("%s Continuing with standard ONNX operators.", e)
            custom_layers, all_tensor_info = [], {}
        has_custom_op = bool(custom_layers)

        if has_custom_op:
            logger.debug(f"Found custom layers: {custom_layers}")
            custom_ops = {
                node.op_type for node in onnx_model.graph.node if node.name in custom_layers
            }

            # Set TensorRT plugin domain info in the graph for ORT compatibility
            onnx_model = set_trt_plugin_domain(onnx_model, custom_ops)

            # Infer types and shapes in the graph for ORT compatibility
            onnx_model = infer_types_shapes_tensorrt(onnx_model, trt_plugins or [], all_tensor_info)

    # Ensure nodes are topologically sorted
    graph = gs.import_onnx(onnx_model)
    graph.toposort()
    onnx_model = export_onnx(graph)
    if runtime_input_info:
        # An unused input may lose its initializer too. Without that value the
        # exported model would require a feed that was previously optional.
        exported_names = {tensor.name for tensor in onnx_model.graph.initializer}
        for name, tensor in input_defaults.items():
            if name not in exported_names:
                # Avoid serializing a potentially multi-gigabyte default.
                onnx_model.graph.initializer.add().CopyFrom(tensor)
        input_defaults.clear()
        exported_inputs = {graph_input.name: graph_input for graph_input in onnx_model.graph.input}
        ordered_inputs = []
        for name in original_input_order:
            graph_input = exported_inputs.pop(name, None)
            if graph_input is None:
                graph_input = runtime_input_info.get(name)
            if graph_input is not None:
                ordered_inputs.append(graph_input)
        ordered_inputs.extend(exported_inputs.values())
        del onnx_model.graph.input[:]
        onnx_model.graph.input.extend(ordered_inputs)

    # Save only after TensorRT has supplied any missing type and shape metadata.
    suffix = "_static" if shapes_overridden else ""
    if onnx_model.ir_version > MAX_IR_VERSION:
        onnx_model.ir_version = MAX_IR_VERSION
        suffix += f"_ir{MAX_IR_VERSION}"

    loaded_path = onnx_path
    generated: list[str] = []
    private_dir = None
    try:
        if suffix or needs_copy or has_custom_op:
            if intermediate_dir is None:
                # A standalone caller needs the returned model after this call.
                # Isolate the whole set, including any late-created weight file.
                try:
                    private_dir = tempfile.mkdtemp(prefix="modelopt_model_", dir=inference_dir)
                except OSError:
                    if inference_dir == tempfile.gettempdir():
                        raise
                    private_dir = tempfile.mkdtemp(prefix="modelopt_model_")
                intermediate_dir = private_dir
            stem = os.path.splitext(os.path.basename(onnx_path))[0]
            while True:
                try:
                    loaded_path = save_intermediate_onnx(
                        onnx_model,
                        os.path.join(intermediate_dir, f"{stem}{suffix or '_inferred'}.onnx"),
                        use_external_data_format,
                        generated,
                    )
                    break
                except OSError as exc:
                    # Only the standalone loader owns this directory. Quantize
                    # retries its entire preprocessing step on alternate storage.
                    if (
                        private_dir is None
                        or exc.errno not in _STORAGE_FULL
                        or os.path.realpath(os.path.dirname(private_dir))
                        == os.path.realpath(tempfile.gettempdir())
                    ):
                        raise
                    with contextlib.suppress(OSError):
                        os.rmdir(private_dir)
                    private_dir = tempfile.mkdtemp(prefix="modelopt_model_")
                    intermediate_dir = private_dir
        onnx.checker.check_model(loaded_path if use_external_data_format else onnx_model)
    except BaseException:
        for path in generated:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Could not remove temporary model file %s: %s", path, exc)
        if private_dir is not None:
            with contextlib.suppress(OSError):
                os.rmdir(private_dir)
        raise
    if intermediate_generated_files is not None:
        intermediate_generated_files.extend(generated)

    return (
        onnx_model,
        has_custom_op,
        custom_ops,
        loaded_path,
        use_external_data_format,
        trt_unavailable,
    )


def load_onnx_model(
    onnx_path: str,
    trt_plugins: list[str] | None = None,
    override_shapes: str | None = None,
    use_external_data_format: bool = False,
    intermediate_generated_files: list[str] | None = None,
) -> tuple[onnx.ModelProto, bool, list[str], str, bool]:
    """Load ONNX model. If 'tensorrt' is installed, check if the model has custom ops and ensure it's supported by ORT.

    Args:
        onnx_path: Path to the input ONNX model.
        trt_plugins: List with paths to custom TensorRT plugins.
        override_shapes: Override model input shapes with static shapes.
        use_external_data_format: If True, separate data path will be used to store the weights of the quantized model.
        intermediate_generated_files: List of paths of intermediate ONNX files, generated during quantization.

    Returns:
        Loaded ONNX model supported by ORT.
        Boolean indicating whether the model has custom ops or not.
        List of custom ops in the ONNX model.
        Model path including inferred shapes. If the path differs from the input,
        the caller owns the generated directory and any weights in it.
        Boolean indicating whether we should use external data format for the intermediate and quantized models.
    """
    onnx_model, has_custom_op, custom_ops, loaded_path, use_external_data_format, _ = (
        _load_onnx_model(
            onnx_path,
            trt_plugins,
            override_shapes,
            use_external_data_format,
            intermediate_generated_files,
        )
    )
    return onnx_model, has_custom_op, custom_ops, loaded_path, use_external_data_format


def interpret_trt_plugins_precision_flag(
    onnx_model: onnx.ModelProto,
    trt_plugins_precision: list[str],
    quantize_mode: str = "int8",
) -> tuple[dict, dict]:
    """Convert custom ops precision flag to dictionaries with custom op and I/O indices to be cast/quantized.

    Args:
        onnx_model: ONNX model to detect with nodes need to be cast/quantized.
        trt_plugins_precision: List indicating the precision for each custom op.
        quantize_mode: String indicating the quantization mode.

    Returns:
        Dictionary with custom ops to cast containing the I/O indices to cast.
        Dictionary with custom ops to quantize containing the I/O indices to quantize.
    """
    # If custom op precisions are given, check if they're supported (fp32, fp16, int8, fp8)
    custom_ops_to_cast = {}
    custom_ops_to_quantize = {}
    supported_precisions = ["fp32", "fp16", "int8", "fp8"]
    logger.debug("Processing custom op precisions")

    graph = gs.import_onnx(onnx_model)

    for trt_plugin_precision in trt_plugins_precision:
        assert trt_plugin_precision.count(":") in [1, 2], (
            "Plugin precision is incorrectly formatted."
            " Please check that it's in the format <op_type>:<precision> or"
            " <op_type>:[<inp1_precision>,<inp2_precision>,...]:[<out1_precision>,<out2_precision>,...]."
        )
        # Split only on the first ":" to get 'op_type'
        op_type, precision = trt_plugin_precision.split(":", 1)
        custom_op_nodes = [node for node in graph.nodes if node.op == op_type]
        if not custom_op_nodes:
            logger.warning(f"No nodes of type {op_type} were found. Skipping.")
            continue
        num_inps = max([len(node.inputs) for node in custom_op_nodes])
        num_outs = max([len(node.outputs) for node in custom_op_nodes])

        # Now split the remainder of the string to get the I/O precisions
        if trt_plugin_precision.count(":") == 1:
            if precision not in supported_precisions:
                logger.warning(f"Precision {precision} is not supported. Skipping.")
            if precision in ["fp16", "fp32"]:
                custom_ops_to_cast[precision] = {
                    op_type: {
                        "inp": list(range(num_inps)),
                        "out": list(range(num_outs)),
                    }
                }
            if precision in ["int8", "fp8"]:
                if precision != quantize_mode:
                    precision = quantize_mode
                    logger.warning(
                        f"Requested custom op precision ({precision}) is different than quantize mode: "
                        f"{quantize_mode}. Mixed {precision}+{quantize_mode} precision is not yet supported. "
                        f"Setting the custom op precision to be the same as quantize mode."
                    )
                custom_ops_to_quantize[op_type] = {
                    "inp": list(range(num_inps)),
                    "out": list(range(num_outs)),
                }
        else:
            inp_precision, out_precision = precision.split(":")
            inp_precision = inp_precision.strip("[]").split(",")
            out_precision = out_precision.strip("[]").split(",")
            if not all(p in supported_precisions for p in inp_precision + out_precision):
                logger.warning(
                    f"One or more precisions in {inp_precision + out_precision} are not supported. Skipping those."
                )
            assert len(inp_precision) == num_inps, (
                f"Number of inputs doesn't match expectation: {len(inp_precision)} vs {num_inps}."
            )
            assert len(out_precision) == num_outs, (
                f"Number of outputs doesn't match expectation: {len(out_precision)} vs {num_outs}."
            )

            if any(
                p in ["int8", "fp8"] and p != quantize_mode for p in inp_precision + out_precision
            ):
                logger.warning(
                    f"Requested custom op precision ('inp': {inp_precision}, 'out': {out_precision}) is different "
                    f"than quantize mode: {quantize_mode}. Such mixed precision is not yet supported. "
                    f"Setting the custom op precision to be the same as quantize mode."
                )

            # Will cast the inputs to FP16/FP32 and the outputs back to FP32
            for precision in ["fp16", "fp32"]:
                inp_precision_cast = [i for i, p in enumerate(inp_precision) if p == precision]
                out_precision_cast = [i for i, p in enumerate(out_precision) if p == precision]
                if inp_precision_cast:
                    custom_ops_to_cast[precision] = {
                        op_type: {"inp": inp_precision_cast, "out": out_precision_cast}
                    }

            # Will add Q/DQ nodes in the requested I/O indices
            inp_precision_quant = [i for i, p in enumerate(inp_precision) if p in ["int8", "fp8"]]
            out_precision_quant = [i for i, p in enumerate(out_precision) if p in ["int8", "fp8"]]
            if inp_precision_quant or out_precision_quant:
                custom_ops_to_quantize[op_type] = {
                    "inp": inp_precision_quant,
                    "out": out_precision_quant,
                }

    return custom_ops_to_cast, custom_ops_to_quantize
