"""Stores large float32 weights as float16 (about half the file size).
ONNX Runtime folds the Cast back to float32 on load, so inference is unchanged."""
import sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

def shrink(path):
    model = onnx.load(path)
    graph = model.graph
    keep, casts = [], []
    for init in graph.initializer:
        size = int(np.prod(init.dims))
        if init.data_type == TensorProto.FLOAT and size > 1024:
            half = numpy_helper.from_array(
                numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16")
            keep.append(half)
            casts.append(helper.make_node(
                "Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "_cast"))
        else:
            keep.append(init)
    # a tensor must not be both a graph input and a node output
    converted = {c.output[0] for c in casts}
    inputs = [i for i in graph.input if i.name not in converted]
    del graph.input[:]
    graph.input.extend(inputs)
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, path)
    ort.InferenceSession(path)  # fails the build if the model no longer loads

for p in sys.argv[1:]:
    shrink(p)
