"""Inspect the exported FlatBuffers without running or benchmarking them."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tensorflow.lite.python import schema_py_generated as schema


def enum_names(enum):
    return {v: k for k, v in vars(enum).items() if isinstance(v, int)}


def inspect(path):
    data = path.read_bytes()
    model = schema.Model.GetRootAsModel(data, 0)
    types = enum_names(schema.TensorType)
    ops = enum_names(schema.BuiltinOperator)
    counts, tensor_types = Counter(), Counter()
    for g in range(model.SubgraphsLength()):
        graph = model.Subgraphs(g)
        for i in range(graph.TensorsLength()):
            tensor_types[types[graph.Tensors(i).Type()]] += 1
        for i in range(graph.OperatorsLength()):
            op = graph.Operators(i)
            opcode = model.OperatorCodes(op.OpcodeIndex())
            code = max(opcode.BuiltinCode(), opcode.DeprecatedBuiltinCode())
            counts[ops[code]] += 1
    graph = model.Subgraphs(0)
    sides = {}
    for name, idx in [('input', graph.Inputs(0)), ('output', graph.Outputs(0))]:
        t = graph.Tensors(idx)
        q = t.Quantization()
        sides[name] = {'dtype': types[t.Type()], 'scale': q.Scale(0), 'zero_point': q.ZeroPoint(0)}
    ok = all(s['dtype'] == 'INT8' and s['scale'] > 0 for s in sides.values())
    ok &= set(tensor_types).issubset({'INT8', 'INT16', 'INT32', 'INT64', 'UINT8', 'BOOL'})
    ok &= 'CUSTOM' not in counts
    return dict(file=path.name, sha256=hashlib.sha256(data).hexdigest(), **sides,
                tensor_types=dict(tensor_types), operators=dict(counts), integer_graph=bool(ok))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    results = [inspect(args.bundle / 'models' / (m + '_full_int8.tflite')) for m in ('fast', 'enet')]
    args.output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    if not all(row['integer_graph'] for row in results):
        raise SystemExit('Integer graph check failed; inspect audit before reporting results.')
