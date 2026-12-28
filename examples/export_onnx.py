"""Convert trusted JSON linear classifier into ONNX; optional runtime parity check."""
import json
import numpy as np
import onnx
from onnx import helper,TensorProto,numpy_helper
import onnxruntime as ort
m=json.load(open("models/shape-v1.json"))
mean=np.array(m["mean"],np.float32);scale=np.array(m["scale"],np.float32)
w=np.asarray(m["coef"],np.float32).T;b=np.asarray(m["bias"],np.float32)
graph=helper.make_graph([helper.make_node("Sub",["x","mean"],["center"]),helper.make_node("Div",["center","scale"],["norm"]),helper.make_node("MatMul",["norm","w"],["z"]),helper.make_node("Add",["z","b"],["logits"]),helper.make_node("Softmax",["logits"],["prob"],axis=1)],"shape", [helper.make_tensor_value_info("x",TensorProto.FLOAT,[None,5])],[helper.make_tensor_value_info("prob",TensorProto.FLOAT,[None,len(b)])], [numpy_helper.from_array(a,n) for n,a in [("mean",mean),("scale",scale),("w",w),("b",b)]])
model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",17)]);model.ir_version=9
onnx.checker.check_model(model);onnx.save(model,"models/shape-v1.onnx")
x=np.array([[.8,.9,.7,.6,.5]],np.float32);z=((x-mean)/scale)@w+b;expected=np.exp(z-z.max(axis=1,keepdims=True));expected/=expected.sum(axis=1,keepdims=True)
got=ort.InferenceSession("models/shape-v1.onnx",providers=["CPUExecutionProvider"]).run(None,{"x":x})[0]
np.testing.assert_allclose(got,expected,rtol=1e-5,atol=1e-6);print("ONNX parity passed",got)
