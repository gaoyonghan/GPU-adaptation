import tensorflow as tf, sys
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
loaded=tf.saved_model.load(sys.argv[1])
f=loaded.signatures['serving_default']
name,spec=next(iter(f.structured_input_signature[1].items()))
@tf.function(input_signature=[tf.TensorSpec([1,*spec.shape[1:]],spec.dtype,name='image')])
def predict(image): return next(iter(f(**{name:image}).values()))
g=convert_variables_to_constants_v2(predict.get_concrete_function())
print(g.inputs,g.outputs)
tf.io.write_graph(g.graph.as_graph_def(),sys.argv[2],'teeth.pb',as_text=False)
