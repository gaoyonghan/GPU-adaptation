import sys
import tensorflow as tf
import tf_keras
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
model=tf_keras.models.load_model(sys.argv[1],compile=False)
@tf.function(input_signature=[tf.TensorSpec([1,*model.input_shape[1:]],tf.float32,name='image')])
def predict(image):
    return model(image,training=False)
frozen=convert_variables_to_constants_v2(predict.get_concrete_function())
tf.io.write_graph(frozen.graph.as_graph_def(),sys.argv[2],'keras-pets.pb',as_text=False)
print(frozen.inputs,frozen.outputs)
