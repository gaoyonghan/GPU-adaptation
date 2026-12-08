"""Execute the Unity YOLOv8n FP16 OM through AscendCL on device 0."""
from contextlib import ExitStack, contextmanager
import time

import numpy as np


@contextmanager
def open_model(path):
    import acl

    def check(code):
        if code != 0:
            raise RuntimeError(f"AscendCL error {code}: {acl.get_recent_err_msg()}")

    def value(result):
        resource, code = result
        check(code)
        return resource

    with ExitStack() as cleanup:
        check(acl.init())
        cleanup.callback(check_call, check, acl.finalize)
        check(acl.rt.set_device(0))
        cleanup.callback(check_call, check, acl.rt.reset_device, 0)
        model_id = value(acl.mdl.load_from_file(str(path)))
        cleanup.callback(check_call, check, acl.mdl.unload, model_id)
        desc = acl.mdl.create_desc()
        if desc is None:
            raise RuntimeError("AscendCL could not create a model descriptor")
        cleanup.callback(check_call, check, acl.mdl.destroy_desc, desc)
        check(acl.mdl.get_desc(desc, model_id))
        input_shape, output_shape = (1, 3, 640, 640), (1, 84, 8400)
        output = np.empty(output_shape, dtype=np.float16)
        input_size = int(np.prod(input_shape)) * output.itemsize
        if (
            acl.mdl.get_num_inputs(desc) != 1
            or acl.mdl.get_num_outputs(desc) != 1
            or acl.mdl.get_input_data_type(desc, 0) != 1  # ACL_FLOAT16
            or acl.mdl.get_output_data_type(desc, 0) != 1
            or tuple(value(acl.mdl.get_input_dims(desc, 0))["dims"]) != input_shape
            or tuple(value(acl.mdl.get_output_dims(desc, 0))["dims"]) != output_shape
            or acl.mdl.get_input_size_by_index(desc, 0) != input_size
            or acl.mdl.get_output_size_by_index(desc, 0) != output.nbytes
        ):
            raise RuntimeError("Unexpected Unity OM input or output contract")

        def allocate(size):
            ptr = value(acl.rt.malloc(size, 0))
            cleanup.callback(check_call, check, acl.rt.free, ptr)
            buffer = acl.create_data_buffer(ptr, size)
            if buffer is None:
                raise RuntimeError("AscendCL could not create a data buffer")
            cleanup.callback(check_call, check, acl.destroy_data_buffer, buffer)
            dataset = acl.mdl.create_dataset()
            if dataset is None:
                raise RuntimeError("AscendCL could not create a dataset")
            cleanup.callback(check_call, check, acl.mdl.destroy_dataset, dataset)
            value(acl.mdl.add_dataset_buffer(dataset, buffer))
            return ptr, dataset

        device_input, inputs = allocate(input_size)
        device_output, outputs = allocate(output.nbytes)

        def infer(image):
            if image.shape != input_shape or image.dtype != np.float16 or not image.flags.c_contiguous:
                raise ValueError(f"Unexpected Unity model input: {image.shape} {image.dtype}")
            check(acl.rt.memcpy(device_input, input_size, image.ctypes.data, image.nbytes, 1))
            start = time.perf_counter()
            check(acl.mdl.execute(model_id, inputs, outputs))
            seconds = time.perf_counter() - start
            check(acl.rt.memcpy(output.ctypes.data, output.nbytes, device_output, output.nbytes, 2))
            return output, seconds

        yield infer


def check_call(check, operation, *args):
    check(operation(*args))
