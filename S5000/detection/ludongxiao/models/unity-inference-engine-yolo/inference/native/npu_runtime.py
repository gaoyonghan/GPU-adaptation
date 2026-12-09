"""Open an ONNX session on Ascend device musa:0."""


def open_session(weight):
    import onnxruntime as ort

    if "CANNExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("onnxruntime-cann did not expose CANNExecutionProvider.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(str(weight), sess_options=options, providers=[
        ("CANNExecutionProvider", {"device_id": 0, "precision_mode": "must_keep_origin_dtype"}),
    ])
    session.disable_fallback()
    if session.get_providers()[0] != "CANNExecutionProvider":
        raise RuntimeError(f"Unexpected ONNX execution providers: {session.get_providers()}")
    return session
