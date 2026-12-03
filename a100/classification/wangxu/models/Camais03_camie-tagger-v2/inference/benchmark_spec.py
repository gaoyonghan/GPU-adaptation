"""Pinned upstream releases for the three S5000 classification projects."""

AGE = "dima806/fairface_age_image_detection"
V2 = "Camais03/camie-tagger-v2"
V1 = "Camais03/camie-tagger"

WEIGHTS = {
    AGE: {
        "revision": "4e02ab8057ea7fd74b1670940995c5dfda3e6ec0",
        "files": {
            "config.json": "1ce878a77395b4a6a4da291a09b2b627d7d9b31bbe3be1fb1a37ad4d63f1a7e2",
            "preprocessor_config.json": "445c77049d082004aa07593344d5e1f521f1198228bf586196f70ce7ae021414",
            "model.safetensors": "1265d8e5a8a363a615898be873c224aebc6f310654bf23b1745da0975a7b7555",
        },
    },
    V2: {
        "id": V2,
        "version": 2,
        "revision": "7d40c1b85b86ab4f607b2caf26b1b50c99db743e",
        "checkpoint": "camie-tagger-v2.safetensors",
        "metadata": "camie-tagger-v2-metadata.json",
        "source": "model_loader.py",
        "remote_paths": {"model_loader.py": "app/utils/model_loader.py"},
        "files": {
            "camie-tagger-v2.safetensors": "81b1f1caaf84afc2e91204e1d01163487b90720f797af8b64eea331bf16b3f25",
            "camie-tagger-v2-metadata.json": "de9f962eb0fd86b7e30d0af4e8c7990205200d70e955d8ecae60f87d14eae66b",
            "model_loader.py": "c6197ec5b5ca3add4fff1a80a1fe14d49a6939c071eebaca1022314abf6ed8bb",
        },
    },
    V1: {
        "id": V1,
        "version": 1,
        "revision": "9afb19b5e21e7916f599edda74eb373cac63ba24",
        "checkpoint": "model_refined.safetensors",
        "metadata": "metadata.json",
        "source": "model_code.py",
        "remote_paths": {
            "metadata.json": "model/metadata.json",
            "model_info_refined.json": "model/model_info_refined.json",
            "model_code.py": "model/model_code.py",
        },
        "files": {
            "model_refined.safetensors": "19c42c5928bba4f3ea57be01e5d865890a9ed756cec9e0db64aaae6b8be38093",
            "metadata.json": "d6460660caf8be18dee4745ec573cacaf3976be2d96e8d647f1c1f822d6db05a",
            "model_info_refined.json": "202c72fef7d3a9494c44f0c237491dba6e9d1130bea0ef9040ab2272c8676c2e",
            "model_code.py": "40cc609abab91f7a7154d816614072b484d1c5b8855e5f4c2e7d02cf33e20e61",
        },
    },
}

FAIRFACE_REV = "1b19d5ff144c0f77eed8860583d1bad21a645559"
FAIRFACE_SHA = "84872ed6677728e503cef760ae012a49a7c643144313fce2d03fe660a0ebc437"
