def pytest_ignore_collect(collection_path):
    ignored = ("pb2", "main.py", "pybind11", "external")
    if any(pattern in str(collection_path) for pattern in ignored):
        return True
    return None
