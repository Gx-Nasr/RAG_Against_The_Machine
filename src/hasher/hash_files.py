import hashlib

def hash_files(files: list[str], chunk_size: int = 2000) -> dict[str, str]:
    hash_dict = {}
    for file_name in files:
        sha256 = hashlib.sha256()
        with open(file_name, "r") as f:
            content = f.read()
        c_len = len(content)
        for i in range(0, c_len, chunk_size):
            chunk = content[i:i+chunk_size]
            sha256.update(chunk.encode())
        hash_dict[file_name] = sha256.hexdigest()
    return hash_dict