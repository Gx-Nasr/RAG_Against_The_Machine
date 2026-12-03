import hashlib
from typing import Dict, List, Any


def hash_files(
    files: List[str],
    chunk_size: int,
) -> Dict[str, str]:
    """Generate a SHA-256 hash for each file."""
    hash_dict: Dict[str, str] = {}

    for file_name in files:
        sha256: Any = hashlib.sha256()

        with open(file_name, "r") as f:
            content: str = f.read()

        c_len: int = len(content)

        for i in range(0, c_len, chunk_size):
            chunk: str = content[i:i + chunk_size] + str(chunk_size)
            sha256.update(chunk.encode())

        hash_dict[file_name] = sha256.hexdigest()

    return hash_dict


def hash_query(Q: str, k: int) -> str:
    """Generate a SHA-256 hash for a query and its top-k value."""
    s: str = Q + "k=" + str(k)
    s = hashlib.sha256(s.encode()).hexdigest()
    return s
