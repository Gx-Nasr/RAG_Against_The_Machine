from typing import Any, Dict, List, Tuple


class RecursivePythonSplitter:
    """Split Python source code recursively using predefined separators."""

    def __init__(self, chunk_size: int) -> None:
        """Initialize the chunk size and separator configuration."""
        self.chunk_size: int = chunk_size
        self.old_sep: str = ""
        self.separatos: List[str] = [
            "\nclass ",
            "\ndef ",
            "\n\tdef ",
            "\n\n",
            "\n",
            " ",
        ]

    def _seperator_spliter(
        self,
        s: str,
        sep: str,
    ) -> Tuple[str, int]:
        """Split a string using a separator and return content and length."""
        is_end_with_sep: bool = s.endswith(sep)
        list_of_str: List[str] = s.split(sep)
        n: int
        res: str

        if is_end_with_sep:
            res = sep.join(list_of_str)
            n = len(s)
        else:
            last: str = list_of_str.pop(-1)
            n = len(s) - len(last)
            res = sep.join(list_of_str)
            res = self.old_sep + res

        return res, n

    def code_spliter(self, code: str) -> List[Dict[str, Any]]:
        """Split Python code into chunks with their source indexes."""
        chunks: List[Dict[str, Any]] = []
        i: int = 0
        code_len: int = len(code)

        while i < code_len:
            s: str = code[i:i + self.chunk_size]

            found_sep: bool = False
            for sep in self.separatos:
                if sep in s:
                    res, n = self._seperator_spliter(s, sep)
                    chunk: Dict[str, Any] = {
                        "content": res,
                        "start_index": i,
                        "end_index": i + n,
                    }
                    i += n
                    chunks.append(chunk)
                    found_sep = True
                    self.old_sep = sep
                    break

            if not found_sep:
                chunk_len: int = len(s)
                chunk = {
                    "content": s,
                    "start_index": i,
                    "end_index": i + chunk_len,
                }
                i += chunk_len
                chunks.append(chunk)

        return chunks
