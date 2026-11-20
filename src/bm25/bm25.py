import math
import re
import json
from pathlib import Path
from typing import List
from stopwods import STOPWORDS_EN, STOPWORDS_EN_PLUS

TF_FILE_NAME = "term_frequency.json"
DF_FILE_NAME = "document_frequency.json"
IDF_FILE_NAME = "inverse_document_frequency.json"
VOCAB_FILE_NAME = "vocab.json"
DOCS_LEN_FILE_NAME = "docs_len.json"


class BM25:
    def __init__(self, corpus=None):

        self.corpus: List[str] = corpus

        self.doc_lengths: dict = {}
        self.avgdl: float = self._get_avgdl()


        self.vocab: dict = {}
        self.TF: dict = {}
        self.DF: dict = {}
        self.IDF: dict = {}


    def _get_avgdl(self):
        number_of_all_terms = 0

        for i, chunk in enumerate(self.corpus):
            terms = re.findall(r"\w+", chunk.lower())

            terms = [term for term in terms
                     if term not in STOPWORDS_EN
                     and term not in STOPWORDS_EN_PLUS ]

            terms_len = len(terms)
            self.doc_lengths[i] = terms_len

            number_of_all_terms += terms_len

        avgdl = number_of_all_terms / len(self.corpus)
        self.doc_lengths["avgdl"] = avgdl

        return avgdl

    @staticmethod
    def _IDF_formula(N: int, nqi: int):
        N = float(N - nqi + 0.5)
        nqi += 0.5
        res = (N / nqi) + 1

        return math.log(res)


    def _creat_vocab(self):
        index = 0

        for chunk in self.corpus:
            chunk = re.findall(r"\w+", chunk.lower())

            for word in chunk:

                if word in STOPWORDS_EN or word in STOPWORDS_EN_PLUS:
                    continue
                if word not in self.vocab:
                    self.vocab[word] = index
                    index += 1


    def _term_frequency(self):

        for index, chunk in enumerate(self.corpus):
            chunk = re.findall(r"\w+", chunk.lower())
            self.TF[index] = {}

            for word in chunk:
                if word in STOPWORDS_EN or word in STOPWORDS_EN_PLUS:
                    continue

                word_id = self.vocab[word]
                if word_id not in self.TF[index]:
                    self.TF[index][word_id] = 1
                else:
                    self.TF[index][word_id] += 1

    def _document_frequency(self):
        self.DF = {val: 0 for val in self.vocab.values()}

        for chunk in self.TF.values():
            for id in chunk.keys():
                self.DF[id] += 1


    def _inverse_document_frequency(self):
        chunks_len = len(self.corpus)

        for id in self.vocab.values():
            self.IDF[id] = self._IDF_formula(
                N=chunks_len,
                nqi=self.DF[id]
            )

    def index(self, output_path: str):
        self._creat_vocab()
        self._term_frequency()
        self._document_frequency()
        self._inverse_document_frequency()

        path = Path(output_path)
        path.mkdir(parents=True, exist_ok=True)

        with open(path / TF_FILE_NAME, "w") as f:
            json.dump(self.TF, f, indent=1)

        with open(path / DF_FILE_NAME, "w") as f:
            json.dump(self.DF, f, indent=1)

        with open(path / IDF_FILE_NAME, "w") as f:
            json.dump(self.IDF, f, indent=1)

        with open(path / VOCAB_FILE_NAME, "w") as f:
            json.dump(self.vocab, f, indent=1)

        with open(path / DOCS_LEN_FILE_NAME, "w") as f:
            json.dump(self.doc_lengths, f, indent=1)


    def load(self, loading_path):
        path = Path(loading_path)

        if not path.exists():
            raise FileNotFoundError("Proccessed files not found")

        with open(path / TF_FILE_NAME, "r") as f:
            self.TF = json.load(f)

        with open(path / DF_FILE_NAME, "r") as f:
            self.DF = json.load(f)

        with open(path / IDF_FILE_NAME, "r") as f:
            self.IDF = json.load(f)

        with open(path / VOCAB_FILE_NAME, "r") as f:
            self.vocab = json.load(f)

        with open(path / DOCS_LEN_FILE_NAME, "r") as f:
            self.doc_lengths = json.load(f)

        print(self.TF)
        print(self.DF)
        print(self.IDF)
        print(self.vocab)
        print(self.doc_lengths)


