from sentence_transformers import SentenceTransformer
import numpy as np
import re
from word_aligner_pb2 import AlignmentResult


class Aligner:
    def __init__(self):
        print('Loading model...')
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        print('Model loaded.')

    @staticmethod
    def _tokenize(text):
        """Простая токенизация по пробелам"""
        return [
            (m.group(), m.start(), m.end())
            for m in re.finditer(r'\S+', text)
        ]

    def align(self, src_text, target_text, threshold=0.4) -> list[AlignmentResult]:
        """Выравнивание текстов: для каждого source слова находит ровно один лучший target

        Гарантия: каждое source слово имеет ровно 1 target (наилучшее совпадение)
        """
        src_text_tokenize = self._tokenize(src_text)
        src_text_split = [word for word, _, _ in src_text_tokenize]
        target_text_tokenize = self._tokenize(target_text)
        target_text_split = [word for word, _, _ in target_text_tokenize]

        if len(src_text_split) == 0 or len(target_text_split) == 0:
            raise ValueError("Source or target text is empty")

        # Получаем эмбеддинги для каждого слова
        src_embeddings = self.model.encode(src_text_split)
        tgt_embeddings = self.model.encode(target_text_split)

        # Вычисляем матрицу схожести более эффективно
        similarity_matrix = self._compute_similarity_matrix(
            src_embeddings, tgt_embeddings,
            src_text_split, target_text_split
        )

        # Для каждого source находим ровно один лучший target
        alignments = self._bidirectional_filter(None, similarity_matrix, threshold)

        method_alignments: list[AlignmentResult] = []
        for src_idx, tgt_idx in alignments:
            method_alignments.append(
                AlignmentResult(
                    src_word=src_text_tokenize[src_idx][0],
                    target_word=target_text_tokenize[tgt_idx][0],
                    src_start=src_text_tokenize[src_idx][1],
                    src_end=src_text_tokenize[src_idx][2],
                    target_start=target_text_tokenize[tgt_idx][1],
                    target_end=target_text_tokenize[tgt_idx][2],
                )
            )

        return method_alignments

    @staticmethod
    def _compute_similarity_matrix(src_embeddings, tgt_embeddings, src_words, tgt_words):
        """Вычисляет матрицу схожести с учетом позиции и длины слов

        Сложность: O(n·m·d) где d - размерность эмбеддингов (384)
        Память: O(n·m) для хранения матрицы схожести
        """
        n_src = len(src_embeddings)
        n_tgt = len(tgt_embeddings)

        # Косинусное сходство через матричные операции (быстрее)
        src_norm = src_embeddings / np.linalg.norm(src_embeddings, axis=1, keepdims=True)
        tgt_norm = tgt_embeddings / np.linalg.norm(tgt_embeddings, axis=1, keepdims=True)
        semantic_sim = np.dot(src_norm, tgt_norm.T)

        # Позиционный бонус
        src_positions = np.arange(n_src) / n_src
        tgt_positions = np.arange(n_tgt) / n_tgt
        position_matrix = 1 - np.abs(src_positions[:, np.newaxis] - tgt_positions[np.newaxis, :])

        # Штраф за разницу в длине слов
        src_lengths = np.array([len(w) for w in src_words])
        tgt_lengths = np.array([len(w) for w in tgt_words])
        length_diff = np.abs(src_lengths[:, np.newaxis] - tgt_lengths[np.newaxis, :])
        max_length = np.maximum(src_lengths[:, np.newaxis], tgt_lengths[np.newaxis, :])
        length_penalty = 1 - (length_diff / (max_length + 1))

        # Комбинированный скор
        similarity = (0.7 * semantic_sim +
                      0.2 * position_matrix +
                      0.1 * length_penalty)

        return similarity

    @staticmethod
    def _bidirectional_filter(alignments, similarity_matrix, threshold):
        """Для каждого source находит ровно один лучший target

        Сложность: O(n·m) через векторизованные операции NumPy
        Гарантия: каждый source имеет ровно 1 target
        """
        n_src = similarity_matrix.shape[0]

        # Находим лучший target для каждого source (векторизовано)
        best_tgt = np.argmax(similarity_matrix, axis=1)  # O(n·m) но быстро

        # Создаем список выравниваний: каждый source получает ровно один лучший target
        return [(src_idx, int(best_tgt[src_idx])) for src_idx in range(n_src)]
