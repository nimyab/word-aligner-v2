import re
import string
from simalign import SentenceAligner as SentAligner
from word_aligner_pb2 import AlignmentResult


class WordAligner:
    def __init__(self):
        # if
        # берем выравнивания i (итеративно ищет лучшие совпадения, начиная с пересечения fwd and rev)
        # и f (в этом выравнивании содержатся совпадения для всех слов из source)
        # в r находятся выравнивания для всех слов из target, но они не нужны, поэтому используем только 'if'
        self.aligner = SentAligner(matching_methods='if')

    @staticmethod
    def _tokenize(text) -> list[tuple[str, int, int]]:
        words = [
            (m.group(), m.start(), m.end())
            for m in re.finditer(r'\S+', text)
        ]
        return words

        # пока это оставлю так, нужно проверить как это будет отображаться на фронте
        # trimmed_words: list[tuple[str, int, int]] = []
        # for original_word, start_idx, end_idx in words:
        #     trimmed_word = original_word
        #     new_start_idx = start_idx
        #     new_end_idx = end_idx
        #
        #     if trimmed_word in string.punctuation:
        #         continue
        #
        #     while trimmed_word[0] in string.punctuation:
        #         trimmed_word = trimmed_word[1:]
        #         new_start_idx += 1
        #
        #     while trimmed_word and trimmed_word[-1] in string.punctuation:
        #         trimmed_word = trimmed_word[:-1]
        #         new_end_idx -= 1
        #
        #     if trimmed_word:
        #         trimmed_words.append((trimmed_word, new_start_idx, new_end_idx))

        return trimmed_words

    def align(self, src_text, target_text) -> list[AlignmentResult]:
        src_text_tokenize = WordAligner._tokenize(src_text)
        src_text_split = [word for word, _, _ in src_text_tokenize]
        target_text_tokenize = WordAligner._tokenize(target_text)
        target_text_split = [word for word, _, _ in target_text_tokenize]

        if len(src_text_split) == 0 or len(target_text_split) == 0:
            raise ValueError("Source or target text is empty")

        alignments = self.aligner.get_word_aligns(src_text_split, target_text_split)

        method_alignments: list[AlignmentResult | None] = [None] * len(src_text_split)

        for method, pairs in alignments.items():
            print(
                f'method {method}; pairs len: {len(pairs)}; src len: {len(src_text_split)}; tgt len: {len(target_text_split)}'
            )

            for src_idx, tgt_idx in pairs:
                src_word = src_text_tokenize[src_idx]
                target_word = target_text_tokenize[tgt_idx]

                alignment_result = AlignmentResult(
                    src_word=src_word[0],
                    target_word=target_word[0],
                    src_start=src_word[1],
                    src_end=src_word[2],
                    target_start=target_word[1],
                    target_end=target_word[2],
                )

                if method == 'itermax':
                    saved_item = method_alignments[src_idx]
                    if not saved_item:
                        method_alignments[src_idx] = alignment_result
                    else:
                        saved_distance = min(
                            abs(saved_item.target_start - alignment_result.src_start),
                            abs(saved_item.target_start - alignment_result.src_end),
                            abs(saved_item.target_start - alignment_result.src_start),
                            abs(saved_item.target_end - alignment_result.src_end),
                        )
                        current_distance = min(
                            abs(alignment_result.target_start - alignment_result.src_start),
                            abs(alignment_result.target_start - alignment_result.src_end),
                            abs(alignment_result.target_start - alignment_result.src_start),
                            abs(alignment_result.target_end - alignment_result.src_end),
                        )

                        if current_distance < saved_distance:
                            method_alignments[src_idx] = alignment_result

                # нужно для дополнения выравниваний из itermax, так как этот алгоритм может пропустить некоторые слова из-за неуверенности в них,
                # но мы хотим чтобы для каждого слова из source было выравнивание и только одно
                elif method == 'fwd' and not method_alignments[src_idx]:
                    method_alignments[src_idx] = alignment_result

        return list(filter(lambda x: x, method_alignments))
