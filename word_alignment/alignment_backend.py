"""Hugging Face embedding backend for sentence and word alignment."""

from __future__ import annotations

DEFAULT_MODEL = "aneuraz/awesome-align-with-co"
DEFAULT_LAYER = 8
SENTENCE_BATCH_SIZE = 32
SENTENCE_TRANSITIONS = (
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 3),
    (3, 1),
    (2, 2),
)
MAX_SENTENCE_GROUP_SIZE = max(max(transition) for transition in SENTENCE_TRANSITIONS)


class HuggingFaceAlignmentBackend:
    """Create contextual word embeddings and align them globally on CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        layer: int = DEFAULT_LAYER,
    ) -> None:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if not self._tokenizer.is_fast:
            raise ValueError("the alignment model requires a fast tokenizer")

        config = AutoConfig.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name, config=config)
        encoder = getattr(self._model, "encoder", None)
        encoder_layers = getattr(encoder, "layer", None)
        if encoder_layers is None:
            raise ValueError("the alignment model must expose BERT-style encoder layers")
        if layer < 1 or layer > len(encoder_layers):
            raise ValueError(f"layer must be between 1 and {len(encoder_layers)}, got {layer}")

        # The word-alignment representation comes from layer 8. Layers after
        # it would only consume CPU, so physically remove them for inference.
        encoder.layer = torch.nn.ModuleList(list(encoder_layers[:layer]))
        self._model.config.num_hidden_layers = layer
        self._model.eval()
        self._model.to(torch.device("cpu"))
        self._max_tokens = int(config.max_position_embeddings)

    def _word_embeddings(self, sentences: list[list[str]]):
        torch = self._torch
        encoded = self._tokenizer(
            sentences,
            is_split_into_words=True,
            add_special_tokens=True,
            padding=True,
            return_tensors="pt",
            truncation=False,
        )
        token_count = int(encoded["input_ids"].shape[1])
        if token_count > self._max_tokens:
            raise ValueError(
                f"alignment chunk has {token_count} model tokens; maximum is {self._max_tokens}"
            )

        with torch.inference_mode():
            output = self._model(**encoded)
            hidden = output.last_hidden_state

        sentence_embeddings = []
        for batch_index, words in enumerate(sentences):
            word_ids = encoded.word_ids(batch_index=batch_index)
            pooled = []
            for word_index in range(len(words)):
                positions = [
                    token_index for token_index, owner in enumerate(word_ids) if owner == word_index
                ]
                if not positions:
                    raise ValueError(f"model tokenizer produced no tokens for word {word_index}")
                pooled.append(hidden[batch_index, positions].mean(dim=0))

            embeddings = torch.stack(pooled)
            sentence_embeddings.append(torch.nn.functional.normalize(embeddings, p=2, dim=1))
        return sentence_embeddings

    def align_words(self, source: list[str], target: list[str]) -> list[tuple[int, int]]:
        torch = self._torch
        source_embeddings, target_embeddings = self._word_embeddings([source, target])
        similarities = torch.matmul(source_embeddings, target_embeddings.T)
        best_targets = torch.argmax(similarities, dim=1).tolist()
        return list(enumerate(best_targets))

    def _sentence_embeddings(self, sentences: list[str]):
        """Mean-pool sentence representations in bounded CPU batches."""
        torch = self._torch
        all_embeddings = []
        for start in range(0, len(sentences), SENTENCE_BATCH_SIZE):
            batch = sentences[start : start + SENTENCE_BATCH_SIZE]
            encoded = self._tokenizer(
                batch,
                add_special_tokens=True,
                padding=True,
                truncation=True,
                max_length=self._max_tokens,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            special_tokens_mask = encoded.pop("special_tokens_mask")
            with torch.inference_mode():
                hidden = self._model(**encoded).last_hidden_state

            content_mask = encoded["attention_mask"].bool() & ~special_tokens_mask.bool()
            pooled = (hidden * content_mask.unsqueeze(-1)).sum(dim=1)
            pooled /= content_mask.sum(dim=1, keepdim=True).clamp_min(1)
            all_embeddings.append(torch.nn.functional.normalize(pooled, p=2, dim=1))
        return torch.cat(all_embeddings, dim=0)

    def align_sentences(
        self,
        source: list[str],
        target: list[str],
    ) -> list[tuple[int, int, int, int]]:
        """Monotonically align sentence ranges, merging up to three sentences."""
        if not source or not target:
            return []
        if len(source) == 1 and len(target) == 1:
            return [(0, 1, 0, 1)]

        source_units = [
            (start, count, " ".join(source[start : start + count]))
            for start in range(len(source))
            for count in range(1, MAX_SENTENCE_GROUP_SIZE + 1)
            if start + count <= len(source)
        ]
        target_units = [
            (start, count, " ".join(target[start : start + count]))
            for start in range(len(target))
            for count in range(1, MAX_SENTENCE_GROUP_SIZE + 1)
            if start + count <= len(target)
        ]
        all_texts = [unit[2] for unit in source_units + target_units]
        embeddings = self._sentence_embeddings(all_texts)
        source_embeddings = embeddings[: len(source_units)]
        target_embeddings = embeddings[len(source_units) :]
        similarities = self._torch.matmul(source_embeddings, target_embeddings.T)
        source_lookup = {
            (start, count): index for index, (start, count, _) in enumerate(source_units)
        }
        target_lookup = {
            (start, count): index for index, (start, count, _) in enumerate(target_units)
        }

        source_count = len(source)
        target_count = len(target)
        costs = [[float("inf")] * (target_count + 1) for _ in range(source_count + 1)]
        previous: list[list[tuple[int, int, int, int] | None]] = [
            [None] * (target_count + 1) for _ in range(source_count + 1)
        ]
        costs[0][0] = 0.0
        merge_penalty = 0.12
        skip_penalty = 0.65

        for source_end in range(source_count + 1):
            for target_end in range(target_count + 1):
                base_cost = costs[source_end][target_end]
                if base_cost == float("inf"):
                    continue

                for source_step, target_step in SENTENCE_TRANSITIONS:
                    next_source = source_end + source_step
                    next_target = target_end + target_step
                    if next_source > source_count or next_target > target_count:
                        continue
                    source_index = source_lookup[(source_end, source_step)]
                    target_index = target_lookup[(target_end, target_step)]
                    semantic_cost = 1.0 - float(similarities[source_index, target_index].item())
                    candidate = (
                        base_cost
                        + semantic_cost
                        + merge_penalty * (max(source_step, target_step) - 1)
                    )
                    if candidate < costs[next_source][next_target]:
                        costs[next_source][next_target] = candidate
                        previous[next_source][next_target] = (
                            source_end,
                            target_end,
                            source_step,
                            target_step,
                        )

                if source_end < source_count:
                    candidate = base_cost + skip_penalty
                    if candidate < costs[source_end + 1][target_end]:
                        costs[source_end + 1][target_end] = candidate
                        previous[source_end + 1][target_end] = (
                            source_end,
                            target_end,
                            1,
                            0,
                        )
                if target_end < target_count:
                    candidate = base_cost + skip_penalty
                    if candidate < costs[source_end][target_end + 1]:
                        costs[source_end][target_end + 1] = candidate
                        previous[source_end][target_end + 1] = (
                            source_end,
                            target_end,
                            0,
                            1,
                        )

        alignments = []
        source_end = source_count
        target_end = target_count
        while source_end or target_end:
            step = previous[source_end][target_end]
            if step is None:
                raise RuntimeError("could not reconstruct sentence alignment")
            previous_source, previous_target, source_step, target_step = step
            if source_step and target_step:
                alignments.append((
                    previous_source,
                    source_end,
                    previous_target,
                    target_end,
                ))
            source_end = previous_source
            target_end = previous_target

        return list(reversed(alignments))
