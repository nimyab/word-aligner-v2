from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class AlignRequest(_message.Message):
    __slots__ = ("source_text", "target_text")
    SOURCE_TEXT_FIELD_NUMBER: _ClassVar[int]
    TARGET_TEXT_FIELD_NUMBER: _ClassVar[int]
    source_text: str
    target_text: str
    def __init__(self, source_text: _Optional[str] = ..., target_text: _Optional[str] = ...) -> None: ...

class AlignmentResult(_message.Message):
    __slots__ = ("src_word", "target_word", "src_start", "src_end", "target_start", "target_end")
    SRC_WORD_FIELD_NUMBER: _ClassVar[int]
    TARGET_WORD_FIELD_NUMBER: _ClassVar[int]
    SRC_START_FIELD_NUMBER: _ClassVar[int]
    SRC_END_FIELD_NUMBER: _ClassVar[int]
    TARGET_START_FIELD_NUMBER: _ClassVar[int]
    TARGET_END_FIELD_NUMBER: _ClassVar[int]
    src_word: str
    target_word: str
    src_start: int
    src_end: int
    target_start: int
    target_end: int
    def __init__(self, src_word: _Optional[str] = ..., target_word: _Optional[str] = ..., src_start: _Optional[int] = ..., src_end: _Optional[int] = ..., target_start: _Optional[int] = ..., target_end: _Optional[int] = ...) -> None: ...

class AlignResponse(_message.Message):
    __slots__ = ("alignments",)
    ALIGNMENTS_FIELD_NUMBER: _ClassVar[int]
    alignments: _containers.RepeatedCompositeFieldContainer[AlignmentResult]
    def __init__(self, alignments: _Optional[_Iterable[_Union[AlignmentResult, _Mapping]]] = ...) -> None: ...
