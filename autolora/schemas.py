"""Typed HTTP inputs. Reject ambiguous writes before touching a project."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
ClassWord = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
ImageId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,80}$")]


class NewProject(Input):
    name: Name
    trigger: str
    class_word: ClassWord = "car"  # preserve existing API clients
    preset: str | None = None


class ProjectEdit(Input):
    name: Name | None = None
    trigger: str | None = None
    class_word: ClassWord | None = None
    config: dict = Field(default_factory=dict)


class Folder(Input):
    path: str
    recursive: bool = True


class Crop(Input):
    x: float
    y: float
    w: float = Field(gt=0)
    h: float = Field(gt=0)
    aspect: str | None = None
    # Accept a crop returned by the API. Derive its target size on the server.
    tw: int | None = Field(default=None, exclude=True)
    th: int | None = Field(default=None, exclude=True)
    upscale: float | None = Field(default=None, exclude=True)


class ImageEdit(Input):
    crop: Crop | None = None
    included: bool | None = None
    caption: str | None = Field(default=None, max_length=4000)
    reviewed: bool | None = None


class BulkEdit(Input):
    ids: list[ImageId]
    action: Literal["include", "exclude", "auto_include", "review", "delete"]


class ObjectMatches(Input):
    cluster: int | None = None
    covers: list[ImageId] | None = None
    threshold: float | None = None


class ObjectScan(Input):
    all: bool = False


class Selection(Input):
    ids: list[ImageId] | None = None


class Frames(Selection):
    reset: bool = False


class Captions(Input):
    ids: list[ImageId] | None = Field(default=None, min_length=1)
    scope: Literal["missing", "all"] = "missing"
    preview: bool = False
    extra: str = Field(default="", max_length=1000)


class Replace(Input):
    find: str = Field(min_length=1)
    replace: str


class Handoff(Input):
    start: bool = False


class Download(Input):
    id: str


class Sidecars(Input):
    captions: dict[ImageId, Annotated[str, StringConstraints(min_length=1, max_length=4000)]] = Field(
        min_length=1, max_length=5000,
    )
