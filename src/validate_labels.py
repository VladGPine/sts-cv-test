from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError
from pydantic_core.core_schema import ValidationInfo


Coord = Field(ge=0.0, le=1.0, allow_inf_nan=False)
BOUNDS_GAP = 1e-6


class YoloBox(BaseModel):
    model_config = ConfigDict(frozen=True)

    class_id: int = Field(ge=0)
    x: float = Coord
    y: float = Coord
    w: float = Coord
    h: float = Coord

    @field_validator('class_id')
    @classmethod
    def check_class_known(cls, value: int, info: ValidationInfo) -> int:
        if not info.context or 'n_classes' not in info.context:
            raise ValueError('n_classes key not found')

        n_classes = info.context['n_classes']

        if value >= n_classes:
            raise PydanticCustomError(
                'unknown_class',
                'class_id {class_id} is not in classes.txt',
                {'class_id': value},
            )

        return value

    @model_validator(mode='after')
    def check_box_geometry(self) -> 'YoloBox':
        left = self.x - self.w / 2
        right = self.x + self.w / 2
        top = self.y - self.h / 2
        bottom = self.y + self.h / 2

        if self.w == 0 or self.h == 0:
            raise PydanticCustomError(
                'size_error',
                '0-size box'
            )

        if left < -BOUNDS_GAP or top < -BOUNDS_GAP or right > 1 + BOUNDS_GAP or bottom > 1 + BOUNDS_GAP:
            raise PydanticCustomError(
                'outside_of_image',
                'a border is outside of image'
            )

        return self
