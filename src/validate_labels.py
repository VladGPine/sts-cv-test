from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError
from pydantic_core.core_schema import ValidationInfo

Coord = Field(ge=0.0, le=1.0, allow_inf_nan=False)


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

