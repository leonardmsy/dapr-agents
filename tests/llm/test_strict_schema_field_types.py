#
# Copyright 2026 The Dapr Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#


"""Strict JSON schemas must describe the same values that the Pydantic model accepts."""

from typing import Any, Dict, List, Optional, Set, Union

import pytest
from pydantic import BaseModel, Field

from dapr_agents.agents.orchestrators.llm.schemas import ProgressCheckOutput
from dapr_agents.llm.utils.structure import StructureHandler


class Flight(BaseModel):
    number: str
    stops: int = 0
    price: float = 0.0
    currency: str = "USD"
    refundable: bool = False
    meal: Optional[str] = None


class Person(BaseModel):
    contact: Union[str, List[str]] = Field(description="One address, or several")
    scores: Union[List[int], List[str], None] = None
    nicknames: Optional[List[str]] = Field(None, description="In upper case")


def _strict_properties(model: type[BaseModel]) -> Dict[str, Any]:
    schema = StructureHandler.enforce_strict_json_schema(model.model_json_schema())
    return schema["properties"]


@pytest.mark.parametrize(
    ("field", "json_type"),
    [
        ("stops", "integer"),
        ("price", "number"),
        ("currency", "string"),
        ("refundable", "boolean"),
    ],
)
def test_field_with_default_does_not_accept_null(field, json_type):
    field_schema = _strict_properties(Flight)[field]

    assert field_schema["type"] == json_type
    assert "anyOf" not in field_schema


def test_optional_field_still_accepts_null():
    assert _strict_properties(Flight)["meal"]["anyOf"] == [
        {"type": "string"},
        {"type": "null"},
    ]


def test_every_property_is_required_and_has_no_default():
    schema = StructureHandler.enforce_strict_json_schema(Flight.model_json_schema())

    assert schema["required"] == list(Flight.model_fields)
    assert all("default" not in prop for prop in schema["properties"].values())


@pytest.mark.parametrize(
    ("field", "default"),
    [
        ("stops", "0"),
        ("price", "0.0"),
        ("currency", '"USD"'),
        ("refundable", "false"),
    ],
)
def test_default_is_stated_in_the_description(field, default):
    assert (
        _strict_properties(Flight)[field]["description"]
        == f"Use {default} if the input does not say."
    )


def test_default_text_follows_the_description():
    class Order(BaseModel):
        city: str = Field("Zürich", description="Where to deliver")

    assert (
        _strict_properties(Order)["city"]["description"]
        == 'Where to deliver\nUse "Zürich" if the input does not say.'
    )


def test_default_that_is_not_a_scalar_is_stated_as_json():
    class Seat(BaseModel):
        row: int

    class Order(BaseModel):
        extras: List[str] = []
        seat: Seat = Seat(row=7)

    properties = _strict_properties(Order)

    assert properties["extras"]["description"] == "Use [] if the input does not say."
    assert (
        properties["seat"]["description"] == 'Use {"row": 7} if the input does not say.'
    )


def test_field_that_defaults_to_null_gets_no_default_text():
    assert "description" not in _strict_properties(Flight)["meal"]


def test_union_with_a_list_keeps_every_member():
    properties = _strict_properties(Person)

    assert properties["contact"]["anyOf"] == [
        {"type": "string"},
        {"type": "array", "items": {"type": "string"}},
    ]
    assert properties["scores"]["anyOf"] == [
        {"type": "array", "items": {"type": "integer"}},
        {"type": "array", "items": {"type": "string"}},
        {"type": "null"},
    ]


@pytest.mark.parametrize(
    ("model", "field"),
    [
        (Person, "contact"),
        (Person, "nicknames"),
        (ProgressCheckOutput, "plan_status_update"),
        (ProgressCheckOutput, "plan_restructure"),
    ],
)
def test_union_with_a_list_keeps_its_description(model, field):
    assert (
        _strict_properties(model)[field]["description"]
        == model.model_fields[field].description
    )


def test_list_of_objects_in_a_union_stays_strict():
    status_updates, null = _strict_properties(ProgressCheckOutput)[
        "plan_status_update"
    ]["anyOf"]

    assert status_updates["items"]["additionalProperties"] is False
    assert null == {"type": "null"}


def test_set_is_sent_as_a_plain_list():
    class Article(BaseModel):
        tags: Set[str]

    assert "uniqueItems" not in _strict_properties(Article)["tags"]


def test_optional_set_is_sent_as_a_plain_list():
    class Article(BaseModel):
        tags: Optional[Set[str]] = None

    assert _strict_properties(Article)["tags"]["anyOf"] == [
        {"type": "array", "items": {"type": "string"}},
        {"type": "null"},
    ]
