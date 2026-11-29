from __future__ import annotations

import json
import unittest

import xgrammar as xgr

from mm_infer.api.tool_constraints import hermes_tool_structural_tag


class ToolConstraintsTest(unittest.TestCase):
    def test_normalizes_nested_python_schema_type_aliases(self) -> None:
        payload = {
            "tools": [{
                "type": "function",
                "function": {
                    "name": "measure",
                    "parameters": {
                        "type": "dict",
                        "properties": {
                            "point": {
                                "type": "dict",
                                "properties": {"x": {"type": "float"}},
                            }
                        },
                    },
                },
            }],
        }

        structural_tag = hermes_tool_structural_tag(payload)

        self.assertIsNotNone(structural_tag)
        self.assertNotIn('"type":"dict"', structural_tag)
        self.assertNotIn('"type":"float"', structural_tag)
        xgr.Grammar.from_structural_tag(structural_tag)

    def test_auto_choice_builds_repeatable_hermes_constraint(self) -> None:
        encoded = hermes_tool_structural_tag(
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_pressure",
                            "parameters": {
                                "type": "object",
                                "properties": {"well_id": {"type": "string"}},
                                "required": ["well_id"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_flowback",
                            "parameters": {"type": "object"},
                        },
                    },
                ],
                "tool_choice": "auto",
                "parallel_tool_calls": True,
            }
        )

        self.assertIsNotNone(encoded)
        constraint = json.loads(encoded or "")
        format_ = constraint["format"]
        self.assertFalse(format_["at_least_one"])
        self.assertFalse(format_["stop_after_first"])
        variants = format_["tags"][0]["content"]["json_schema"]["oneOf"]
        self.assertEqual(
            [variant["properties"]["name"]["const"] for variant in variants],
            ["get_pressure", "get_flowback"],
        )
        xgr.Grammar.from_structural_tag(constraint)

    def test_named_choice_restricts_tool_and_requires_a_call(self) -> None:
        encoded = hermes_tool_structural_tag(
            {
                "tools": [
                    {"type": "function", "function": {"name": "first"}},
                    {"type": "function", "function": {"name": "second"}},
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "second"},
                },
                "parallel_tool_calls": False,
            }
        )

        constraint = json.loads(encoded or "")
        format_ = constraint["format"]
        self.assertTrue(format_["at_least_one"])
        self.assertTrue(format_["stop_after_first"])
        schema = format_["tags"][0]["content"]["json_schema"]
        self.assertEqual(schema["properties"]["name"]["const"], "second")
        xgr.Grammar.from_structural_tag(constraint)

    def test_none_choice_has_no_constraint(self) -> None:
        self.assertIsNone(
            hermes_tool_structural_tag(
                {
                    "tools": [
                        {"type": "function", "function": {"name": "lookup"}}
                    ],
                    "tool_choice": "none",
                }
            )
        )
