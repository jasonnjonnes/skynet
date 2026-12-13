"""Check the independent scoring used by the skills pilot."""

import unittest

from serna.skill_tasks import (CodingTask, Example, Session, TOOLS, Workflow, code_passes, demonstrations,
                               math_tasks, parse_integer, workflow_prompt)


class SkillTaskTests(unittest.TestCase):
    def test_python_is_scored_on_hidden_inputs(self):
        task = CodingTask(Example("", "a + b"), ((2, 7), (8, -1), (20, 20)))
        self.assertTrue(code_passes(task, "b + a"))
        self.assertFalse(code_passes(task, "9"))
        self.assertFalse(code_passes(task, "__import__('os').getcwd()"))

    def test_math_requires_a_final_answer(self):
        self.assertEqual(parse_integer("Then multiply.\nFinal: 42"), 42)
        self.assertIsNone(parse_integer("The question mentions 42, and I am not sure."))

    def test_tool_check_uses_observed_calculation_and_completion_requires_correct_trace(self):
        task = Workflow("Find the north file, add its values, then check and finish.",
                        {"target.txt": ("north", 5, 9), "other.txt": ("south", 1, 2)},
                        "target.txt", "add", "north")
        self.assertTrue(all(tool in workflow_prompt(task) for tool in TOOLS))
        session = Session(task)
        for command in ("find north", "read target.txt", "add 7 7", "check 14", "finish 14"):
            observation = session.apply(command)
            if command == "check 14":
                self.assertEqual(observation, "Matches the calculator.")
        self.assertFalse(session.success)
        session = Session(task)
        for example in demonstrations(task):
            session.apply(example.answer)
        self.assertTrue(session.success)

    def test_generated_math_holds_out_operand_pairs(self):
        training = math_tasks(19, 400, held_out=False)
        evaluation = math_tasks(69, 40, held_out=True)
        self.assertTrue(set(training).isdisjoint(evaluation))
