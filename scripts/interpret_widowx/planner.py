"""Port of InterPreT (hmz-15), f0754ff8834ef991d07ccb873cb0350a128764b9.

LLMPlanAgent.act and the two LLMPlanner methods below are retained from
plan_only_agents.py and planners/planner.py, respectively. The compatibility
layer replaces Kitchen2D/PDDL observations and the OpenAI client with a
WidowX scene description, a three-action vocabulary, and a local LLM callable.
See LICENSE for the original MIT terms.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


class AgentQuery:
    pass


AgentAction = SimpleNamespace
pddl_literal_to_text = str


def textualize_observation(observation):
    return observation["scene"]


def create_literal_from_raw(raw_action, predicates):
    if not isinstance(raw_action, str):
        raise ValueError("Each planned action must be a string")
    action = raw_action.strip().lower()
    if action not in predicates:
        raise ValueError(f"Unrecognized action: {raw_action}")
    return action


class LLMPlanner:
    def __init__(self, prompt_llm, actor, goal):
        self.prompt_llm = prompt_llm
        self._action_predicates = [SimpleNamespace(name=action) for action in ("full()", "pick()", "place()")]
        self._general_knowledge = []
        self._planning_examples = []
        self._predicates_text = ""
        spec = (
            "Allowed action strings, exactly as written: full(), pick(), place(). "
            "full() continues the original language policy and can finish the entire task. "
            f"pick() focuses on picking up {actor}; it can interrupt any action already in progress. "
            f"place() carries the held {actor} toward {goal} and releases it there. "
            "Only select pick() after a confirmed empty grasp or a confirmed drop. "
            "Only select place() if the object is in the gripper. "
            "Use full() when the state is unclear or the original policy should continue."
        )
        template = Path(__file__).with_name("llm_planner_prompt_template.txt").read_text()
        self._planning_prompt = template.replace("{domain_desc}", "The robot is a WidowX arm using a visual language action policy.").replace("{action_desc}", spec)
        self._explore_prompt = self._planning_prompt
        self._planning_examples_text = (
            '\nExample: the gripper is empty after a failed close. {"Plan":["pick()","place()"]}'
            '\nExample: the object is held and needs transport. {"Plan":["place()"]}'
            '\nExample: grasp state is unknown and the original policy is moving. {"Plan":["full()"]}\n'
        )

    def _prepare_planning_prompt(
        self,
        observation: Dict[str, Any],
        goal_text: str,
        is_explore: bool,
        parsed_literals: Optional[Set[Literal]] = None,
        goal_literals: Optional[Set[Literal]] = None,
        extra_info: Optional[str] = None,
        completed_actions: Optional[List[str]] = None,
        use_both_text_and_predicates: Optional[bool] = False,
    ):
        planning_prompt = self._planning_prompt if not is_explore else self._explore_prompt

        # predicates
        predicates_text = ""
        if parsed_literals is not None:
            predicates_text = "The available state predicates are: " + str(self._predicates_text)

        planning_prompt = planning_prompt.replace("{predicates}", predicates_text)

        # knowledge
        if len(self._general_knowledge) > 0:
            knowledge_text = "\nThe available knowledge are: \n" + "\n".join(
                self._general_knowledge
            )
        else:
            knowledge_text = ""
        planning_prompt = planning_prompt.replace("{knowledge}", knowledge_text)

        # prepare state lits
        entities = observation["entities"]
        raw_state_text = "The current state is: " + textualize_observation(observation)
        if parsed_literals is not None:
            symbolic_state_text = "The current symbolic literals are: " + ", ".join(
                [f"{pddl_literal_to_text(lit)}" for lit in parsed_literals]
            )
            if use_both_text_and_predicates:
                state_text = raw_state_text + "\n" + symbolic_state_text
            else:
                state_text = symbolic_state_text
        else:
            state_text = raw_state_text

        # prepare goal lits
        # todo: run ablation on goal lits or goal text or translated goal lits
        # if goal_literals is not None:
        #     goal_text = ", ".join([f"{pddl_literal_to_text(lit)}" for lit in goal_literals])
        # else:
        #     goal_text = goal_text

        # past actions
        if completed_actions is not None and len(completed_actions) > 0:
            completed_actions_text = f"{', '.join(completed_actions)}."
        else:
            completed_actions_text = "No completed actions."

        # replace problem
        planning_prompt = planning_prompt.replace(
            "{problem}",
            f"The scene has objects: {str(entities)}\n{state_text}\nThe goal is: {goal_text}\nThe completed actions are: {completed_actions_text}\nHere is some extra info: {extra_info}\n",
        )

        # replace examples
        if not is_explore:
            if self._planning_examples_text != "":
                planning_prompt = planning_prompt.replace(
                    "{examples}", self._planning_examples_text
                )
            elif len(self._planning_examples) > 0:
                examples_text = (
                    "\nHere are some planning examples:\n"
                    + "\n\n".join(self._planning_examples)
                    + "\n"
                )
                planning_prompt = planning_prompt.replace("{examples}", examples_text)
            else:
                planning_prompt = planning_prompt.replace("{examples}", "")

        return planning_prompt

    def plan_actions(
        self,
        observation: Dict[str, Any],
        goal_text: str,
        parsed_literals: Optional[Set[Literal]] = None,
        goal_literals: Optional[Set[Literal]] = None,
        completed_actions: Optional[List[str]] = None,
        extra_info: Optional[str] = None,
        temperature: Optional[float] = 0.0,
        use_both_text_and_predicates: Optional[bool] = False,
        *args,
        **kwargs,
    ):
        # prompt llm
        planning_prompt = self._prepare_planning_prompt(
            observation,
            goal_text,
            is_explore=False,
            parsed_literals=parsed_literals,
            goal_literals=goal_literals,
            extra_info=extra_info,
            completed_actions=completed_actions,
            use_both_text_and_predicates=use_both_text_and_predicates,
        )
        llm_output = json.loads(self.prompt_llm(planning_prompt, temperature, force_json=True))

        # parse llm output
        action_predicates = {x.name: x for x in self._action_predicates}
        plan = [
            create_literal_from_raw(raw_action, predicates=action_predicates)
            for raw_action in llm_output["Plan"]
        ]

        return plan


class LLMPlanAgent:
    def __init__(self, planner):
        self._train_planner = self._test_planner = planner
        self._is_train = False
        self.use_learned_predicates = False
        self.use_both_text_and_predicates = False
        self._current_traj = SimpleNamespace(action_history=[])
        self._goal_text = ""
        self._plan = []

    def record(self, action_and_feedback):
        history = self._current_traj.action_history
        history.append(SimpleNamespace(action=action_and_feedback))
        del history[:-5]

    def act(self, observation: Dict[str, Any]):
        # prepare agent query
        query = AgentQuery()

        # parse lits for planning (only parse essential, and positive predicates)
        parsed_lits = None
        if self.use_learned_predicates:
            parsed_lits = self._predicate_learner.parse_literals(
                observation,
                self.perception_api_wrapper,
                return_pddl_lits=True,
                essential_only=True,
                include_negative_predicates=False,
            )

        # completed actions with feedback
        completed_actions = []
        for action in self._current_traj.action_history:
            if action.action is not None:
                completed_actions.append(pddl_literal_to_text(action.action))
            else:
                completed_actions.append("None")

        # keep maximum of 5 actions
        completed_actions = completed_actions[-5:]

        # plan actions
        if len(self._plan) > 0:
            action = self._plan.pop(0)
        else:
            # if empty plan buffer, replan
            planner = self._train_planner if self._is_train else self._test_planner

            # replan
            actions = planner.plan_actions(
                observation=observation,
                parsed_literals=parsed_lits,
                goal_text=self._goal_text,
                completed_actions=completed_actions,
                use_both_text_and_predicates=self.use_both_text_and_predicates,
            )
            assert actions is not None, "No feasible action found!"
            self._plan = actions
            if len(self._plan) > 0:
                action = self._plan.pop(0)
            else:
                # agent thinks it achieves the goal
                action = None

        return AgentAction(action=action, query=query)
