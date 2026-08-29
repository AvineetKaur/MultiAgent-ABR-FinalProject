"""
crew.py

Purpose:
--------
Wires together the Weight Advisor agent, its recommend_weights task, and
the shared-memory reading tool into a runnable CrewAI Crew.
"""

import os

from crewai import Agent, Crew, LLM, Process, Task
from crewai.project import CrewBase, agent, crew, task

from src.agentic.tools.shared_memory_tool import get_recent_sessions
from src.agentic.tools.quality_control_memory_tool import (
    get_recent_quality_control_sessions,
)
from src.agentic.tools.segment_context_memory_tool import (
    get_recent_segment_decisions_by_context,
)
from src.agentic.tools.agent_selection_log_tool import (
    get_recent_agent_selection_log,
)


# Persona-specific GOAL text -- this is the only part of the agent's
# prompt that changes between personas. The BACKSTORY (how the
# simulation works, what the tools return, how to read past outcomes)
# stays identical across all 3, since that's factual/mechanical, not a
# matter of priority. Only the objective statement changes.
#
# "energy_focused" is the pre-existing goal text from agents.yaml,
# copied here verbatim and given an explicit name -- it was already
# an energy-first persona, just not labeled as one. This is the
# persona responsible for the client_3 freeze-at-lowest-tier result
# documented in the test9 evaluation (see run_persona_comparison.py).
PERSONA_GOALS = {
    "energy_focused": (
        "Recommend new values for switch_cost_weight, stall_weight, "
        "energy_weight, marginal_utility_threshold, "
        "low_buffer_scale_factor, medium_buffer_scale_factor, and "
        "high_buffer_scale_factor for {client_id} that minimize "
        "transcoding energy consumption from live quality switches "
        "while keeping stalls and forced downgrades within acceptable "
        "bounds. Energy reduction is the primary objective; the other "
        "fields exist to prevent energy savings from coming at the "
        "cost of an unusable streaming experience, not as equally "
        "important goals in their own right. Produce a SEPARATE "
        "recommendation for each network context (\"poor\", "
        "\"moderate\", \"good\") rather than one flat recommendation "
        "for the client overall -- what works best when the network "
        "is struggling is not what works best when it's fast and "
        "stable, so the two should not be forced to share one answer."
    ),
    "qoe_focused": (
        "Recommend new values for switch_cost_weight, stall_weight, "
        "energy_weight, marginal_utility_threshold, "
        "low_buffer_scale_factor, medium_buffer_scale_factor, and "
        "high_buffer_scale_factor for {client_id} that maximize "
        "Quality of Experience (QoE) -- the highest sustainable video "
        "quality, with minimal stalling and only as many quality "
        "switches as genuinely improve the viewing experience. "
        "Quality of Experience is the primary objective; energy "
        "reduction is a secondary concern, only worth pursuing when it "
        "does not measurably reduce QoE or push stalls/forced "
        "downgrades past what the session history shows is acceptable. "
        "Do not recommend a marginal_utility_threshold so high that "
        "the client stops upgrading quality when bandwidth would "
        "clearly support it -- that trades away QoE for energy, which "
        "is the opposite of this objective. Produce a SEPARATE "
        "recommendation for each network context (\"poor\", "
        "\"moderate\", \"good\") rather than one flat recommendation "
        "for the client overall -- what works best when the network "
        "is struggling is not what works best when it's fast and "
        "stable, so the two should not be forced to share one answer."
    ),
    "balanced": (
        "Recommend new values for switch_cost_weight, stall_weight, "
        "energy_weight, marginal_utility_threshold, "
        "low_buffer_scale_factor, medium_buffer_scale_factor, and "
        "high_buffer_scale_factor for {client_id} that treat Quality "
        "of Experience (QoE) and transcoding energy consumption as "
        "co-equal objectives -- neither one should be sacrificed "
        "significantly to improve the other. Do not recommend a "
        "change that saves energy at a real, measurable cost to QoE, "
        "and do not recommend a change that improves QoE only "
        "trivially while ignoring a clear opportunity to also reduce "
        "energy. When the evidence shows a genuine trade-off between "
        "the two, say so explicitly in your reasoning and choose the "
        "value that keeps both within an acceptable range, rather than "
        "maximizing either one alone. Produce a SEPARATE recommendation "
        "for each network context (\"poor\", \"moderate\", \"good\") "
        "rather than one flat recommendation for the client overall -- "
        "what works best when the network is struggling is not what "
        "works best when it's fast and stable, so the two should not "
        "be forced to share one answer."
    ),
}


@CrewBase
class WeightAdvisorCrew:
    """
    Weight Advisor crew: recommends new decide_quality() weights for a
    client.

    persona selects which objective statement (PERSONA_GOALS above)
    the agent is given -- everything else (backstory, tools, task
    description) is identical across personas. Defaults to
    "energy_focused" so every existing call site (main.py,
    probe_live_weight_advisor.py) behaves exactly as before without
    changes.
    """

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, persona: str = "energy_focused"):
        if persona not in PERSONA_GOALS:
            raise ValueError(
                f"Unknown persona '{persona}'. Valid personas: "
                f"{sorted(PERSONA_GOALS.keys())}"
            )

        self.persona = persona
        self.llm = LLM(
            model=os.getenv("LM_STUDIO_MODEL", "openai/qwen2.5-coder-7b-instruct"),
            base_url=os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key="lm-studio",
            # Low, not zero -- this task asks for 3 separate numeric
            # recommendations (poor/moderate/good) each with 7 fields,
            # so some sampling variation between contexts is expected
            # and fine. What we're damping is the model inventing wild,
            # ungrounded magnitudes (e.g. stall_weight=300) instead of
            # staying close to the small (0.05-10) range every real
            # weight value has ever actually been in. Left unset, this
            # defaults to whatever LM Studio/the model falls back to,
            # which is typically higher and more "creative" than a
            # small-bounded-number task like this one needs.
            temperature=float(os.getenv("LM_STUDIO_TEMPERATURE", "0.15")),
        )

    @agent
    def weight_advisor(self) -> Agent:
        return Agent(
            config=self.agents_config["weight_advisor"],
            goal=PERSONA_GOALS[self.persona],
            tools=[
                get_recent_sessions,
                get_recent_quality_control_sessions,
                get_recent_segment_decisions_by_context,
                get_recent_agent_selection_log,
            ],
            llm=self.llm,
            verbose=True,
        )

    @task
    def recommend_weights(self) -> Task:
        return Task(
            config=self.tasks_config["recommend_weights"],
            agent=self.weight_advisor(),
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
