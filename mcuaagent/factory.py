"""Wire all layers together (used by CLI and tests)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .candidates.builder import CandidateBuilder
from .decision.client_2b import DecisionClient
from .decision.mock import MockDecisionClient
from .decision.planner_llm import LLMPlanner
from .decision.router import DecisionRouter
from .exec.executor import ActionExecutor
from .obs.observer import Observer
from .runtime.orchestrator import Orchestrator
from .safety.guard import SafetyGuard
from .verify.rules import RuleEngine
from .verify.verifier import NoulVerifier, Verifier


@dataclass
class AgentBundle:
    cfg: object
    observer: Observer
    client: object
    planner: LLMPlanner
    router: DecisionRouter
    safety: SafetyGuard
    executor: ActionExecutor
    rule_engine: RuleEngine
    verifier: Verifier
    builder: CandidateBuilder
    orchestrator: Orchestrator


def build_agent(
    cfg,
    *,
    mock: Optional[bool] = None,
    confirm_callback: Optional[Callable] = None,
    on_event: Optional[Callable] = None,
    observer: Optional[Observer] = None,
    planner: Optional[LLMPlanner] = None,
    runs_dir: Optional[str] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> AgentBundle:
    use_mock = bool(cfg.get("decision.mock", False)) if mock is None else bool(mock)
    client = MockDecisionClient() if use_mock else DecisionClient(cfg)
    planner = planner or LLMPlanner(cfg)
    observer = observer or Observer(cfg)
    router = DecisionRouter(cfg, client, planner)
    safety = SafetyGuard(cfg, confirm_callback=confirm_callback)
    executor = ActionExecutor(cfg, safety)
    rule_engine = RuleEngine(cfg, ocr_reader=observer.ocr_reader)
    noul_verifier = NoulVerifier(client, cfg)
    verifier = Verifier(cfg, rule_engine, noul_verifier)
    builder = CandidateBuilder(cfg)
    orchestrator = Orchestrator(
        cfg,
        observer=observer,
        router=router,
        planner=planner,
        executor=executor,
        verifier=verifier,
        rule_engine=rule_engine,
        safety=safety,
        builder=builder,
        on_event=on_event,
        runs_dir=runs_dir,
        should_stop=should_stop,
    )
    return AgentBundle(
        cfg=cfg, observer=observer, client=client, planner=planner, router=router, safety=safety,
        executor=executor, rule_engine=rule_engine, verifier=verifier, builder=builder, orchestrator=orchestrator,
    )
