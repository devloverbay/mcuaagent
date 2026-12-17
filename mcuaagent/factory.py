"""Wire all layers together (used by CLI and tests)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .candidates.builder import CandidateBuilder
from .decision.client_2b import DecisionClient
from .decision.deepseek_client import DeepSeekDecisionClient
from .decision.mock import MockDecisionClient
from .decision.planner_llm import LLMPlanner
from .decision.router import DecisionRouter
from .exec.executor import ActionExecutor
from .obs.observer import Observer
from .runtime.hint_runner import HintPipelineRunner
from .runtime.orchestrator import Orchestrator
from .runtime.speculative_runner import SpeculativeRunner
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
    api = str(cfg.get("decision.api", "decide") or "decide").strip().lower()
    if use_mock:
        client = MockDecisionClient()
    elif api == "deepseek":
        client = DeepSeekDecisionClient(cfg)
    else:
        client = DecisionClient(cfg)
    planner = planner or LLMPlanner(cfg)
    observer = observer or Observer(cfg)
    router = DecisionRouter(cfg, client, planner)
    safety = SafetyGuard(cfg, confirm_callback=confirm_callback)
    executor = ActionExecutor(cfg, safety)
    rule_engine = RuleEngine(cfg, ocr_reader=observer.ocr_reader)
    noul_verifier = NoulVerifier(client, cfg)
    verifier = Verifier(cfg, rule_engine, noul_verifier)
    builder = CandidateBuilder(cfg)
    if (not use_mock) and bool(cfg.get("hint_pipeline.enabled", False)):
        # 新三 API 异步架构：Planner(开始/replan) + Predictor(只出 hint) + 本地异步 Executor 循环 +
        # 独立执行 API(hint+一张图，纯坐标点击)；不读 AX 树/OCR/候选。
        orchestrator = HintPipelineRunner(
            cfg, planner=planner, executor=executor, safety=safety,
            on_event=on_event, runs_dir=runs_dir, should_stop=should_stop, rule_engine=rule_engine,
        )
    elif bool(cfg.get("speculation.enabled", False)) and callable(getattr(client, "complete_json", None)):
        # 全 DeepSeek + 2–3 路超前推理滚动窗口（替代阻塞式单步决策主循环）
        orchestrator = SpeculativeRunner(
            cfg, observer=observer, planner=planner, executor=executor, verifier=verifier,
            rule_engine=rule_engine, safety=safety, builder=builder, client=client,
            on_event=on_event, runs_dir=runs_dir, should_stop=should_stop,
        )
    else:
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
