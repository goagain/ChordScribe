"""Pipeline stages for Phase 4: `review` (correction loop) and `harmony` (analysis)."""

from __future__ import annotations

import json
from typing import Any

from chordscribe.agent.review import apply_decisions, flag_key, flag_segments, review
from chordscribe.agent.tools import ToolContext
from chordscribe.analysis.harmony import analyze
from chordscribe.config import AgentConfig, ChordConfig
from chordscribe.llm.gateway import Gateway, make_provider
from chordscribe.llm.prompts import load_prompt
from chordscribe.llm.types import GatewayError, LLMRequest, Provider, Tier
from chordscribe.pipeline.base import Stage, StageContext, StageError
from chordscribe.pipeline.models import (
    HarmonyInput,
    HarmonyReport,
    LLMUsage,
    ReviewInput,
    ReviewResult,
)

CREDENTIALS_HINT = ("No usable Anthropic credentials. Run `ant auth login` or set "
                    "ANTHROPIC_API_KEY — or run offline with `--llm-provider heuristic`.")


def _hint(cfg: AgentConfig) -> str:
    """Credentials advice only where it applies (not for replay/heuristic runs)."""
    return f" {CREDENTIALS_HINT}" if cfg.llm.provider == "anthropic" else ""


def _gateway(cfg: AgentConfig, ctx: StageContext, provider: Provider | None) -> Gateway:
    try:
        prov = provider or make_provider(cfg.llm)
    except Exception as e:  # SDK construction fails without credentials
        raise StageError(f"{CREDENTIALS_HINT} ({e})") from e
    return Gateway(cfg.llm, prov, ledger_path=ctx.storage.root / "llm_calls.jsonl")


class ReviewStage(Stage[ReviewInput, ReviewResult]):
    name = "review"
    version = "3"  # v3: record flagged candidates (oracle headroom eval)
    output_model = ReviewResult

    def __init__(self, config: AgentConfig, chord_config: ChordConfig,
                 provider: Provider | None = None) -> None:
        self.config = config
        self.chord_config = chord_config
        self.provider = provider          # injected in tests; otherwise from config
        self.prompt = load_prompt("review_chords")

    def config_fingerprint(self) -> dict[str, Any]:
        agent = self.config.model_dump(mode="json", exclude={"explain", "explain_language"})
        agent["llm"].pop("replay_dir", None)       # location, not behaviour
        if self.config.llm.provider == "heuristic":   # code version of the rule-based provider
            from chordscribe.agent.heuristic import MODEL as heuristic_version

            agent["llm"]["heuristic_version"] = heuristic_version
        return {"agent": agent,
                "chords": self.chord_config.model_dump(), "prompt": self.prompt.ref}

    def run(self, inp: ReviewInput, ctx: StageContext) -> ReviewResult:
        flagged = flag_segments(inp.chords, self.config)
        key_cands = flag_key(inp.key, self.config)
        candidates = {f.id: [c[0] for c in f.candidates] for f in flagged}
        unchanged = ReviewResult(chords=inp.chords, key=inp.key, raw_chords=inp.chords,
                                 raw_key=inp.key, corrections=[], flagged_segments=0,
                                 candidates=candidates, prompt=self.prompt.ref)
        if not flagged and key_cands is None:
            return unchanged.model_copy(update={"skipped_reason": "nothing to review"})

        gateway = _gateway(self.config, ctx, self.provider)
        tools = ToolContext(storage=ctx.storage, inp=inp, chord_config=self.chord_config)
        if hasattr(gateway.provider, "context"):   # replay: let the external agent use tools
            gateway.provider.context = {"cache_dir": str(ctx.storage.root),
                                        "review_input": inp.model_dump(mode="json"),
                                        "chord_config": self.chord_config.model_dump()}
        try:
            run, escalated = review(gateway, self.prompt, tools, self.config, flagged,
                                    key_cands, inp.chords, inp.key)
        except GatewayError as e:
            raise StageError(f"LLM review failed: {e}.{_hint(self.config)}") from e
        usage = gateway.usage()
        external = getattr(gateway.provider, "external_tool_log", [])
        if external:                                # replay: tools ran in the external agent
            run.tool_log = [*run.tool_log, *external]
        if run.output is None:
            ctx.log.warning("Review produced no usable output (%s); chords left unchanged",
                            run.error or "refusal")
            return unchanged.model_copy(update={
                "flagged_segments": len(flagged), "usage": usage, "tier": run.tier,
                "escalated": escalated,
                "skipped_reason": run.error or ("refusal" if run.refused else "no output")})
        chords, key, corrections = apply_decisions(inp.chords, inp.key, flagged, key_cands,
                                                   run, self.prompt.ref)
        applied = sum(c.applied for c in corrections)
        ctx.log.info("Review: %d flagged, %d corrections applied (%s, $%s)", len(flagged),
                     applied, run.served_model, usage.cost_usd)
        return ReviewResult(chords=chords, key=key, raw_chords=inp.chords, raw_key=inp.key,
                            corrections=corrections, flagged_segments=len(flagged),
                            candidates=candidates, tier=run.tier, escalated=escalated,
                            prompt=self.prompt.ref, usage=usage)


class HarmonyStage(Stage[HarmonyInput, HarmonyReport]):
    name = "harmony"
    version = "2"  # v2: tritone spelled #4 (#iv°)
    output_model = HarmonyReport

    def __init__(self, config: AgentConfig, provider: Provider | None = None) -> None:
        self.config = config
        self.provider = provider
        self.explain = config.enabled and config.explain
        self.prompt = load_prompt("explain_harmony")

    def config_fingerprint(self) -> dict[str, Any]:
        if not self.explain:
            return {"explain": False}
        return {"explain": True, "language": self.config.explain_language,
                "provider": self.config.llm.provider, "routing": self.config.routing,
                "models": self.config.llm.strong.models, "prompt": self.prompt.ref}

    def run(self, inp: HarmonyInput, ctx: StageContext) -> HarmonyReport:
        report = analyze(inp.chords, inp.key)
        if not self.explain:
            return report
        gateway = _gateway(self.config, ctx, self.provider)
        analysis = report.model_dump(mode="json", exclude={"explanation", "explanation_model",
                                                           "usage"})
        tier: Tier = "cheap" if self.config.routing == "cheap" else "strong"
        try:
            resp = gateway.complete(LLMRequest(
                purpose="explain_harmony",
                system=self.prompt.render_system(language=self.config.explain_language),
                messages=[{"role": "user", "content": self.prompt.render_user(
                    analysis_json=json.dumps(analysis, ensure_ascii=False, indent=1))}],
                max_tokens=4000, prompt_ref=self.prompt.ref), tier)
        except GatewayError as e:
            raise StageError(f"Harmony explanation failed: {e}.{_hint(self.config)}") from e
        usage: LLMUsage = gateway.usage()
        return report.model_copy(update={"explanation": resp.text.strip(),
                                         "explanation_model": resp.model, "usage": usage})
