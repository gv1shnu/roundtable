"""Runs the multi-party conversation: turn-taking, prompting, transcript.

Two context modes (set `conversation.context_mode` in config.yaml):

  conversation — sequential. Each agent's prompt includes the earlier agents'
                 replies from THIS round, so they react in real time.
  query        — simultaneous. Every agent answers the same frozen transcript
                 (as it stood at the start of the round) with no view of this
                 round's other answers. All replies are appended together at the
                 end, so they only become visible to everyone next round.
"""
from __future__ import annotations

from .config import Config, Participant
from .llm import LLM, LLMRouter
from .transcript import Transcript


class Orchestrator:
    def __init__(
        self,
        config: Config,
        llm: LLM | LLMRouter,
        transcript: Transcript | None = None,
    ):
        self.cfg = config
        self.llm = llm
        self.transcript = transcript or Transcript()
        self._cursor: dict[str, int] = {}

    def active_participants(self) -> list[Participant]:
        return [p for p in self.cfg.participants if p.enabled]

    def reset_session(self) -> None:
        self._cursor.clear()
        if hasattr(self.llm, "reset_session"):
            self.llm.reset_session()

    def reply_info(self, participant: Participant) -> tuple[str | None, str | None]:
        if hasattr(self.llm, "reply_info"):
            return self.llm.reply_info(participant)
        return None, None

    def _system_prompt(self, me: Participant) -> str:
        others = [p.name for p in self.active_participants() if p.name != me.name]
        others_str = ", ".join(others) if others else "no one else yet"
        return (
            f"{me.persona}\n\n"
            f"You are {me.name}, one voice in a live group conversation with "
            f"{others_str}, and a human called User. Stay fully in character. "
            f"React to what others have said so far — agree, build, or push back. "
            f"Reply ONLY with your own next contribution, in the first person, "
            f"with no name prefix and no stage directions. "
            f"Keep it to at most {self.cfg.conversation.max_reply_sentences} sentences."
        )

    def _prompt_from(self, history: str, me: Participant) -> str:
        body = history if history else "(nothing said yet — you are opening.)"
        return f"Conversation so far:\n{body}\n\nYour turn, {me.name}:"

    def _delta_prompt(self, me: Participant, limit: int | None = None) -> str | None:
        """Return only turns added since `me` last spoke (for stateful browser tabs)."""
        last_idx = self._cursor.get(me.name, 0)
        end_idx = len(self.transcript.turns) if limit is None else limit
        # Its own replies are already in its tab.
        new_turns = [t for t in self.transcript.turns[last_idx:end_idx] if t.speaker != me.name]
        if not new_turns:
            return None
        lines = "\n".join(f"{t.speaker}: {t.content}" for t in new_turns)
        return f"New updates since your last turn:\n{lines}\n\nYour turn, {me.name}:"

    def _generate(
        self,
        participant: Participant,
        history: str,
        delta_prompt: str | None = None,
    ) -> str:
        system = self._system_prompt(participant)
        prompt = self._prompt_from(history, participant)
        if hasattr(self.llm, "generate_for_participant"):
            return self.llm.generate_for_participant(
                participant=participant,
                system=system,
                prompt=prompt,
                temperature=self.cfg.conversation.temperature,
                delta_prompt=delta_prompt,
            )
        return self.llm.generate(
            model=participant.model,
            system=system,
            prompt=prompt,
            temperature=self.cfg.conversation.temperature,
        )

    def one_turn(self, participant: Participant) -> str:
        """Generate against the live transcript and append immediately."""
        history = self.transcript.as_text(self.cfg.conversation.context_turns)
        delta = self._delta_prompt(participant)
        reply = self._generate(participant, history, delta_prompt=delta)
        self.transcript.add(participant.name, reply, *self.reply_info(participant))
        self._cursor[participant.name] = len(self.transcript.turns)
        return reply

    def round(self, on_reply=None, on_thinking=None, on_error=None) -> None:
        """One full cycle through every active participant, honoring context_mode.

        on_reply(participant, text) is called after each turn (for printing/TTS/UI).
        on_thinking(participant) is called right before a participant generates.
        on_error(participant, exception) is called when one fails; the others still
        take their turns. Without it, the first failure is raised.
        """
        if self.cfg.conversation.context_mode == "query":
            self._round_query(on_reply, on_thinking, on_error)
        else:
            self._round_conversation(on_reply, on_thinking, on_error)

    def _round_conversation(self, on_reply=None, on_thinking=None, on_error=None) -> None:
        for participant in self.active_participants():
            if on_thinking:
                on_thinking(participant)
            try:
                reply = self.one_turn(participant)  # appended live → next agent sees it
            except Exception as e:  # noqa: BLE001
                if not on_error:
                    raise
                on_error(participant, e)
                continue
            if on_reply:
                on_reply(participant, reply)

    def _round_query(self, on_reply=None, on_thinking=None, on_error=None) -> None:
        # Freeze the transcript; everyone answers this same state blindly.
        frozen_len = len(self.transcript.turns)
        frozen = self.transcript.as_text(self.cfg.conversation.context_turns)
        participants = self.active_participants()
        pending: list[tuple[Participant, str]] = []

        browser_reqs = []
        browser_parts: list[Participant] = []
        ollama_parts: list[Participant] = []

        has_batch = (
            hasattr(self.llm, "browser")
            and getattr(self.llm, "browser", None) is not None
            and hasattr(self.llm.browser, "generate_batch")
        )

        for p in participants:
            if p.backend == "browser" and has_batch:
                browser_parts.append(p)
                browser_reqs.append(
                    (
                        p,
                        self._system_prompt(p),
                        self._prompt_from(frozen, p),
                        self._delta_prompt(p, limit=frozen_len),
                    )
                )
            else:
                ollama_parts.append(p)

        browser_replies: dict[str, str] = {}
        if browser_reqs:
            if on_thinking:
                for p in browser_parts:
                    on_thinking(p)
            browser_replies = self.llm.browser.generate_batch(browser_reqs)

        for participant in participants:
            try:
                if participant.name in browser_replies:
                    reply = browser_replies[participant.name]
                    if isinstance(reply, Exception):
                        raise reply
                else:
                    if on_thinking:
                        on_thinking(participant)
                    delta = self._delta_prompt(participant, limit=frozen_len)
                    reply = self._generate(participant, frozen, delta_prompt=delta)
            except Exception as e:  # noqa: BLE001
                if not on_error:
                    raise
                on_error(participant, e)
                continue
            pending.append((participant, reply))
            if on_reply:
                on_reply(participant, reply)

        # Reveal all at once → visible to everyone only from next round on.
        for participant, reply in pending:
            self.transcript.add(participant.name, reply, *self.reply_info(participant))
            # Seen only up to the frozen state: this round's other replies are still new.
            self._cursor[participant.name] = frozen_len
