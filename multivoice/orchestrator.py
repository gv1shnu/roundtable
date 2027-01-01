"""Runs the multi-party conversation: turn-taking, prompting, transcript.

Two context modes (set `conversation.context_mode` in config.yaml):

  conversation — sequential. Each agent's prompt includes the earlier agents'
                 replies from THIS round, so they react in real time. The
                 speaking order is shuffled each round (`random_order`).
  query        — simultaneous. Every agent answers the same frozen transcript
                 (as it stood at the start of the round) with no view of this
                 round's other answers. They all work at once and each reply is
                 shown as soon as it is ready, but the agents only see each
                 other's from the next round.
"""
from __future__ import annotations

import queue
import random
import threading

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

    def _speaking_order(self) -> list[Participant]:
        order = self.active_participants()
        if not self.cfg.conversation.random_order or len(order) < 2:
            return order
        random.shuffle(order)
        # Nobody speaks twice in a row where one round meets the next.
        if self.transcript.turns and self.transcript.turns[-1].speaker == order[0].name:
            order.append(order.pop(0))
        return order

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
            f"React to what others have actually said — agree, build, or push back. "
            f"Never refer to anything that isn't in the conversation. "
            f"Reply ONLY with your own next contribution, in the first person, "
            f"with no name prefix and no stage directions. "
            f"Keep it to at most {self.cfg.conversation.max_reply_sentences} sentences."
        )

    def _prompt_from(self, history: str, me: Participant) -> str:
        body = history if history else "(nothing said yet — you are opening.)"
        if history and all(t.speaker == "User" for t in self.transcript.turns):
            body += (
                "\n\n(You are the first to reply. Answer the User directly, and don't "
                "mention what anyone else has said or might say.)"
            )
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
        on_partial=None,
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
                **({"on_partial": lambda text: on_partial(participant, text)} if on_partial else {}),
            )
        return self.llm.generate(
            model=participant.model,
            system=system,
            prompt=prompt,
            temperature=self.cfg.conversation.temperature,
        )

    def one_turn(self, participant: Participant, on_partial=None) -> str:
        """Generate against the live transcript and append immediately."""
        history = self.transcript.as_text(self.cfg.conversation.context_turns)
        delta = self._delta_prompt(participant)
        reply = self._generate(participant, history, delta_prompt=delta, on_partial=on_partial)
        self.transcript.add(participant.name, reply, *self.reply_info(participant))
        self._cursor[participant.name] = len(self.transcript.turns)
        return reply

    def round(self, on_reply=None, on_thinking=None, on_error=None, on_partial=None) -> None:
        """One full cycle through every active participant, honoring context_mode.

        on_reply(participant, text) is called after each turn (for printing/TTS/UI).
        on_thinking(participant) is called right before a participant generates.
        on_error(participant, exception) is called when one fails; the others still
        take their turns. Without it, the first failure is raised.
        on_partial(participant, text) gets a reply's text so far while it is written.
        """
        if self.cfg.conversation.context_mode == "query":
            self._round_query(on_reply, on_thinking, on_error, on_partial)
        else:
            self._round_conversation(on_reply, on_thinking, on_error, on_partial)

    def _round_conversation(self, on_reply=None, on_thinking=None, on_error=None, on_partial=None) -> None:
        for participant in self._speaking_order():
            if on_thinking:
                on_thinking(participant)
            try:
                reply = self.one_turn(participant, on_partial)  # appended live → next agent sees it
            except Exception as e:  # noqa: BLE001
                if not on_error:
                    raise
                on_error(participant, e)
                continue
            if on_reply:
                on_reply(participant, reply)

    def _round_query(self, on_reply=None, on_thinking=None, on_error=None, on_partial=None) -> None:
        # Freeze the transcript; everyone answers this same state blindly.
        frozen_len = len(self.transcript.turns)
        frozen = self.transcript.as_text(self.cfg.conversation.context_turns)
        participants = self.active_participants()

        has_batch = hasattr(getattr(self.llm, "browser", None), "generate_batch")
        browser_parts = [p for p in participants if p.backend == "browser" and has_batch]
        others = [p for p in participants if p not in browser_parts]

        # Built here, before anything runs, so no one can see this round's replies.
        browser_reqs = [
            (p, self._system_prompt(p), self._prompt_from(frozen, p), self._delta_prompt(p, limit=frozen_len))
            for p in browser_parts
        ]
        deltas = {p.name: self._delta_prompt(p, limit=frozen_len) for p in others}
        done: queue.Queue = queue.Queue()  # (name, reply or exception), as each finishes

        def ask(participant: Participant) -> None:
            try:
                reply = self._generate(
                    participant, frozen, delta_prompt=deltas[participant.name], on_partial=on_partial
                )
            except Exception as e:  # noqa: BLE001
                reply = e
            done.put((participant.name, reply))

        def ask_browsers() -> None:
            reported: set[str] = set()

            def report(name: str, reply) -> None:
                reported.add(name)
                done.put((name, reply))

            try:
                streaming = {}
                if on_partial:
                    by_name = {p.name: p for p in browser_parts}
                    streaming["on_partial"] = lambda name, text: on_partial(by_name[name], text)
                self.llm.browser.generate_batch(browser_reqs, on_result=report, **streaming)
            except Exception as e:  # noqa: BLE001
                for p in browser_parts:
                    if p.name not in reported:
                        report(p.name, e)

        if on_thinking:
            for p in participants:
                on_thinking(p)
        for p in others:
            threading.Thread(target=ask, args=(p,), daemon=True).start()
        if browser_parts:
            threading.Thread(target=ask_browsers, daemon=True).start()

        waiting = {p.name: p for p in participants}
        replies: list[tuple[Participant, str]] = []
        failure: Exception | None = None
        while waiting:
            name, reply = done.get()
            participant = waiting.pop(name)
            if isinstance(reply, Exception):
                if on_error:
                    on_error(participant, reply)
                else:
                    failure = failure or reply
                continue
            replies.append((participant, reply))
            if on_reply:
                on_reply(participant, reply)
        if failure:
            raise failure

        # Reveal all at once → visible to everyone only from next round on.
        for participant, reply in replies:
            self.transcript.add(participant.name, reply, *self.reply_info(participant))
            # Seen only up to the frozen state: this round's other replies are still new.
            self._cursor[participant.name] = frozen_len
